# PPRO on AOrchestra — Implementation Plan

Training + evaluation of **Privileged Parent Rollout Optimization** (PPRO, from
`verl-agent/subagent_arxiv_paper.pdf`) for the AOrchestra parent/child orchestration system.

---

## 0. Core premise (read this first)

Two repos, two roles. They must be bridged:

| Repo | What it is | What it provides to PPRO |
|---|---|---|
| **AOrchestra** (`/data/chenzhiyu/AOrchestra`) | Pure **API-based** inference/orchestration. `MainAgent → delegate_task → SubAgent`, all via `AsyncOpenAI` (`base/engine/async_llm.py`). No logits, no gradients, no trainable weights. | parent/child **prompt scaffolding**, the **delegation structure** (`⟨I,C,T,M⟩`), and **benchmark scorers** (= outcome reward `R`). |
| **verl-agent** (`/data/chenzhiyu/verl-agent`) | veRL-based **RL trainer** (GRPO/GiGPO/PPO, FSDP actor, vLLM rollout). | trainable local model, rollout collection, GRPO advantage + the loss where PPRO is injected. |

**Hard constraint from the paper:** PPRO requires parent and child to **share one trainable
parameter set θ** (§2 "Shared-parameter outcome optimization"). So during training, AOrchestra's
per-role API models collapse to **one local model** (e.g. Qwen2.5-7B-Instruct) serving both roles;
the four-tuple's `M` becomes a prompt/config field, not a real model swap. `I, C, T` map directly to
the paper's `c_s` (subtask instruction) and `T_s` (restricted tool set).

**What "implement on AOrchestra" actually means:** wrap AOrchestra's orchestration loop as a
verl-agent *environment*, label each generated token by role, capture the dual prefixes PPRO needs,
and inject the two PPRO terms into verl's advantage + actor loss.

---

## 1. The math we are implementing (paper §3, Algorithm 1)

For each delegated child token `y^s_t`, two distributions:
- `p^s_t = π_θ(· | c_s, T_s, y^s_<t)` — **child** distribution (restricted subtask context). *(eq.4)*
- `p^p_t = π_θ(· | x, τ_p,<k, y^s_<t)` — **parent-direct privileged** distribution: parent's full
  context, **teacher-forced on the same child tokens**. *(eq.5)*

JS mixture `m_t = ½(p^s_t + p^p_t)` *(eq.7)*.

**Child term** (token-level execution correction, eq.9–10):
`L_child = L_GRPO + λ_s · E_{t∈τ_s}[ KL(p^s_t ‖ m_t) ]`

**Parent term** (advantage-level, NOT reward, eq.11–13):
`P_del = (1/T) Σ_t KL(p^p_t ‖ m_t)` ; for each delegation token `Ã^p_k = A_GRPO − β·P_del` ;
reward stays `R' = R`.

**Total** *(eq.15)*: `L_total = L_GRPO + λ_s·L^PPRO_child + λ_p·L^deleg_parent`.

Variants to support for ablation (paper §6): GRPO-only / Child-only / Parent-only / Full.

---

## 2. Architecture / data flow

```
verl-agent fit() loop
  └─ TrajectoryCollector.multi_turn_loop()           [rollout_loop.py]
       └─ AOrchestraEnvManager (NEW)                  [agent_system/environments/...]
            └─ drives AOrchestra MainAgent + DelegateTaskTool + SubAgent
               (all sampling routed to verl vLLM rollout worker, single θ)
            └─ emits, per response token: role_mask + parent-prefix pointers
       └─ outcome reward R from AOrchestra benchmark scorer  [reward_manager]
  └─ compute_advantage(GRPO) then PPRO parent-penalty post-process   [ray_trainer.py]
  └─ DataParallelPPOActor.update_policy()             [dp_actor.py]
       └─ 2nd forward under parent prefix → p^p ; JS mixture ; child KL added to pg_loss
```

Key data each trajectory must carry (new fields on the `DataProto`):

| field | shape / type | meaning |
|---|---|---|
| `role_mask` | (bs, resp_len) int | 0=obs/masked, 1=parent-reasoning, 2=**delegation** token, 3=child |
| `parent_prefix_ids` | non_tensor list[ndarray] | for each child segment, the parent full-context prefix token ids `x, τ_p,<k` |
| `child_seg_id` | (bs, resp_len) int | which delegation each child token belongs to (links child seg ↔ its delegation token for `P_del`) |
| `loss_mask` | (bs, resp_len) | existing multi-turn mask; child+parent tokens =1, env-injected obs =0 |

---

## 3. Workstreams & concrete edits

### WS-A — AOrchestra: single trainable backend + role-tagged sampling

**Goal:** route every `MainAgent`/`SubAgent` LLM call to verl's rollout worker, and record role +
prefix for every generated token.

1. **A1. Pluggable LLM backend.** `base/engine/async_llm.py:473 create_llm_instance` — add a
   `TrainingRolloutLLM` that, instead of `AsyncOpenAI`, calls verl's `actor_rollout_wg.generate_sequences`
   (or a thin local vLLM server the rollout worker also uses). It must return **both text and the exact
   token ids + the prompt token ids** (verl needs ids, not just text). Keep the `AsyncLLM` API shape
   (`__call__(prompt) -> str`) but stash `(prompt_ids, response_ids)` on a side channel.
2. **A2. Force shared θ.** In `aorchestra/tools/delegate.py:135` (`create_llm_instance(... real_model)`)
   and `swebench_runner.py:168` (main_llm), in *training mode* ignore `model`/alias and use the single
   training model. `M` is recorded as metadata only.
3. **A3. Role tagging at the delegation boundary.** `delegate.py.__call__` is the exact point where a
   delegation happens. Tag:
   - the MainAgent tokens that produced the `delegate_task` JSON (the `params`) → **delegation tokens** (role 2),
   - the parent full context at that point (`x` + parent trace so far) → **`parent_prefix_ids`** for this segment,
   - all SubAgent-generated tokens during `runner.run(sub_agent, env)` → **child tokens** (role 3),
   - MainAgent non-delegation reasoning → role 1; tool/env observations → role 0 (masked).
   Emit these as a structured trace the environment manager (WS-B) can read.

> Note: AOrchestra is **single-level** parent→child delegation, which matches the paper exactly
> (§7 lists deeper recursion as out of scope). Don't try to generalize now.

### WS-B — verl-agent: AOrchestra as an environment

**Goal:** make AOrchestra orchestration a verl env so `multi_turn_loop` can drive it and collect a
PPRO-ready `DataProto`.

4. **B1. New env manager.** `agent_system/environments/aorchestra_env.py` subclassing
   `EnvironmentManagerBase` (`agent_system/environments/base.py`). Implement `reset()` →
   `{'text','image','anchor'}` + infos, `step(text_actions)` → `(next_obs, rewards, dones, infos)`,
   `success_evaluator()`. Internally it instantiates the AOrchestra `Runner` (e.g. `SWEBenchRunner`)
   but with the WS-A training backend.
5. **B2. Register it.** Add an `"aorchestra"` branch to `make_envs()` in
   `agent_system/environments/env_manager.py` keyed on `config.env.env_name`.
6. **B3. Carry PPRO fields through rollout.** `agent_system/multi_turn_rollout/rollout_loop.py`:
   in the per-step collection (~`vanilla_multi_turn_loop` lines 378–395) and `gather_rollout_data`
   (~line 283), attach `role_mask`, `child_seg_id` (tensor, aligned to `responses`) and
   `parent_prefix_ids` (non_tensor). Verify alignment with `responses[:, -response_length:]` exactly as
   `loss_mask` is handled.

### WS-C — Reward bridge

7. **C1. Outcome reward = AOrchestra scorer.** New `agent_system/reward_manager/aorchestra.py`
   mirroring `episode.py:EpisodeRewardManager.__call__(data, return_dict)` → reward_tensor
   `(bs, resp_len)` with scalar `R` on the last valid token. `R` comes from:
   - GAIA: `benchmark/gaia/scorer.py` / `llm_scorer.py`
   - SWE-bench: `benchmark/swebench/result_reporter.py` (patch passes tests → 1/0)
   - TerminalBench: `benchmark/terminalbench/...`
   Reward is **unchanged by PPRO** (eq.13) — this manager only produces `R`.

### WS-D — verl-agent core: the two PPRO terms

8. **D1. Parent-direct 2nd forward + JS mixture + child KL.**
   `verl/workers/actor/dp_actor.py`:
   - In `_forward_micro_batch` (~lines 76–232) the model already produces `log_prob` for child tokens
     under the **child** prefix (that's `p^s` on the realized rollout context). Add a **second forward**
     for child-token positions using `parent_prefix_ids` spliced before the child tokens → full
     next-token logits → `p^p`. (Cheapest correct impl: build a parallel micro-batch whose `input_ids`
     = parent_prefix ⊕ child_tokens, run `actor_module`, slice the child positions.)
   - Compute full softmax `p^s`, `p^p` over vocab at child positions (need full logits, not just the
     gathered token logprob — keep `logits` before `logprobs_from_logits`), `m = 0.5*(p^s+p^p)`.
   - `core_algos.py`: add `compute_ppro_child_kl(logits_child, logits_parent, child_mask, temperature)`
     returning `KL(p^s‖m)` per token (and also `KL(p^p‖m)` for D2's `P_del`).
   - In `update_policy` (~lines 398–424, where `kl_loss` is optionally added), add
     `policy_loss = pg_loss + λ_s * agg_loss(child_kl, child_mask)`.
9. **D2. Parent delegation advantage penalty (no reward change).**
   - Per delegation segment, `P_del = mean_t KL(p^p_t‖m_t)` over that segment's child tokens
     (group via `child_seg_id`). Reduce to one scalar per delegation token.
   - `verl/trainer/ppo/ray_trainer.py`: **after** `compute_advantage(...)` (~line 1381), **before** the
     actor update, post-process: `advantages[delegation_token] -= β * P_del`. Add helper
     `apply_ppro_delegation_penalty(batch, beta)`. GRPO advantage call (line 283–299) is untouched;
     `compute_policy_loss` (`core_algos.py:431`) then runs on the modified advantages with no change.
   - `P_del` must be computed in the actor forward (D1) and surfaced back to the trainer (e.g. write
     `batch.batch['p_del']` during a pre-pass, or fold the penalty into the actor where both prefixes
     are already in scope — simpler: do the penalty inside `update_policy` since `p^p`,`m` are already
     computed there for child tokens).

   > Decision to confirm: computing `P_del` cleanly *before* advantage post-process needs an extra
   > actor forward pass over the batch (a `compute_ppro_stats` worker call mirroring `compute_log_prob`).
   > Alternative is to apply both PPRO terms entirely inside `update_policy` and skip the trainer-side
   > advantage edit — equivalent for token-mean losses, fewer moving parts. **Plan adopts the
   > inside-`update_policy` approach** unless we want exact group-renormalization semantics.

### WS-E — Config & ablations

10. **E1. Config.** `verl/trainer/config/ppo_trainer.yaml`, under `algorithm:`:
    ```yaml
    ppro:
      enable: true
      lambda_s: 0.1        # child KL weight (λ_s)
      beta: 0.5            # parent delegation penalty (β)
      lambda_p: 1.0        # weight on parent deleg objective
      temperature: 1.0     # softmax temp for p^s/p^p
      mode: full           # full | child_only | parent_only | grpo_only
    ```
    Read in `ray_trainer.py` / `dp_actor.py` via `self.config.algorithm.ppro.*`.
    Set `actor_rollout_ref.rollout.multi_turn.enable: true`, `adv_estimator: grpo`,
    `rollout.n > 1` (need a group for GRPO normalization).
11. **E2. Launch script.** Copy `examples/gigpo_trainer/run_*.sh` → `examples/ppro_trainer/run_aorchestra_swebench.sh`,
    set `env.env_name=aorchestra`, model = Qwen2.5-7B-Instruct, batch/rollout sizes.

---

## 4. Evaluation

**Two layers:**

1. **Capability (primary).** Use AOrchestra's native harness unchanged —
   `bench_aorchestra_{gaia,swebench,terminalbench}.py` — but point `model_config.yaml` at the trained
   checkpoint served via local vLLM (OpenAI-compatible). Report task **success rate** vs the GRPO-only
   baseline.
2. **PPRO-specific (paper §6).** Subagent execution accuracy, **delegation precision**, **unnecessary
   delegation rate**, tool-call efficiency, parent–child distribution alignment (`D_JS(p^s,p^p)`).
   Log these from the rollout trace during eval.

**Ablation matrix** (set `ppro.mode`): `grpo_only` → `child_only` → `parent_only` → `full`.
Sweep `λ_s`, `β`, `temperature` (paper §6).

**Recommended starting benchmark: SWE-bench Verified or GAIA** — clean binary/automatic reward,
unambiguous delegation structure. TerminalBench last (Docker rollout cost is high for RL).

---

## 5. Risks / open items

- **Compute & memory**: parent-direct 2nd forward roughly **doubles** child-token forward cost and uses
  long parent contexts (paper §7 Limitations). Mitigate: only forward child positions, cap parent
  prefix length, gradient-checkpoint.
- **Token alignment** is the highest-risk part: `role_mask` / `child_seg_id` must align byte-for-byte
  with `responses[:, -response_length:]`; env-injected observation tokens must be loss-masked. Build a
  unit test that re-decodes each role span and asserts it matches the AOrchestra trace.
- **Rollout backend**: AOrchestra is async-API-shaped; verl rollout is batched/sync. WS-A is the
  trickiest plumbing — may need a queue adapter between AOrchestra's `await llm(prompt)` and verl's
  batched `generate_sequences`.
- **Single-level only** (matches paper). Deeper sub-sub-agent recursion is out of scope.
- **Reference for prior art**: verl-agent authors' **DrMAS** (multi-agent end-to-end RL post-training;
  link in `verl-agent/README.md`) solves a very similar rollout-segmentation problem — mine it before
  writing WS-A/WS-B.

---

## 6. Suggested order of execution

1. WS-C reward bridge + WS-B env skeleton with the **single shared model, GRPO-only** (no PPRO) →
   prove the AOrchestra-as-verl-env loop trains end-to-end. *(de-risks the hardest plumbing first)*
2. Add `role_mask` / `child_seg_id` / `parent_prefix_ids` capture (WS-A A3 + WS-B B3) and a token-alignment unit test.
3. WS-D D1 (child KL) → run `child_only` ablation.
4. WS-D D2 (parent penalty) → run `parent_only`, then `full`.
5. WS-E configs + WS evaluation; ablation sweep.

File-by-file change list (citations):
- `base/engine/async_llm.py:473`, `aorchestra/tools/delegate.py:135`, `aorchestra/runners/swebench_runner.py:168`
- `agent_system/environments/base.py`, `env_manager.py` (`make_envs`), `agent_system/environments/aorchestra_env.py` (new)
- `agent_system/multi_turn_rollout/rollout_loop.py:283,378-395`
- `agent_system/reward_manager/aorchestra.py` (new), mirroring `episode.py`
- `verl/workers/actor/dp_actor.py:76-232,398-424`
- `verl/trainer/ppo/core_algos.py:113,431` (+ new `compute_ppro_child_kl`)
- `verl/trainer/ppo/ray_trainer.py:283-299,1366-1381`
- `verl/trainer/config/ppo_trainer.yaml` (algorithm.ppro)
- `examples/ppro_trainer/run_aorchestra_swebench.sh` (new)
</content>
</invoke>
