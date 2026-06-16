# PPRO on AOrchestra —— 完整实现方案（v2：代码全部在 AOrchestra，verl-agent 不改）

> 目标：在 `/data/chenzhiyu/AOrchestra` 下克隆一份**干净的** verl-agent 作为依赖库，
> **所有 PPRO 相关代码改动只发生在 `/data/chenzhiyu/AOrchestra`**，verl-agent 仓库一行不改。
> 分两个大阶段：
> **阶段一**——用本地 Qwen3-4B 替代 API，让 AOrchestra 编排"跑起来"（先不训练）。
> **阶段二**——在 verl-agent 框架下完成 AOrchestra 的 PPRO 训练。

---

## 0. 为什么这样设计（前提与约束）

| 事实（已核实） | 影响 |
|---|---|
| AOrchestra 是纯 API 框架：`base/engine/async_llm.py` 走 `AsyncOpenAI`，无 torch/transformers/vllm，无 logits/梯度 | PPRO（RL 训练）的算法必须借 verl-agent 的可训练 actor/rollout/loss |
| 本地已有 Qwen3-4B 权重：`/data/chenzhiyu/verl-agent/models/Qwen3-4B`（7.6G）+ `/data/cache/huggingface/hub/models--Qwen--Qwen3-4B` | 阶段一可直接本地加载，无需下载 |
| vllm / sglang **均未安装** | 阶段一推理后端要么装 vllm，要么用 transformers 直接加载（方案默认 transformers，最少依赖） |
| verl-agent 主入口 `make_envs` / `reward_manager` 是**硬编码 import**（非插件注册表） | "不改 verl 本体"需用 **sitecustomize/import 钩子** 从 AOrchestra 侧注入，或用 verl 的自定义 entrypoint（见 §6.2） |
| `/data/chenzhiyu/verl-agent` 这份**已被改过**（含 `aorchestra` 分支痕迹） | 克隆要从 **GitHub origin** 拉干净版本，**不要** copy 这份 |

**核心约定（铁律）**：
- 物理隔离：PPRO 代码全部在 `AOrchestra/aorchestra_ppro/`（新建包）+ `AOrchestra/training/`（新建）。
- verl-agent 通过 `pip install -e` 安装为依赖；**永不编辑它的文件**。需要扩展它的地方，一律用"外部注册 / 子类 / 猴子补丁 / 自定义 entrypoint"，全部写在 AOrchestra 侧。
- parent 和 child 共享同一套可训练参数 θ（论文要求）；训练期 AOrchestra 的多模型选择塌缩成单一本地模型。

---

## 1. 目录布局（全部新增在 AOrchestra 下）

```
/data/chenzhiyu/AOrchestra/
├── third_party/
│   └── verl-agent/                 # 阶段0 克隆，干净，永不改
├── aorchestra_ppro/                # 新建：所有 PPRO + 本地推理代码
│   ├── __init__.py
│   ├── local_llm/                  # 阶段一：本地模型替代 API
│   │   ├── hf_backend.py           #   transformers 本地推理后端（实现 AsyncLLM 接口）
│   │   ├── vllm_backend.py         #   （可选）vllm OpenAI-compatible server 适配
│   │   └── patch.py                #   把 create_llm_instance 指到本地后端（猴子补丁，运行时）
│   ├── ppro/                       # 阶段二：PPRO 算法
│   │   ├── core.py                 #   compute_ppro_token_kls（JS 混合 + 两路 KL）
│   │   ├── advantage_penalty.py    #   apply_parent_dispatch_penalty（改 advantage 不改 reward）
│   │   └── actor_mixin.py          #   特权父前向 + child KL（注入 verl DataParallelPPOActor 的逻辑）
│   ├── env/                        # AOrchestra 作为 verl 环境
│   │   ├── env_manager.py          #   AOrchestraEnvManager(EnvironmentManagerBase)
│   │   ├── driver.py               #   同步驱动 parent/child + 逐 token role 标签 + 父前缀
│   │   ├── packing.py              #   trace -> PPRO 训练样本（双序列对齐）
│   │   └── factory.py              #   任务加载 + scorer/prompt 装配
│   ├── reward/
│   │   └── aorchestra_reward.py    #   benchmark 打分 -> 标量 R（R'=R）
│   └── registry/
│       └── inject.py               #   把上面这些"注册"进 verl（不改 verl 本体，见 §6.2）
├── training/
│   ├── run_stage1_infer.py         # 阶段一：本地 Qwen3-4B 跑通 AOrchestra 编排
│   ├── run_ppro_train.sh           # 阶段二：启动 PPRO 训练
│   ├── eval_ppro.py                # 评测
│   └── config/
│       ├── ppro_qwen3_4b.yaml      # 训练配置（含 algorithm.ppro.*, env.aorchestra.*）
│       └── tasks.jsonl             # 任务集（GAIA/SWE-bench 子集）
├── tests/ppro/
│   ├── test_core.py                # PPRO KL 数学（CPU）
│   ├── test_packing.py             # token 对齐（CPU）
│   └── test_local_llm.py           # 本地后端 smoke（小模型）
└── PPRO_PLAN_V2.md                 # 本文档
```

---

## 2. 阶段零：克隆 + 环境（先决条件）

```bash
cd /data/chenzhiyu/AOrchestra
mkdir -p third_party
# 干净克隆（不要 copy 被改过的那份）；若无外网，可从本地干净 commit 起一个新 worktree
git clone https://github.com/langfengQ/verl-agent.git third_party/verl-agent
# 安装为可编辑依赖（verl 包名是 verl，agent_system 在其内）
cd third_party/verl-agent && pip install -e . && cd ../..
# Qwen3-4B 权重软链，避免重复占盘
ln -s /data/chenzhiyu/verl-agent/models/Qwen3-4B /data/chenzhiyu/AOrchestra/models/Qwen3-4B
```

依赖核对：`torch / transformers`（阶段一必需）；阶段二额外需要 verl-agent 的训练依赖
（megatron 或 fsdp、flash-attn 等，按 verl-agent `requirements.txt`）。vllm 可选。

> 若环境无外网：用现有 `/data/chenzhiyu/verl-agent` 的 `git log` 找到我改动前的 commit
> （`9f7a96c`/`bdf44b5` 之类的上游 commit），`git worktree add` 出一份干净树到
> `third_party/verl-agent`。**关键是这份树里没有任何 aorchestra 改动。**

---

## 3. 阶段一：用本地 Qwen3-4B 替代 API，把编排跑起来

**目标**：不动 AOrchestra 业务代码，让 `MainAgent`/`SubAgent` 的所有 LLM 调用打到本地 Qwen3-4B，
验证 GAIA/SWE-bench 编排链路能在本地模型下端到端跑通（先不训练）。

### 3.1 本地后端 `aorchestra_ppro/local_llm/hf_backend.py`
实现一个与 `AsyncLLM` **同接口**的类（`async def __call__(self, prompt, max_tokens=None) -> str`）：
- 用 `transformers.AutoModelForCausalLM` + `AutoTokenizer` 加载 `models/Qwen3-4B`，`device_map="auto"`、`torch_dtype=bfloat16`。
- 把 AOrchestra 传入的 `prompt`（str 或 message list）走 Qwen3 chat template → `generate`。
- 维持 `get_usage_summary()` 等方法的形状（AOrchestra 多处依赖），token 数本地统计。
- 单实例全局复用（避免每次委派都重载 7.6G 权重）：用模块级单例 + 锁。

### 3.2 注入 `aorchestra_ppro/local_llm/patch.py`
- 提供 `enable_local_backend(model_path, ...)`：**运行时猴子补丁** `base.engine.async_llm.create_llm_instance`，
  让任何 `create_llm_instance(...)` 返回上面的本地后端实例（无视 model 名/alias）。
- 不改 `async_llm.py` 文件本身，只在进程启动时 import 一次本补丁。

### 3.3 阶段一入口 `training/run_stage1_infer.py`
```python
from aorchestra_ppro.local_llm.patch import enable_local_backend
enable_local_backend("/data/chenzhiyu/AOrchestra/models/Qwen3-4B")
# 然后照常跑 AOrchestra 现成 bench（小样本、单并发）
# 例如直接调用 bench_aorchestra_gaia.py 的入口，或跑几条 SWE-bench 任务
```
**验收**：
- 能产出完整 trace（parent 多次 attempt + 至少一次 `delegate_task` + child 执行 + finish）。
- 打印 token 用量、reward（benchmark 打分），无 API key 依赖。
- 记录一次 parent→child 的 prompt/response，供阶段二对齐核对。

> 阶段一**完全不碰 PPRO**，目的就是把"本地模型 + AOrchestra 编排"这条最易出问题的链路先打通。
> 可选优化：若 transformers 太慢，切 `vllm_backend.py`（起一个本地 OpenAI-compatible server，
> AOrchestra 的 `base_url` 指过去，连猴子补丁都省了）。

---

## 4. 阶段二：PPRO 训练（借 verl-agent 框架，代码全在 AOrchestra）

PPRO 数学回顾（论文 Eq.4–16，与前两版一致）：
- 子侧执行纠错：`L_child = L_GRPO + λ_s·E_t[KL(p^s_t‖m_t)]`，`m=½(p^s+p^p)`
- 父侧派发纠错：`Ã^p_k = A_GRPO − β·P_del`，`P_del=mean_t KL(p^p_t‖m_t)`，**reward 不变 R'=R**
- `p^s`=child 受限上下文分布；`p^p`=parent 完整上下文对同一串 child token 的特权分布

### 4.1 数据流（全部由 AOrchestra 侧代码驱动）
```
verl fit() 循环（verl 本体，不改）
 └─ rollout：调用 AOrchestraEnvManager（AOrchestra 侧）驱动 parent/child 生成
      · generate_fn 包 verl 的 actor_rollout_wg.generate_sequences（单一 θ）
      · driver 逐 token 打 role(1父/2派发/3子/0obs) + 记录父完整前缀
      · packing 产出"每个 child 段一行"的样本：
          [child_prompt|child_tok] → p^s ; [parent_prefix|child_tok] → p^p
 └─ reward：AOrchestraRewardManager 把 benchmark 打分写到末 token（R'=R）
 └─ advantage：GRPO（verl 本体）
 └─ actor 更新：用 AOrchestra 侧的 actor mixin
      · 特权父前向得 p^p → JS 混合 m → child KL 加进 loss（D1）
      · 派发 token advantage 减 β·P_del（D2）
```

### 4.2 难点：不改 verl 本体怎么把这些挂进去（§6.2 详述）
verl 的 `make_envs`/`reward_manager`/actor 是硬编码 import。三种合规手段（都写在 AOrchestra 侧）：
1. **env / reward**：verl 的 `reward_manager` 走 `config.reward_model.reward_manager` 字符串选择，
   但分支是硬编码——用 **import 钩子**在 `agent_system.reward_manager` 被 import 后，向其模块
   注入 `AOrchestraRewardManager` 属性；`make_envs` 同理对 `env_name=="aorchestra"` 分支用
   **`sys.modules` 级补丁**或包装 `make_envs`。
2. **actor 的 PPRO 前向/loss**：用 **子类 + 配置切换** 或 **运行时方法替换**
   （`DataParallelPPOActor.update_policy = ppro_update_policy`）在训练进程启动时打补丁。
3. **自定义训练 entrypoint**：写 `training/main_ppro.py`，它先 import AOrchestra 的
   `registry/inject.py`（完成所有补丁），再调用 verl 的 `main_ppo` 主函数。这样
   "注入"全部发生在 AOrchestra 侧，verl 文件零改动。

> 推荐主用手段 3（自定义 entrypoint + 集中注入），辅以手段 1/2 的具体补丁。

### 4.3 各模块职责（对应前两版已验证过的逻辑，这里全部落到 AOrchestra 侧）

- `ppro/core.py`：`compute_ppro_token_kls(child_logits, parent_logits, τ)` →
  `KL(p^s‖m)`, `KL(p^p‖m)`。（已在前版验证：恒等→0、JSD∈[0,ln2]、梯度可回传）
- `ppro/advantage_penalty.py`：`apply_parent_dispatch_penalty(batch, β, λ_p)` →
  只改派发 token 的 advantage，绝不碰 reward/归一化。
- `ppro/actor_mixin.py`：提供 `ppro_update_policy`，内容=verl 原 `update_policy`
  + 特权父第二次前向 + child KL 加 loss + 按 `(uid,seg)` 的 `P_del` 表改 advantage。
  通过补丁挂到 `DataParallelPPOActor`。
- `env/driver.py` + `env/packing.py` + `env/env_manager.py`：同前版（AOrchestra 编排→
  role 标签→双序列样本），**per-child-segment 布局**保证 p^s/p^p 逐 token 对齐。
- `reward/aorchestra_reward.py`：GAIA/SWE-bench/TerminalBench 打分→标量 R。

### 4.4 是否要全词表 vs top-K？
- Qwen3-4B 词表约 15 万。若序列短、batch 小，**全词表**（前版做法）实现简单，先用它跑通。
- 若显存吃紧（长序列），再切 **top-K+残差桶**（WIDESEEK_R1 版做法）。
- 方案默认：**阶段二先全词表跑通小规模**，把 top-K 作为后续优化项（配置开关 `ppro.kl_mode: full|topk`）。

---

## 5. 配置（`training/config/ppro_qwen3_4b.yaml`）

复用 verl 的 ppo_trainer.yaml 结构，AOrchestra 侧 override（不改 verl 的 yaml）：
```yaml
actor_rollout_ref:
  model: { path: /data/chenzhiyu/AOrchestra/models/Qwen3-4B }
  actor:
    ppro: { enable: true, mode: full, lambda_s: 0.1, beta: 0.5, temperature: 1.0, kl_mode: full }
algorithm: { adv_estimator: grpo }
reward_model: { reward_manager: aorchestra }
env:
  env_name: aorchestra
  rollout: { n: 8 }        # GRPO 组大小，需 >1
  aorchestra:
    benchmark: swebench    # gaia | swebench | terminalbench
    tasks_file: /data/chenzhiyu/AOrchestra/training/config/tasks.jsonl
    max_attempts: 8
    max_child_steps: 15
    max_new_tokens: 1024
```

启动 `training/run_ppro_train.sh`：
```bash
python -m training.main_ppro --config training/config/ppro_qwen3_4b.yaml \
  actor_rollout_ref.actor.ppro.mode=full   # full|child_only|parent_only|grpo_only
```

---

## 6. 关键实现细节

### 6.1 阶段一本地后端的接口契约
AOrchestra 多处用 `self.llm.get_usage_summary()`, `create_llm_instance(LLMsConfig.default().get(model))`，
本地后端必须复刻这些方法名与返回 dict 形状（`total_cost/total_input_tokens/...`），否则 runner 报错。

### 6.2 "不改 verl 本体"的注入清单（写在 `registry/inject.py`）
| verl 硬编码点 | AOrchestra 侧注入方式 |
|---|---|
| `agent_system.environments.make_envs` 的 `env_name` 分支 | 包装：`import agent_system.environments.env_manager as M; M.make_envs = wrap(M.make_envs)`，命中 `aorchestra` 时返回 `AOrchestraEnvManager` |
| `agent_system.reward_manager` 选择 | 向该模块注入 `AOrchestraRewardManager`，并让 `main_ppo` 的字符串分支命中（用 entrypoint 预置 `reward_manager=aorchestra` 时，提前 monkeypatch `main_ppo` 的查表）|
| `DataParallelPPOActor.update_policy` | 启动时 `Actor.update_policy = ppro_update_policy`（仅在 `ppro.enable` 时）|
| `core_algos` 的 PPRO KL | 不依赖 verl，纯 AOrchestra 包内实现，actor mixin 直接 import |

全部在 `training/main_ppro.py` 顶部 `import aorchestra_ppro.registry.inject` 一次完成。

### 6.3 token 对齐（最高风险，沿用前版已验证方案）
per-child-segment：`[child_prompt|child_tok]`（→p^s）与 `[parent_prefix|child_tok]`（→p^p）
共享同一串 child_tok 后缀 → 第 t 个预测位置必对同一 token。CPU 单测强制校验。

---

## 7. 实施路线（验收点）

| 阶段 | 内容 | 文件 | 验收 |
|---|---|---|---|
| **S0** | 克隆干净 verl-agent + pip install -e + 软链 Qwen3-4B | `third_party/` | `python -c "import verl, agent_system"` 通过 |
| **S1** | 本地后端 + 补丁 + 阶段一入口 | `local_llm/*`, `run_stage1_infer.py` | Qwen3-4B 跑通一条 SWE-bench/GAIA 编排，出 trace+reward |
| **S2a** | PPRO 算子 + reward + env/driver/packing（CPU 单测） | `ppro/core.py`, `env/*`, `reward/*` | `tests/ppro/` 全绿（KL 数学、token 对齐） |
| **S2b** | 注入层 + 自定义 entrypoint，GRPO-only 跑通（不开 PPRO） | `registry/inject.py`, `main_ppro.py` | 小规模 1~2 step 训练不崩，loss 有限 |
| **S2c** | child KL（D1）→ `child_only` 消融 | `ppro/actor_mixin.py` | loss 含 ppro_child_kl，曲线稳定 |
| **S2d** | parent penalty（D2）→ `parent_only`→`full` | `ppro/advantage_penalty.py` | 仅派发 token advantage 变化（断言）|
| **S3** | 评测 + 四组消融（GRPO/Child/Parent/Full） | `eval_ppro.py`, configs | 能力指标 + delegation precision 等 |

**先做 S0→S1**（你明确要求先把 Qwen3-4B 推理跑起来），跑通后再进 S2。

---

## 8. 风险

- **transformers 推理慢**：阶段一可接受（只为跑通）；阶段二 rollout 用 verl 的 vllm/sglang 引擎（需装）。
- **猴子补丁脆弱**：verl 升级可能挪动 import 点；用集中 `inject.py` + 启动时断言"补丁已生效"。
- **特权父前向显存**：全词表大模型翻倍；长序列时切 top-K（配置开关）。
- **单层委派**（匹配论文）；深层递归不在范围。
- **干净克隆**：务必从 origin 拉，别 copy `/data/chenzhiyu/verl-agent`（已被污染）。
</content>
