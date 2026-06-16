# Qwen3-4B 启动流程

> 用本地 Qwen3-4B（替代 API）在 AOrchestra 上跑推理 / SWE-bench 评测的完整流程。
> 环境：conda `ppro`（python `/data/miniconda3/envs/ppro/bin/python`）。
> 模型：`/data/chenzhiyu/AOrchestra/models/Qwen3-4B`（软链到本地权重）。

---

## 0. 前置条件（一次性，均已就绪）

| 项 | 状态 / 路径 |
|---|---|
| conda 环境 `ppro` | `/data/miniconda3/envs/ppro/bin/python` |
| Qwen3-4B 权重 | `models/Qwen3-4B`（软链） |
| 干净 verl-agent | `third_party/verl-agent` |
| Docker | SWE-bench 在容器内执行，需可用（`docker info`） |
| SWE-bench_Verified 数据集 | 本地已缓存，无需联网 |

所有命令在 `cd /data/chenzhiyu/AOrchestra` 下执行。

---

## 1. 关键文件清单

| 文件 | 作用 |
|---|---|
| `training/serve_qwen3_4b.sh` | **单卡** vLLM server（GPU0，调试/smoke 用） |
| `training/serve_qwen3_4b_4gpu.sh` | **4 卡 DP** vLLM server（GPU0-3，并行评测用） |
| `training/smoke_local_infer.py` | 直连验证：AsyncLLM → 本地 Qwen3-4B |
| `config/model_config.yaml` | AOrchestra 模型配置，3 个别名全指向本地 vLLM |
| `config/benchmarks/aorchestra_swebench.yaml` | SWE-bench 配置（1 任务、单并发，调试） |
| `config/benchmarks/aorchestra_swebench_4gpu.yaml` | SWE-bench 配置（20 任务、并发 8，4 卡） |

> `config/model_config.yaml` 把 `policy` / `Qwen3-4B` / `gemini-3-flash-preview` 三个别名
> 全部指到 `http://127.0.0.1:8000/v1`，于是 MainAgent / SubAgent / trace 摘要都走本地模型，不外呼 API。

---

## 2. 方式 A：单卡快速验证（smoke）

```bash
cd /data/chenzhiyu/AOrchestra

# 1) 起单卡 server（GPU0，加载约 70s）
CUDA_VISIBLE_DEVICES=0 nohup bash training/serve_qwen3_4b.sh 8000 > /tmp/vllm_qwen3.log 2>&1 &
until curl -s http://127.0.0.1:8000/health >/dev/null; do sleep 5; done; echo SERVER_READY

# 2) 验证本地推理通了
/data/miniconda3/envs/ppro/bin/python training/smoke_local_infer.py
#   预期末尾: *** S1 LOCAL INFERENCE SMOKE PASSED ***
```

---

## 3. 方式 B：4 卡并行多任务 SWE-bench 评测（推荐）

### 3.1 启动（三步）

```bash
cd /data/chenzhiyu/AOrchestra

# 1) 停掉可能在跑的旧 server / 旧评测，释放 GPU
pkill -f "vllm.entrypoints.openai.api_server"          # 停所有 vLLM server
pkill -f "bench_aorchestra_swebench.py"                # 停所有旧评测
sleep 5

# 2) 起 4 卡 DP server（GPU0-3 各一个 Qwen3-4B 副本，单端口 8000 自动负载均衡；加载约 1-2 分钟）
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup bash training/serve_qwen3_4b_4gpu.sh 8000 "0,1,2,3" \
    > /tmp/vllm_qwen3_4gpu.log 2>&1 &
until curl -s http://127.0.0.1:8000/health >/dev/null; do sleep 5; done; echo SERVER_READY

# 3) 启动 20 任务并行评测（并发 8）
nohup /data/miniconda3/envs/ppro/bin/python bench_aorchestra_swebench.py \
    --config config/benchmarks/aorchestra_swebench_4gpu.yaml \
    > /tmp/swebench_4gpu.log 2>&1 &
echo "评测已启动, PID: $!"
```

### 3.2 监控

```bash
# 实时编排日志
tail -f /tmp/swebench_4gpu.log

# 4 卡是否都在工作（0-3 应有显存占用 + 利用率）
watch -n 2 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader'

# server 日志（看推理请求）
tail -f /tmp/vllm_qwen3_4gpu.log

# 结果汇总（成功率 / reward）
cat workspace/logs/swebench_qwen3_4b_4gpu/results.csv

# 每个任务的完整 trace
ls workspace/logs/swebench_qwen3_4b_4gpu/trajectories/
```

### 3.3 关停

```bash
pkill -f "bench_aorchestra_swebench.py"                 # 停评测
pkill -f "vllm.entrypoints.openai.api_server"           # 停 server
# 残留 SWE-bench 容器清理（可选）
docker ps --filter "ancestor=swebench" -q | xargs -r docker rm -f
```

---

## 4. 设计说明

- **为什么 DP=4 而非 TP=4**：Qwen3-4B 仅 4B，单张 80G 卡放得下整模型。
  数据并行（每卡一个完整副本）吞吐 ≈ 4×；张量并行（切分单模型）会因卡间通信反而变慢。
  小模型用 DP 是正解。
- **并发对应关系**：`max_concurrency: 8` = 同时 8 个 SWE-bench 任务 → 每任务的 LLM 请求被
  vLLM 负载均衡到 4 个副本 → 4 卡吃满。同时意味着 **8 个 Docker 容器并存**（每任务一个）。
- **served-model-name = `policy`**：父子共享单一模型 θ 的别名（与后续 PPRO 训练一致）。

---

## 5. 可调项

| 想做的事 | 怎么改 |
|---|---|
| 跑更多任务 | `config/benchmarks/aorchestra_swebench_4gpu.yaml` 的 `max_tasks`（现 20） |
| 提高并发 | 同文件 `max_concurrency`（现 8；升到 16 更满，但 Docker 容器数翻倍，注意内存） |
| 指定任务 | 命令加 `--tasks "sympy__sympy-19954,django__django-11848"` |
| 换 4-7 号卡 | `bash training/serve_qwen3_4b_4gpu.sh 8000 "4,5,6,7"`，且 `CUDA_VISIBLE_DEVICES=4,5,6,7` |
| 跳过已完成任务 | 命令加 `--skip-completed` |

---

## 6. 排错

| 现象 | 处理 |
|---|---|
| server 起不来 / 端口被占 | 先 `pkill -f vllm...`，`nvidia-smi` 确认 GPU 释放，再起 |
| `health` 一直不返回 200 | 看 `/tmp/vllm_qwen3_4gpu.log`；4 副本加载较慢，多等 1-2 分钟 |
| 评测里 YAML 报错 | 确认 `config/model_config.yaml` 无多余行（曾因脏行 `</content>` 报错，已修） |
| 任务大量失败 | Qwen3-4B 是 4B 小模型，SWE-bench 较难，success rate 偏低属正常；本流程目的是验证**本地模型 + 编排链路**，非刷分 |
| Qwen3 输出带 `<think>` 影响 JSON 解析 | prompt 末尾加 `/no_think`，或在 server 端配关闭 thinking 的 chat template |

---

## 7. 下一步

本流程验证「本地 Qwen3-4B + AOrchestra 编排 / 评测」。
PPRO **训练**是后续阶段（`aorchestra_ppro/` 下的 env/driver/packing/ppro + 注入层，借 verl-agent 框架），
见 `PPRO_PLAN_V2.md`。
