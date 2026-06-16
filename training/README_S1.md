# S1 启动说明:用本地 Qwen3-4B 跑 AOrchestra 推理

S0 是环境准备(无推理代码)。**推理从 S1 开始**:起一个本地 vLLM server 跑 Qwen3-4B,
AOrchestra 把 `base_url` 指向它,即可零改动用本地模型替代 API。

## 一、启动步骤

```bash
# 0) 用 ppro 环境
conda activate ppro          # 或直接用 /data/miniconda3/envs/ppro/bin/python

# 1) 起本地 vLLM server(后台),加载 Qwen3-4B 约 70s
cd /data/chenzhiyu/AOrchestra
CUDA_VISIBLE_DEVICES=0 nohup bash training/serve_qwen3_4b.sh 8000 > /tmp/vllm_qwen3.log 2>&1 &

# 2) 等就绪(返回 200 即可)
until curl -s http://127.0.0.1:8000/health >/dev/null; do sleep 5; done; echo READY

# 3) 验证本地推理通了
/data/miniconda3/envs/ppro/bin/python training/smoke_local_infer.py
#   预期末尾: *** S1 LOCAL INFERENCE SMOKE PASSED ***
```

## 二、让 AOrchestra 的 benchmark 走本地模型

AOrchestra 的 `bench_aorchestra_*.py` 读 `config/model_config.yaml`。把本地配置拷过去:

```bash
cp training/config/model_config_local.yaml config/model_config.yaml
```

该配置把 `policy` / `Qwen3-4B` / `gemini-3-flash-preview`(delegate.py 硬编码的摘要模型)
三个别名全部指到 `http://127.0.0.1:8000/v1`,于是 MainAgent / SubAgent / trace 摘要
全部走本地 Qwen3-4B,**不外呼任何 API**。

然后照常跑(小样本验证编排链路):
```bash
# 例:GAIA 单任务(还需 JINA_API_KEY/SERPER_API_KEY 给搜索工具;若只验证编排可先跳过需联网的任务)
/data/miniconda3/envs/ppro/bin/python bench_aorchestra_swebench.py \
    --config config/benchmarks/aorchestra_swebench.yaml --tasks <task_id> --max_concurrency 1
```

## 三、文件清单(均在 AOrchestra 下)

| 文件 | 作用 |
|---|---|
| `training/serve_qwen3_4b.sh` | 启动 vLLM OpenAI server(served-model-name=`policy`) |
| `training/config/model_config_local.yaml` | AOrchestra 指向本地 server 的模型配置 |
| `training/smoke_local_infer.py` | 直连验证:AsyncLLM → 本地 Qwen3-4B |

## 四、关停 / 排错

```bash
# 关 server
pkill -f "vllm.entrypoints.openai.api_server"
# 看日志
tail -f /tmp/vllm_qwen3.log
# GPU 占用
nvidia-smi
```

- Qwen3 默认带 `<think>...</think>` 推理段。若 AOrchestra 的 JSON 解析受影响,
  可在 prompt 末尾加 `/no_think`,或在 server 端配 chat template 关闭 thinking。
- server 默认占 1 张卡(`CUDA_VISIBLE_DEVICES=0`)、显存利用率 0.6、max-len 16384,
  按需在 `serve_qwen3_4b.sh` 调整。

## 五、下一步(S2:PPRO 训练)

S1 只验证"本地模型 + AOrchestra 编排"。S2 才写 PPRO 训练代码
(`aorchestra_ppro/` 下的 env/driver/packing/ppro + 注入层),借 verl-agent 框架训练。
见 `PPRO_PLAN_V2.md`。
