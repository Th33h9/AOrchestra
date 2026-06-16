#!/usr/bin/env bash
# S1: 启动本地 Qwen3-4B 的 vLLM OpenAI 兼容 server。
# 之后 AOrchestra 的 config/model_config.yaml 把 base_url 指向 http://127.0.0.1:8000/v1
# 即可让全部 MainAgent/SubAgent 调用打到本地模型(AOrchestra 代码零改动)。
set -x
PPRO_PY=/data/miniconda3/envs/ppro/bin/python
MODEL=/data/chenzhiyu/AOrchestra/models/Qwen3-4B
PORT=${1:-8000}
# served-model-name 用 "policy"(训练期父子共享的单一模型别名)
exec $PPRO_PY -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name policy Qwen3-4B \
  --port "$PORT" \
  --host 127.0.0.1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.6 \
  --dtype bfloat16 \
  --trust-remote-code
