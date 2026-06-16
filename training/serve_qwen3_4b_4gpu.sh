#!/usr/bin/env bash
# 4 卡数据并行(DP=4)的本地 Qwen3-4B vLLM server。
# 4 张卡各跑一个完整 Qwen3-4B 副本,vLLM 在单一 8000 端口后自动做负载均衡。
# 对 4B 小模型,DP(每卡一副本)比 TP(切分单模型)吞吐高很多,适合多任务并发评测。
#
# 用法: bash training/serve_qwen3_4b_4gpu.sh        # 占 GPU 0-3
#       bash training/serve_qwen3_4b_4gpu.sh 8000 "4,5,6,7"   # 指定端口与卡
set -x
PPRO_PY=/data/miniconda3/envs/ppro/bin/python
MODEL=/data/chenzhiyu/AOrchestra/models/Qwen3-4B
PORT=${1:-8000}
GPUS=${2:-"0,1,2,3"}

export CUDA_VISIBLE_DEVICES="$GPUS"
# served-model-name 用 "policy"(父子共享的单一 theta 别名)
exec $PPRO_PY -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name policy Qwen3-4B \
  --port "$PORT" \
  --host 127.0.0.1 \
  --data-parallel-size 4 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --trust-remote-code
