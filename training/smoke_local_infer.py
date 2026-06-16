#!/usr/bin/env python
"""S1 smoke: 直接用 AOrchestra 的 AsyncLLM 打本地 vLLM server,验证本地推理通了。

先在另一个终端起 server:  bash training/serve_qwen3_4b.sh
再跑:  /data/miniconda3/envs/ppro/bin/python training/smoke_local_infer.py
"""
import asyncio
import os
import sys

sys.path.insert(0, "/data/chenzhiyu/AOrchestra")
# 让 LLMsConfig 读到本地 model_config(放到 config/ 下,或用环境变量指)
os.environ.setdefault("AUTOENV_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
os.environ.setdefault("AUTOENV_OPENAI_API_KEY", "EMPTY")

from base.engine.async_llm import AsyncLLM, LLMConfig


async def main():
    cfg = LLMConfig({
        "model": "policy",
        "base_url": "http://127.0.0.1:8000/v1",
        "key": "EMPTY",
        "temperature": 0.7,
        "top_p": 0.9,
    })
    llm = AsyncLLM(cfg)
    prompt = "You are an orchestrator. Reply with one short JSON: {\"action\": \"complete\", \"answer\": \"hello from Qwen3-4B\"}"
    print(">>> sending prompt to local vLLM Qwen3-4B ...")
    resp = await llm(prompt, max_tokens=128)
    print(">>> RESPONSE:\n", resp)
    print(">>> USAGE:", llm.get_usage_summary().get("total_tokens"), "tokens")
    print("\n*** S1 LOCAL INFERENCE SMOKE PASSED ***")


if __name__ == "__main__":
    asyncio.run(main())
