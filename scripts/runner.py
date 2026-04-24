"""
DeepSeek V4 Pro / Flash 评测 runner

benchmark 配置对齐 One-Eval (bench_gallery.json + bench_config.json)
- GSM8K: openai/gsm8k main/test, key2_qa 类型
- MMLU-Math: cais/mmlu 5 个数学子集 test split

运行:
    python runner.py --model deepseek-v4-pro --bench gsm8k --n 100
    python runner.py --model deepseek-v4-flash --bench mmlu --n 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

import benches as _benches

load_dotenv(Path(__file__).parent / ".env")

RAW_DIR = Path(__file__).parent / "results" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def resolve_provider(model: str) -> tuple[str, str, dict]:
    """根据模型名路由到 provider。返回 (api_key, base_url, extra_body)
    只有裸名 deepseek-v4-pro/flash 走 DeepSeek 官方 API，其他全走 OpenRouter
    """
    if model in ("deepseek-v4-pro", "deepseek-v4-flash"):
        return (
            os.environ["DEEPSEEK_API_KEY"],
            os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            {},
        )
    # 自部署 vLLM / Ollama / 任意 OpenAI 兼容 endpoint
    if model.startswith("custom/"):
        return (
            os.environ.get("CUSTOM_API_KEY", "dummy"),
            os.environ["CUSTOM_BASE_URL"],
            {},
        )
    # 硅基流动
    if model.startswith("siliconflow/"):
        return (
            os.environ["SILICONFLOW_API_KEY"],
            os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
            {},
        )
    # 火山引擎（字节 Doubao 官方）
    if model.startswith("volces/") or model.startswith("doubao-"):
        return (
            os.environ["VOLCES_API_KEY"],
            os.environ.get("VOLCES_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"),
            {},
        )
    provider_group = model.split("/", 1)[0] if "/" in model else None
    # 已知可用的 (模型前缀 → OR provider slug) 映射，其他模型不强制 provider，
    # 让 OR 在账号 allowlist 内自动选可用 endpoint
    KNOWN_PROVIDERS = {
        "xiaomi": "xiaomi",
        "qwen": "qwen",
        "moonshotai": "moonshotai",
        "z-ai": "z-ai",
        "minimax": "minimax",
        "stepfun": "stepfun",
        "deepseek": "deepseek",
        "bytedance-seed": "seed",
    }
    or_provider = KNOWN_PROVIDERS.get(provider_group)
    extra = {"provider": {"only": [or_provider]}} if or_provider else {}
    return (
        os.environ["OPENROUTER_API_KEY"],
        os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        extra,
    )


def slugify_model(model: str) -> str:
    return model.replace("/", "__")

# bench loader / scorer 已迁移到 benches.py


async def call_once(client: AsyncOpenAI, model: str, prompt: str, extra_body: dict, max_tokens: int = 8192) -> dict:
    t0 = time.time()
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            extra_body=extra_body or None,
        )
        elapsed = time.time() - t0
        choice = resp.choices[0]
        msg = choice.message
        usage = resp.usage
        u = usage.model_dump() if hasattr(usage, "model_dump") else {}
        details = u.get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens")
        # 有的 provider 把 reasoning 放在 message.reasoning，deepseek 放在 reasoning_content
        reasoning_text = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        return {
            "ok": True,
            "content": msg.content or "",
            "reasoning": reasoning_text,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": reasoning_tokens,
            "elapsed_s": elapsed,
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "elapsed_s": time.time() - t0}


async def run_item(client, sem, model, item, max_tokens, scorer, extra_body):
    async with sem:
        res = await call_once(client, model, item["prompt"], extra_body, max_tokens=max_tokens)
    record = {**item, **res}
    if res.get("ok"):
        try:
            record["correct"] = scorer(res["content"], item.get("gold"), item)
        except TypeError:
            # 兼容旧签名 scorer(output, gold)
            record["correct"] = scorer(res["content"], item.get("gold"))
    else:
        record["correct"] = 0
    return record


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, choices=list(_benches.BENCHES.keys()))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()

    loader, scorer = _benches.BENCHES[args.bench]
    items = loader(args.n)

    api_key, base_url, extra_body = resolve_provider(args.model)
    slug = slugify_model(args.model)
    print(f"[{args.model}] {args.bench} n={len(items)} concurrency={args.concurrency} max_tokens={args.max_tokens} base={base_url}")

    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=300.0)
    sem = asyncio.Semaphore(args.concurrency)

    t0 = time.time()
    tasks = [run_item(client, sem, args.model, it, args.max_tokens, scorer, extra_body) for it in items]
    results = []
    for fut in tqdm.as_completed(tasks, total=len(tasks), desc=f"{args.model}/{args.bench}"):
        results.append(await fut)
    results.sort(key=lambda r: r["id"])
    elapsed = time.time() - t0

    out_path = RAW_DIR / f"{args.bench}-{slug}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = sum(1 for r in results if r.get("ok"))
    correct = sum(1 for r in results if r.get("correct"))
    trunc = sum(1 for r in results if r.get("finish_reason") == "length")
    total_in = sum(r.get("prompt_tokens") or 0 for r in results)
    total_out = sum(r.get("completion_tokens") or 0 for r in results)
    total_reason = sum(r.get("reasoning_tokens") or 0 for r in results if r.get("reasoning_tokens"))

    summary = {
        "model": args.model,
        "bench": args.bench,
        "n": len(items),
        "api_ok": ok,
        "correct": correct,
        "accuracy": round(correct / len(items), 4),
        "truncated_length": trunc,
        "prompt_tokens_total": total_in,
        "completion_tokens_total": total_out,
        "reasoning_tokens_total": total_reason,
        "elapsed_s": round(elapsed, 1),
    }
    summary_path = RAW_DIR / f"{args.bench}-{slug}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
