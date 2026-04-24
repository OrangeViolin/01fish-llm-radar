"""最终加速版：
- 扫描所有未完成 (model, bench) 组合
- 每 model 内所有未完成 bench 并行（不再串行）
- 每 runner 内部 concurrency=12（翻倍）
- 最多同时 36 个 runner 在跑（用信号量限制）
"""
import asyncio
import time
from pathlib import Path

ROOT = Path(__file__).parent
VENV_PY = ROOT / ".venv" / "bin" / "python"

MODELS = [
    "deepseek-v4-pro", "deepseek-v4-flash",
    "xiaomi/mimo-v2.5-pro", "xiaomi/mimo-v2.5",
    "tencent/hunyuan-a13b-instruct", "tencent/hy3-preview:free",
    "qwen/qwen3-max-thinking", "qwen/qwen3.6-plus", "qwen/qwen3.5-397b-a17b",
    "moonshotai/kimi-k2.6", "moonshotai/kimi-k2.5",
    "z-ai/glm-5", "z-ai/glm-4.7", "z-ai/glm-4.7-flash", "z-ai/glm-5.1",
    "minimax/minimax-m2.7", "minimax/minimax-m2.5",
    "stepfun/step-3.5-flash",
    "bytedance-seed/seed-1.6", "bytedance-seed/seed-2.0-mini",
]
NEW_BENCHES = ["ceval", "ifeval", "math", "mmlu-pro", "humaneval"]  # 去掉 mmlu-full
N = 50
CONCURRENCY = 12  # 每 runner 内并发（从 5 提到 12）
MAX_PARALLEL_RUNNERS = 40  # 最多同时 40 个 runner


def slug(m):
    return m.replace("/", "__").replace(":", "__")


def is_done(model, bench):
    return (ROOT / "results" / "raw" / f"{bench}-{slug(model)}.summary.json").exists()


async def run_one(sem, model, bench):
    async with sem:
        t0 = time.time()
        log = ROOT / "results" / "raw" / f"orch5-{slug(model)}-{bench}.log"
        cmd = [str(VENV_PY), "runner.py", "--model", model, "--bench", bench,
               "--n", str(N), "--concurrency", str(CONCURRENCY)]
        with log.open("w") as f:
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=f, stderr=asyncio.subprocess.STDOUT, cwd=str(ROOT))
            rc = await proc.wait()
        dur = time.time() - t0
        print(f"[{model}/{bench}] rc={rc} {dur:.0f}s")
        return (model, bench, rc, dur)


async def main():
    # 挑出所有未完成组合
    todo = [(m, b) for m in MODELS for b in NEW_BENCHES if not is_done(m, b)]
    print(f"to-do: {len(todo)} combos, max parallel={MAX_PARALLEL_RUNNERS}, per-runner concurrency={CONCURRENCY}")
    for m, b in todo:
        print(f"  - {m}/{b}")

    sem = asyncio.Semaphore(MAX_PARALLEL_RUNNERS)
    t0 = time.time()
    tasks = [run_one(sem, m, b) for m, b in todo]
    results = await asyncio.gather(*tasks)
    ok = sum(1 for r in results if r[2] == 0)
    print(f"\n===== {ok}/{len(results)} ok in {time.time()-t0:.0f}s =====")


if __name__ == "__main__":
    asyncio.run(main())
