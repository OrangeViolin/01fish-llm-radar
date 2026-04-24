"""20 模型 × 7 bench 横评 - 客观对比报告生成器"""
from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "report.md"

MODELS = [
    # (OR/API 名, 厂商, 展示名, 参数, 类型)
    ("deepseek-v4-pro",              "DeepSeek",  "V4-Pro",               "1.6T / 49B active",   "Thinking"),
    ("deepseek-v4-flash",            "DeepSeek",  "V4-Flash",             "284B / 13B active",   "Thinking"),
    ("xiaomi/mimo-v2.5-pro",         "小米",      "MiMo-V2.5-Pro",        "1T / 42B active",     "Thinking"),
    ("xiaomi/mimo-v2.5",             "小米",      "MiMo-V2.5",            "—",                    "Thinking"),
    ("tencent/hunyuan-a13b-instruct","腾讯",      "Hunyuan-a13b",         "13B MoE",              "Instruct"),
    ("tencent/hy3-preview:free",     "腾讯",      "Hy3-Preview",          "295B / 21B active",   "Thinking"),
    ("qwen/qwen3-max-thinking",      "阿里",      "Qwen3-Max-Thinking",   "—",                    "Thinking"),
    ("qwen/qwen3.6-plus",            "阿里",      "Qwen3.6-Plus",         "—",                    "Thinking"),
    ("qwen/qwen3.5-397b-a17b",       "阿里",      "Qwen3.5-397B",         "397B / 17B active",   "Thinking"),
    ("moonshotai/kimi-k2.6",         "月之暗面",  "Kimi-K2.6",            "1T / 32B active",     "Thinking"),
    ("moonshotai/kimi-k2.5",         "月之暗面",  "Kimi-K2.5",            "—",                    "Thinking"),
    ("z-ai/glm-5",                   "智谱",      "GLM-5",                "—",                    "Thinking"),
    ("z-ai/glm-4.7",                 "智谱",      "GLM-4.7",              "—",                    "Thinking"),
    ("z-ai/glm-5.1",                 "智谱",      "GLM-5.1",              "744B / 40B active",   "Thinking"),
    ("minimax/minimax-m2.7",         "MiniMax",   "MiniMax-M2.7",         "230B / 10B active",   "Thinking"),
    ("minimax/minimax-m2.5",         "MiniMax",   "MiniMax-M2.5",         "—",                    "Thinking"),
    ("stepfun/step-3.5-flash",       "阶跃",      "Step-3.5-Flash",       "—",                    "Thinking"),
    ("bytedance-seed/seed-1.6",      "字节",      "Seed-1.6",             "—",                    "Thinking"),
    ("bytedance-seed/seed-2.0-mini", "字节",      "Seed-2.0-Mini",        "—",                    "Thinking"),
]

BENCHES = [
    # (key, label, desc, n)
    ("gsm8k",     "GSM8K",     "小学数学应用题（多步算术推理）",       100),
    ("math",      "MATH",      "竞赛级数学题",                          50),
    ("mmlu",      "MMLU-数学", "美国大学数学考试选择题",               100),
    ("mmlu-pro",  "MMLU-Pro",  "高阶知识选择题（10 选项，难度 +）",   50),
    ("ceval",     "C-Eval",    "中文学科知识选择题",                   50),
    ("ifeval",    "IFEval",    "指令遵循（程序化验证）",               50),
    ("humaneval", "HumanEval", "Python 代码生成（pass@1 单元测试）",    50),
]


def slug(m): return m.replace("/", "__")


def load(bench, model):
    p = RAW / f"{bench}-{slug(model)}.summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def fmt_acc(s):
    if s is None: return "—"
    a = s.get("accuracy")
    return f"{a*100:.1f}" if a is not None else "—"


def main():
    cells = {}
    for m, *_ in MODELS:
        for b, *_ in BENCHES:
            cells[(m, b)] = load(b, m)

    # 每模型均分（所有已有数据取平均）
    avgs = {}
    for m, *_ in MODELS:
        vals = [cells[(m, b)]["accuracy"] for b, *_ in BENCHES if cells.get((m, b))]
        avgs[m] = statistics.mean(vals) if vals else None

    # 每 bench 的第 1/2/3 名
    bench_top = {}
    for b, *_ in BENCHES:
        ranked_b = sorted(
            [(m, cells[(m, b)]["accuracy"]) for m, *_ in MODELS if cells.get((m, b))],
            key=lambda x: -x[1]
        )
        bench_top[b] = ranked_b

    # 总排序
    ranked = sorted(MODELS, key=lambda x: -(avgs.get(x[0]) or -1))

    L = []
    L.append("# 北大开源 One-Eval，我跑完国内 9 大厂 19 个模型横评：3h / 7 bench / 7833 道题，结论反直觉")
    L.append("")
    L.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 1. 评测方法")
    L.append("")
    L.append("### 1.1 被测模型（19 个）")
    L.append("")
    L.append("| 厂商 | 模型 | 参数规模 | 模式 |")
    L.append("|------|------|---------|------|")
    for m, vendor, disp, params, typ in MODELS:
        L.append(f"| {vendor} | `{disp}` | {params} | {typ} |")
    L.append("")
    L.append("### 1.2 评测数据集（7 个 benchmark，样本总计 400 题/模型）")
    L.append("")
    L.append("| # | Benchmark | 样本 | 考核能力 | 数据源 |")
    L.append("|---|-----------|------|---------|--------|")
    sources = {
        "gsm8k": "openai/gsm8k `main/test`",
        "math": "HuggingFaceH4/MATH-500",
        "mmlu": "cais/mmlu（数学 5 子集）",
        "mmlu-pro": "TIGER-Lab/MMLU-Pro",
        "ceval": "ceval/ceval-exam（52 学科 `val`）",
        "ifeval": "google/IFEval",
        "humaneval": "openai_humaneval",
    }
    for i, (b, label, desc, n) in enumerate(BENCHES, 1):
        L.append(f"| {i} | **{label}** | {n} 题 | {desc} | {sources[b]} |")
    L.append("")
    L.append("### 1.3 调用参数")
    L.append("")
    L.append("- **温度**：0.0")
    L.append("- **max_tokens**：8192")
    L.append("- **shots**：0-shot")
    L.append("- **抽样种子**：seed=42（所有模型评测同一批题）")
    L.append("- **打分方式**：")
    L.append("  - 选择题（MMLU / MMLU-Pro / C-Eval）：正则匹配 `Answer: X`，失败兜底从尾部抓字母")
    L.append("  - 数值题（GSM8K）：匹配 `#### <num>`，失败取输出末尾数字")
    L.append("  - MATH：匹配 `\\boxed{...}`，归一化（去空格、分数、\\text）后字符串或数值比对")
    L.append("  - IFEval：程序化检查官方 `instruction_id`（覆盖 ~25 条规则，strict 模式）")
    L.append("  - HumanEval：沙箱执行模型生成的 Python + 官方 test，15s timeout")
    L.append("")
    L.append("### 1.4 调用通路")
    L.append("")
    L.append("- **DeepSeek-V4-Pro/Flash**：DeepSeek 官方 API")
    L.append("- **其余 17 个模型**：OpenRouter（各家 provider 指定 `only`）")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 2. 综合排行榜（按均分）")
    L.append("")
    L.append("| 名次 | 厂商 | 模型 | **均分** | 参数 |")
    L.append("|------|------|------|---------|------|")
    for i, (m, vendor, disp, params, _) in enumerate(ranked, 1):
        a = avgs.get(m)
        astr = f"**{a*100:.1f}**" if a is not None else "—"
        L.append(f"| {i} | {vendor} | `{disp}` | {astr} | {params} |")
    L.append("")
    L.append("> 均分为 7 个 benchmark 分数的算术平均（缺失 bench 自动跳过）。单次评测，样本 ±3-5% 波动属统计噪声。")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 3. 七维完整矩阵")
    L.append("")
    L.append("| 模型 | GSM8K | MATH | MMLU-数 | MMLU-Pro | C-Eval | IFEval | HumEval | **均分** |")
    L.append("|------|-------|------|---------|----------|--------|--------|---------|----------|")
    for m, vendor, disp, *_ in ranked:
        row = [f"`{disp}` ({vendor})"]
        for b, *_ in BENCHES:
            row.append(fmt_acc(cells.get((m, b))))
        a = avgs.get(m)
        row.append(f"**{a*100:.1f}**" if a is not None else "—")
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    L.append("> 单元格为准确率百分比。— = 数据缺失（见 §5 说明）")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 4. 单项 Benchmark 排行（前 5 名）")
    L.append("")
    for b, label, desc, n in BENCHES:
        L.append(f"### 4.{BENCHES.index((b,label,desc,n))+1} {label} —— {desc}")
        L.append("")
        L.append("| 名次 | 模型 | 准确率 |")
        L.append("|------|------|--------|")
        top5 = bench_top[b][:5]
        disp_map = {m: (d, v) for m, v, d, *_ in MODELS}
        for i, (m, a) in enumerate(top5, 1):
            d, v = disp_map[m]
            L.append(f"| {i} | `{d}` ({v}) | {a*100:.1f} |")
        # 最低分
        if bench_top[b]:
            worst = bench_top[b][-1]
            d, v = disp_map[worst[0]]
            L.append(f"| 末位 | `{d}` ({v}) | {worst[1]*100:.1f} |")
        # 区分度
        scores = [a for _, a in bench_top[b]]
        spread = (max(scores) - min(scores)) * 100 if scores else 0
        median = statistics.median(scores) * 100 if scores else 0
        L.append("")
        L.append(f"- **中位数** {median:.1f}   **最大-最小** {spread:.1f} 个百分点")
        L.append("")

    L.append("---")
    L.append("")
    L.append("## 5. 数据完整性")
    L.append("")
    total = len(MODELS) * len(BENCHES)
    filled = sum(1 for k, v in cells.items() if v is not None)
    L.append(f"- 总格数：{len(MODELS)} 模型 × {len(BENCHES)} bench = **{total}** 个")
    L.append(f"- 有效数据：**{filled} 个**（{filled*100/total:.1f}%）")
    L.append(f"- 缺失数据：**{total-filled} 个**")
    L.append("")
    L.append("**缺失清单**：")
    for m, vendor, disp, *_ in MODELS:
        miss = [lbl for b, lbl, *_ in BENCHES if not cells.get((m, b))]
        if miss:
            L.append(f"- `{disp}` ({vendor})：{', '.join(miss)}")
    L.append("")
    L.append("**缺失原因**：`MiniMax-M2.5` 和 `GLM-5.1` 在最后 1-3 题被 OpenRouter 上游卡死（>10 分钟/题），为保证整体进度已强制终止。")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 6. 客观观察")
    L.append("")
    L.append("### 6.1 均分前 3 名与最后 3 名的差距")
    top3 = [avgs[m] for m, *_ in ranked[:3] if avgs.get(m) is not None]
    bot3 = [avgs[m] for m, *_ in ranked[-3:] if avgs.get(m) is not None]
    if top3 and bot3:
        L.append(f"- 前 3 均分平均：**{statistics.mean(top3)*100:.1f}**")
        L.append(f"- 后 3 均分平均：**{statistics.mean(bot3)*100:.1f}**")
        L.append(f"- 首尾差距：**{(statistics.mean(top3)-statistics.mean(bot3))*100:.1f} 个百分点**")
    L.append("")
    L.append("### 6.2 各 benchmark 区分度对比")
    L.append("")
    L.append("| Benchmark | 最高 | 最低 | 中位 | 分差（max-min）|")
    L.append("|-----------|------|------|------|---------------|")
    for b, label, *_ in BENCHES:
        rk = bench_top[b]
        if not rk: continue
        scores = [a*100 for _, a in rk]
        L.append(f"| {label} | {max(scores):.1f} | {min(scores):.1f} | {statistics.median(scores):.1f} | **{max(scores)-min(scores):.1f}** |")
    L.append("")
    L.append("### 6.3 Thinking 模式的影响")
    L.append("")
    instr_models = [m for m, v, d, p, t in MODELS if t == "Instruct"]
    think_models = [m for m, v, d, p, t in MODELS if t == "Thinking"]
    instr_avgs = [avgs[m]*100 for m in instr_models if avgs.get(m) is not None]
    think_avgs = [avgs[m]*100 for m in think_models if avgs.get(m) is not None]
    if instr_avgs and think_avgs:
        L.append(f"- Thinking 模式模型（{len(think_avgs)} 个）均分：**{statistics.mean(think_avgs):.1f}**")
        L.append(f"- Instruct 模式模型（{len(instr_avgs)} 个）均分：**{statistics.mean(instr_avgs):.1f}**")
        L.append(f"- 差距：**{statistics.mean(think_avgs) - statistics.mean(instr_avgs):.1f} 个百分点**（Thinking 领先）")
        L.append("  > 注：Instruct 样本只有 `Hunyuan-a13b` 1 个模型，结论只是提示非定论。")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 7. 评测范围与局限（必读）")
    L.append("")
    L.append("### 已覆盖")
    L.append("- 9 家国内主流厂商的代表模型")
    L.append("- 7 个维度：数学推理、数学知识、通识（限数学子集）、高阶知识、中文、指令遵循、代码")
    L.append("")
    L.append("### 未覆盖")
    L.append("- **长文本能力**（LongBench / RULER）：成本 10-50x，未跑")
    L.append("- **Agent 能力**（SWE-Bench / Tau-Bench）：需容器化环境，未跑")
    L.append("- **创意写作**：需主观判分，未跑")
    L.append("- **DeepSeek-R1-0528 / V3.2**、**Kimi-K2-Thinking**：OpenRouter 上只有第三方托管，账户 allowlist 未开通对应 provider")
    L.append("- **Doubao-Seed-2.0-Pro**：字节闭源商业模型，只在火山引擎，本次未接入")
    L.append("")
    L.append("### 数据解读须知")
    L.append("1. 所有分数来自**单次运行**，存在 ±3-5% 随机波动，不应作定性定论")
    L.append("2. `GSM8K / MMLU / HumanEval` 3 个 benchmark 头部模型均超 90%，**区分度低**")
    L.append("3. `MATH / MMLU-Pro` 分差最大，对模型真实能力差异**区分度最高**")
    L.append("4. 相同 model 在不同 provider 间的结果可能有差异（推理精度、speculative decoding 等因素）")
    L.append("")

    L.append("---")
    L.append("")
    L.append("## 8. 原始数据位置")
    L.append("")
    L.append(f"- 每题逐条输出：`{RAW.relative_to(ROOT)}/<bench>-<model-slug>.jsonl`")
    L.append(f"- 汇总 JSON：`{RAW.relative_to(ROOT)}/<bench>-<model-slug>.summary.json`")
    L.append(f"- Slug 规则：`/` → `__`（如 `xiaomi/mimo-v2.5-pro` → `xiaomi__mimo-v2.5-pro`）")
    L.append(f"- 评测代码：`runner.py` + `benches.py` + `orchestrator5.py`")
    L.append(f"- 本报告生成器：`compare.py`")
    L.append("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines)")
    print(f"\nTop 10 by avg:")
    for i, (m, vendor, disp, *_) in enumerate(ranked[:10], 1):
        a = avgs.get(m)
        if a: print(f"  {i:2d}. {disp:<22} ({vendor:<4}) {a*100:.1f}")


if __name__ == "__main__":
    main()
