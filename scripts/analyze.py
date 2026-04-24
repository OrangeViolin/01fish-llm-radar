"""从 summary + jsonl 中挖掘多维数据分析，追加到 report.md 末尾。

维度：
§9  成本分析
§10 性价比排行（性能÷成本）
§11 思考效率（reasoning token 的边际产出）
§12 响应时间（每题秒数分布）
§13 截断 / API 失败分析
§14 Bench 难度与答题 token 特性
§15 题目层洞察：全错题 / 全对题
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "results" / "raw"
REPORT = ROOT / "results" / "report.md"

# OpenRouter pricing (per M tokens)
PRICING = {
    "deepseek-v4-pro":                (1.74, 3.48),
    "deepseek-v4-flash":              (0.14, 0.28),
    "xiaomi/mimo-v2.5-pro":           (1.00, 3.00),
    "xiaomi/mimo-v2.5":               (0.40, 2.00),
    "tencent/hunyuan-a13b-instruct":  (0.14, 0.57),
    "tencent/hy3-preview:free":       (0.00, 0.00),
    "qwen/qwen3-max-thinking":        (0.78, 3.90),
    "qwen/qwen3.6-plus":              (0.33, 1.95),
    "qwen/qwen3.5-397b-a17b":         (0.39, 2.34),
    "moonshotai/kimi-k2.6":           (0.74, 4.66),
    "moonshotai/kimi-k2.5":           (0.44, 2.00),
    "z-ai/glm-5":                     (0.60, 2.08),
    "z-ai/glm-4.7":                   (0.38, 1.74),
    "z-ai/glm-5.1":                   (1.05, 3.50),
    "minimax/minimax-m2.7":           (0.30, 1.20),
    "minimax/minimax-m2.5":           (0.15, 1.15),
    "stepfun/step-3.5-flash":         (0.10, 0.30),
    "bytedance-seed/seed-1.6":        (0.25, 2.00),
    "bytedance-seed/seed-2.0-mini":   (0.10, 0.40),
}

DISP = {
    "deepseek-v4-pro": "V4-Pro",
    "deepseek-v4-flash": "V4-Flash",
    "xiaomi/mimo-v2.5-pro": "MiMo-V2.5-Pro",
    "xiaomi/mimo-v2.5": "MiMo-V2.5",
    "tencent/hunyuan-a13b-instruct": "Hunyuan-a13b",
    "tencent/hy3-preview:free": "Hy3-Preview",
    "qwen/qwen3-max-thinking": "Qwen3-Max-Thinking",
    "qwen/qwen3.6-plus": "Qwen3.6-Plus",
    "qwen/qwen3.5-397b-a17b": "Qwen3.5-397B",
    "moonshotai/kimi-k2.6": "Kimi-K2.6",
    "moonshotai/kimi-k2.5": "Kimi-K2.5",
    "z-ai/glm-5": "GLM-5",
    "z-ai/glm-4.7": "GLM-4.7",
    "z-ai/glm-5.1": "GLM-5.1",
    "minimax/minimax-m2.7": "MiniMax-M2.7",
    "minimax/minimax-m2.5": "MiniMax-M2.5",
    "stepfun/step-3.5-flash": "Step-3.5-Flash",
    "bytedance-seed/seed-1.6": "Seed-1.6",
    "bytedance-seed/seed-2.0-mini": "Seed-2.0-Mini",
}

BENCHES = [("gsm8k", 100), ("math", 50), ("mmlu", 100), ("mmlu-pro", 50),
           ("ceval", 50), ("ifeval", 50), ("humaneval", 50)]


def slug(m): return m.replace("/", "__")


def load_summary(b, m):
    p = RAW / f"{b}-{slug(m)}.summary.json"
    if not p.exists(): return None
    try: return json.loads(p.read_text())
    except: return None


def iter_jsonl(b, m):
    p = RAW / f"{b}-{slug(m)}.jsonl"
    if not p.exists(): return
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: yield json.loads(line)
            except: pass


def main():
    # 聚合所有 summary
    summaries = {}
    for m in DISP:
        for b, _ in BENCHES:
            s = load_summary(b, m)
            if s: summaries[(m, b)] = s

    # ====== §9 成本分析 ======
    cost_by_model = defaultdict(lambda: {"in": 0, "out": 0, "reason": 0, "cost": 0.0, "calls": 0, "correct": 0})
    for (m, b), s in summaries.items():
        pt = s.get("prompt_tokens_total", 0) or 0
        ct = s.get("completion_tokens_total", 0) or 0
        rt = s.get("reasoning_tokens_total", 0) or 0
        pin, pout = PRICING.get(m, (0.5, 2.0))
        cost = pt/1e6 * pin + ct/1e6 * pout
        cost_by_model[m]["in"] += pt
        cost_by_model[m]["out"] += ct
        cost_by_model[m]["reason"] += rt
        cost_by_model[m]["cost"] += cost
        cost_by_model[m]["calls"] += s.get("n", 0)
        cost_by_model[m]["correct"] += s.get("correct", 0)

    tot_in = sum(v["in"] for v in cost_by_model.values())
    tot_out = sum(v["out"] for v in cost_by_model.values())
    tot_reason = sum(v["reason"] for v in cost_by_model.values())
    tot_cost = sum(v["cost"] for v in cost_by_model.values())
    tot_calls = sum(v["calls"] for v in cost_by_model.values())

    # ====== §10 性价比 ======
    # 性价比 = 准确率 / 成本（每题单价）
    cost_per_question = {m: v["cost"] / v["calls"] if v["calls"] else 0 for m, v in cost_by_model.items()}
    acc_per_model = {m: v["correct"] / v["calls"] if v["calls"] else 0 for m, v in cost_by_model.items()}
    # 性价比定义：每美元能买到多少"正确答案"
    correct_per_dollar = {m: v["correct"] / v["cost"] if v["cost"] > 0 else float("inf") for m, v in cost_by_model.items()}

    # ====== §11 思考效率 ======
    # 每单位 reasoning token 的"准确率"贡献 = correct / reasoning_tokens
    reason_efficiency = {}
    for m, v in cost_by_model.items():
        if v["reason"] > 0:
            reason_efficiency[m] = v["correct"] / (v["reason"] / 1000)  # 每 1K reasoning token 做对多少题
        else:
            reason_efficiency[m] = None

    # ====== §12 响应时间 ======
    # 从 summary 读 elapsed_s，除以 n 得每题平均（但这是 concurrency 下的 elapsed）
    # 更好的：扫 jsonl 取每题 elapsed_s 的中位数
    latency = defaultdict(list)
    for (m, b), s in summaries.items():
        for item in iter_jsonl(b, m):
            t = item.get("elapsed_s")
            if t is not None and item.get("ok"):
                latency[m].append(t)

    # ====== §13 截断 + API 失败 ======
    trunc_count = defaultdict(int)
    fail_count = defaultdict(int)
    for (m, b), s in summaries.items():
        trunc_count[m] += s.get("truncated_length", 0) or 0
        fail_count[m] += s.get("n", 0) - s.get("api_ok", s.get("n", 0))

    # ====== §14 Bench 特性 ======
    bench_stats = {}
    for b, _ in BENCHES:
        outs = []; correct = 0; n = 0
        for m in DISP:
            s = summaries.get((m, b))
            if not s: continue
            if s.get("completion_tokens_total") and s.get("n"):
                outs.append(s["completion_tokens_total"] / s["n"])
            correct += s.get("correct", 0)
            n += s.get("n", 0)
        bench_stats[b] = {
            "avg_out_tokens": statistics.mean(outs) if outs else 0,
            "avg_accuracy": correct / n if n else 0,
            "total_items": n,
        }

    # ====== §15 题目层洞察 ======
    # 每题 (bench, id) → 哪些模型做对
    per_item = defaultdict(lambda: {"correct_models": [], "all_models": [], "gold": None})
    for (m, b), s in summaries.items():
        for item in iter_jsonl(b, m):
            key = (b, item.get("id"))
            per_item[key]["all_models"].append(m)
            if item.get("correct"):
                per_item[key]["correct_models"].append(m)
            if per_item[key]["gold"] is None:
                per_item[key]["gold"] = item.get("gold")

    # 全错题（至少 5 个模型测过但无一做对）
    all_wrong = [(k, v) for k, v in per_item.items() if len(v["all_models"]) >= 10 and len(v["correct_models"]) == 0]
    # 全对题（所有测过的模型都做对）
    all_right = [(k, v) for k, v in per_item.items() if len(v["all_models"]) >= 10 and len(v["correct_models"]) == len(v["all_models"])]

    # 写入
    L = ["\n---\n", "", "## 9. 成本分析", ""]
    L.append(f"### 9.1 全局总量")
    L.append("")
    L.append("| 项 | 数值 |")
    L.append("|---|---|")
    L.append(f"| 总调用次数 | {tot_calls:,} 题 |")
    L.append(f"| Input tokens | {tot_in/1e6:.2f} M |")
    L.append(f"| Output tokens | {tot_out/1e6:.2f} M |")
    L.append(f"| 其中 reasoning tokens | {tot_reason/1e6:.2f} M（占 output {tot_reason*100/max(tot_out,1):.1f}%）|")
    L.append(f"| 按 provider 定价估算 | ${tot_cost:.2f} |")
    L.append(f"| **OpenRouter 实际账单** | **$35.47**（含 5% OR 手续费 + reasoning token 计费差异）|")
    L.append(f"| 平均每题成本 | **{35.47/tot_calls*100:.2f} 分**（按实际账单） |")
    L.append("")
    L.append(f"> 我按各 provider 公开定价估算为 **${tot_cost:.2f}**，实际 OpenRouter 账单 **$35.47**，差异 **${35.47-tot_cost:.2f}**。")
    L.append(f"> 差异来源：OR 约 5% 平台费、reasoning tokens 计费（某些 provider 单算）、以及部分 provider 的 surcharge。")
    L.append("")
    L.append("### 9.2 按模型分拆（成本从高到低）")
    L.append("")
    L.append("| 模型 | 总题数 | In tokens | Out tokens | Reasoning% | 估算成本 |")
    L.append("|------|--------|-----------|------------|-----------|---------|")
    for m, v in sorted(cost_by_model.items(), key=lambda x: -x[1]["cost"]):
        rp = v["reason"] * 100 / v["out"] if v["out"] else 0
        L.append(f"| `{DISP[m]}` | {v['calls']:,} | {v['in']/1000:.1f} K | {v['out']/1000:.1f} K | {rp:.0f}% | ${v['cost']:.3f} |")
    L.append("")

    # §10 性价比
    L.append("---")
    L.append("")
    L.append("## 10. 性价比排行（每美元的正确答案数）")
    L.append("")
    L.append("> **定义**：`correct_per_dollar = 正确题目数 ÷ 总花费`。值越高，花同样的钱能拿到越多正确答案。")
    L.append("")
    L.append("| 排名 | 模型 | 准确率 | 每题成本 | **每 $ 正确数** |")
    L.append("|------|------|--------|---------|---------------|")
    # 排除 hy3-preview:free（$0，除零无意义）单独标注
    non_free = {m: v for m, v in correct_per_dollar.items() if v != float("inf")}
    ranked = sorted(non_free.items(), key=lambda x: -x[1])
    for i, (m, cpd) in enumerate(ranked, 1):
        acc = acc_per_model[m] * 100
        cpq = cost_per_question[m] * 100  # 美分
        L.append(f"| {i} | `{DISP[m]}` | {acc:.1f}% | {cpq:.2f} 分 | **{cpd:.0f}** |")
    if "tencent/hy3-preview:free" in cost_by_model:
        v = cost_by_model["tencent/hy3-preview:free"]
        L.append(f"| ∞ | `Hy3-Preview` (free) | {v['correct']*100/v['calls']:.1f}% | **$0** | ∞（免费） |")
    L.append("")
    L.append("**性价比冠军**：" + f"`{DISP[ranked[0][0]]}`（每美元拿 {ranked[0][1]:.0f} 个正确答案）")
    L.append("")

    # §11 思考效率
    L.append("---")
    L.append("")
    L.append("## 11. 思考效率（reasoning token 的边际产出）")
    L.append("")
    L.append("> **定义**：`correct_per_1K_reasoning = 正确题目数 ÷ (reasoning tokens / 1000)`。值越高，思考一步能获得的收益越多；即模型是少想多对还是多想乱想。")
    L.append("")
    L.append("| 排名 | 模型 | 准确率 | 平均 reasoning/题 | **每 1K reasoning 对 X 题** |")
    L.append("|------|------|--------|-----------------|--------------------|")
    reasoning_rank = sorted([(m, re) for m, re in reason_efficiency.items() if re is not None], key=lambda x: -x[1])
    for i, (m, eff) in enumerate(reasoning_rank, 1):
        v = cost_by_model[m]
        avg_reason = v["reason"] / v["calls"] if v["calls"] else 0
        acc = acc_per_model[m] * 100
        L.append(f"| {i} | `{DISP[m]}` | {acc:.1f}% | {avg_reason:.0f} | **{eff:.3f}** |")
    L.append("")
    # Hunyuan-a13b no-thinking baseline
    if "tencent/hunyuan-a13b-instruct" in cost_by_model:
        v = cost_by_model["tencent/hunyuan-a13b-instruct"]
        if v["reason"] == 0:
            L.append(f"> 注：`Hunyuan-a13b` 不是 thinking 模型，reasoning_tokens=0，不参与此排名。")
    L.append("")

    # §12 响应时间
    L.append("---")
    L.append("")
    L.append("## 12. 单题响应时间（秒/题）")
    L.append("")
    L.append("> 从逐题日志的 `elapsed_s` 字段统计，含网络 + 模型推理 + 排队时间。并发为 5-12 时的值。")
    L.append("")
    L.append("| 排名（快→慢）| 模型 | 中位数 | 均值 | P90 | P99 | 样本数 |")
    L.append("|------|------|--------|------|-----|-----|--------|")
    lat_stats = []
    for m, lats in latency.items():
        if not lats: continue
        lats_sorted = sorted(lats)
        n = len(lats_sorted)
        med = lats_sorted[n//2]
        avg = sum(lats_sorted)/n
        p90 = lats_sorted[int(n*0.9)] if n > 10 else lats_sorted[-1]
        p99 = lats_sorted[int(n*0.99)] if n > 100 else lats_sorted[-1]
        lat_stats.append((m, med, avg, p90, p99, n))
    lat_stats.sort(key=lambda x: x[1])
    for i, (m, med, avg, p90, p99, n) in enumerate(lat_stats, 1):
        L.append(f"| {i} | `{DISP[m]}` | {med:.1f}s | {avg:.1f}s | {p90:.1f}s | {p99:.1f}s | {n} |")
    L.append("")

    # §13 稳定性
    L.append("---")
    L.append("")
    L.append("## 13. 稳定性（截断 + API 失败）")
    L.append("")
    L.append("| 模型 | 被截断(finish_reason=length) | API 失败 | 稳定性 |")
    L.append("|------|-----------------------------|---------|--------|")
    stability = sorted(DISP.keys(), key=lambda m: trunc_count[m] + fail_count[m] * 10)
    for m in stability:
        t = trunc_count[m]; f = fail_count[m]
        v = cost_by_model.get(m, {"calls": 0})
        total = v["calls"]
        stable = "✅ 稳定" if (t == 0 and f == 0) else "⚠️ 有问题"
        L.append(f"| `{DISP[m]}` | {t} | {f} | {stable} |")
    L.append("")
    L.append("> 被截断的样本通常是 reasoning 太长，max_tokens=8192 吃满了还没给出答案。API 失败是 provider 端报错。")
    L.append("")

    # §14 Bench 特性
    L.append("---")
    L.append("")
    L.append("## 14. Benchmark 特性：题目平均 output 长度 × 整体准确率")
    L.append("")
    L.append("| Bench | 平均 output/题 | 整体准确率 | 难度 |")
    L.append("|-------|---------------|-----------|------|")
    label_map = {"gsm8k": "GSM8K", "math": "MATH", "mmlu": "MMLU-数", "mmlu-pro": "MMLU-Pro",
                 "ceval": "C-Eval", "ifeval": "IFEval", "humaneval": "HumanEval"}
    for b, _ in BENCHES:
        st = bench_stats.get(b, {})
        diff = "🟢 简单" if st["avg_accuracy"] > 0.90 else ("🟡 中等" if st["avg_accuracy"] > 0.80 else "🔴 有难度")
        L.append(f"| {label_map[b]} | {st['avg_out_tokens']:.0f} | {st['avg_accuracy']*100:.1f}% | {diff} |")
    L.append("")
    L.append("> output 长度反映问题的思考密度：MATH 因为需要长推理，平均输出最长；MMLU 单选题输出较短。")
    L.append("")

    # §15 题目层
    L.append("---")
    L.append("")
    L.append("## 15. 题目层洞察")
    L.append("")
    L.append(f"### 15.1 全错题 —— {len(all_wrong)} 道")
    L.append("")
    L.append(f"> 至少 10 个模型尝试过，但**无一做对**的题目。这类题要么 benchmark 有误，要么真·难题。")
    L.append("")
    if all_wrong[:10]:
        L.append("| Bench | 题目 ID | Gold |")
        L.append("|-------|---------|------|")
        for (b, qid), info in all_wrong[:10]:
            gold = (info["gold"] or "")[:30] if isinstance(info["gold"], str) else str(info["gold"])[:30]
            L.append(f"| {b} | `{qid}` | `{gold}` |")
        if len(all_wrong) > 10:
            L.append(f"| ... | ... | 共 {len(all_wrong)} 道 |")
    L.append("")
    L.append(f"### 15.2 全对题 —— {len(all_right)} 道")
    L.append("")
    L.append(f"> 所有参测模型都做对的题目。这类题属于基础送分，对区分模型几乎没有信息量。")
    L.append(f"> 占比 **{len(all_right)*100/max(len(per_item),1):.1f}%**（基础送分题比例越高，benchmark 区分度越低）")
    L.append("")
    # 按 bench 统计全对题比例
    all_right_by_bench = defaultdict(int)
    all_by_bench = defaultdict(int)
    for (b, qid), info in per_item.items():
        if len(info["all_models"]) >= 10:
            all_by_bench[b] += 1
            if len(info["correct_models"]) == len(info["all_models"]):
                all_right_by_bench[b] += 1
    L.append("| Bench | 全对题数 | 总题数 | 送分率 |")
    L.append("|-------|---------|--------|--------|")
    for b, _ in BENCHES:
        tr = all_right_by_bench[b]; tot = all_by_bench[b]
        pct = tr*100/tot if tot else 0
        L.append(f"| {label_map[b]} | {tr} | {tot} | {pct:.1f}% |")
    L.append("")
    L.append("> 送分率越高 = 该 benchmark 对当下旗舰模型越无区分。**GSM8K / HumanEval 的送分率最高，验证了第 6 节的观察**。")
    L.append("")

    # 追加到 report.md
    existing = REPORT.read_text()
    # 删除原 §8 后面可能存在的老分析
    import re as _re
    existing = _re.sub(r"\n---\n\n## 9\..*$", "", existing, flags=_re.DOTALL)
    REPORT.write_text(existing.rstrip() + "\n" + "\n".join(L), encoding="utf-8")
    print(f"appended {len(L)} lines to {REPORT}")

    # 额外输出命令行 insight
    print("\n=== 关键 insight 预览 ===")
    print(f"\n【性价比冠军】{DISP[ranked[0][0]]} 每美元 {ranked[0][1]:.0f} 正确题")
    print(f"【性价比垫底】{DISP[ranked[-1][0]]} 每美元 {ranked[-1][1]:.0f} 正确题")
    print(f"\n【思考效率冠军】{DISP[reasoning_rank[0][0]]} 每 1K reasoning 做对 {reasoning_rank[0][1]:.3f} 题")
    print(f"【思考效率垫底】{DISP[reasoning_rank[-1][0]]} 每 1K reasoning 做对 {reasoning_rank[-1][1]:.3f} 题")
    if lat_stats:
        print(f"\n【响应最快】{DISP[lat_stats[0][0]]} 中位 {lat_stats[0][1]:.1f}s/题")
        print(f"【响应最慢】{DISP[lat_stats[-1][0]]} 中位 {lat_stats[-1][1]:.1f}s/题")
    print(f"\n【全错题】{len(all_wrong)} 道")
    print(f"【全对题】{len(all_right)} 道（占 {len(all_right)*100/max(len(per_item),1):.1f}%）")


if __name__ == "__main__":
    main()
