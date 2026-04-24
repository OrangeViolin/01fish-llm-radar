# 01fish-llm-radar

> **Evaluate any OpenAI-compatible LLM across 7 benchmarks in 30 minutes.**
> 独立开发者的大模型选型雷达 — 基于北大 One-Eval 口径，覆盖 DeepSeek / Qwen / Kimi / GLM / MiMo / Hunyuan / Seed / MiniMax / Step 等主流模型。

[![One-Eval](https://img.shields.io/badge/based_on-OpenDCAI%2FOne--Eval-blue)](https://github.com/OpenDCAI/One-Eval)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 为什么做这个

2026 年的中文大模型已经多到「发布会眼花缭乱，但不知道谁真能打」。
每家 headline 都是「超 GPT-5、IMO 金牌、对标 Gemini 3 Pro」。

我写这个工具花了一晚上测完 **19 个国产旗舰模型 × 7 个 benchmark × 7833 道题**，把大家从发布会 PPT 里拉回数据本身。

实测结果示例（2026-04-25 跑）：
- **DeepSeek V4-Flash**（便宜的档）均分 **94.4**，反而是所有测过模型里第一
- **Kimi-K2.6** 每美元正确答案数只有 V4-Flash 的 1/49
- **GSM8K / HumanEval** 已经是"送分题"，60%+ 题目所有模型都做对，区分度接近 0
- **MMLU-Pro / MATH** 才是真有区分度的 benchmark（分差 36 分 / 21 分）

完整报告：[blog post](https://mp.weixin.qq.com/s/TODO) / [原始数据](./demo/report.md)

---

## 特性

- ✅ **7 个客观 benchmark**：GSM8K / MATH / MMLU / MMLU-Pro / C-Eval / IFEval / HumanEval（程序化打分，无 LLM-as-judge）
- ✅ **一键多模型横评**：一条命令跑 20+ 个模型并输出对比
- ✅ **多 provider 支持**：DeepSeek 官方 / OpenRouter / 硅基流动 / 火山引擎 / 自部署 vLLM
- ✅ **透明原始数据**：每道题的 prompt / 输出 / reasoning / token / 耗时都以 JSONL 保存
- ✅ **深度分析**：自动生成成本表、性价比排行、思考效率、响应速度、稳定性（P90/P99）
- ✅ **Thinking 模式原生支持**：自动解析 `reasoning_content` / `reasoning`（DeepSeek / OR 规范）

---

## Quick Start

### 1. 安装

```bash
git clone https://github.com/OrangeViolin/01fish-llm-radar.git
cd 01fish-llm-radar/scripts
python3 -m venv .venv && source .venv/bin/activate
pip install openai datasets python-dotenv tqdm
```

### 2. 配置 key

```bash
cp ../.env.example .env
# 编辑 .env 填入至少一个 provider 的 key
```

支持的 key：
- `DEEPSEEK_API_KEY`（DeepSeek 官方，仅 V4-Pro/Flash）
- `OPENROUTER_API_KEY`（推荐，覆盖 100+ 模型）
- `SILICONFLOW_API_KEY`（补充国内模型）
- `VOLCES_API_KEY`（字节 Doubao 官方）

### 3. 跑第一次评测

```bash
# 单模型 × 单 benchmark
python runner.py --model deepseek-v4-flash --bench gsm8k --n 50

# 产出：
# results/raw/gsm8k-deepseek-v4-flash.jsonl         # 每题详情
# results/raw/gsm8k-deepseek-v4-flash.summary.json  # 汇总
```

### 4. 多模型横评

编辑 `orchestrator.py` 的 `MODELS` 列表，然后：

```bash
python orchestrator.py
python compare.py    # 生成对比 markdown
python analyze.py    # 生成深度分析（成本/性价比/速度）
```

---

## 支持的 benchmark

| Benchmark | 样本 | 考核 | 数据源 |
|-----------|------|------|--------|
| GSM8K | 100 | 小学数学 | openai/gsm8k |
| MATH | 50 | 竞赛数学 | HuggingFaceH4/MATH-500 |
| MMLU-数学 | 100 | 大学数学 | cais/mmlu |
| MMLU-Pro | 50 | 高阶知识（10选1） | TIGER-Lab/MMLU-Pro |
| C-Eval | 50 | 中文 52 学科 | ceval/ceval-exam |
| IFEval | 50 | 指令遵循 | google/IFEval |
| HumanEval | 50 | 代码 pass@1 | openai_humaneval |

评测框架参照 [OpenDCAI/One-Eval](https://github.com/OpenDCAI/One-Eval) 的 `bench_gallery.json`。

---

## 支持的 provider

通过模型名前缀自动路由：

```python
resolve_provider("deepseek-v4-flash")     # → DeepSeek 官方 API
resolve_provider("xiaomi/mimo-v2.5-pro")  # → OpenRouter, provider=xiaomi
resolve_provider("qwen/qwen3.6-plus")     # → OpenRouter, provider=qwen
# ... 见 scripts/runner.py 的 resolve_provider()
```

**自部署模型**（vLLM / Ollama）：

```python
# 通过环境变量覆盖：
CUSTOM_BASE_URL=http://localhost:8000/v1
CUSTOM_API_KEY=dummy
python runner.py --model custom/my-model --bench gsm8k --n 50
```

---

## 产出示例

### report.md（compare.py 生成）
- 综合排行榜
- 七维完整矩阵
- 每个 benchmark 的单项 Top 5
- 区分度表（哪些 bench 还有意义）

### 深度分析（analyze.py 生成）
- 成本分析（按模型、按 bench）
- 性价比排行（每美元正确答案数）
- 思考效率（每 1K reasoning tokens 做对多少题）
- 响应速度（中位数 / P90 / P99）
- 稳定性（截断率 / API 失败率）
- 送分题比例（benchmark 失效信号）

完整示例：[demo/report.md](./demo/report.md)

---

## 诚实声明

**本工具定位为"独立开发者选型初筛"，不是严格学术 benchmark**：

- 单次运行，样本 50-100 题，±3-5% 抖动
- 只测 0-shot + Thinking 模式
- 未覆盖长文本 / Agent / 创意写作 / 多模态

真正选模型，以你自己业务场景里跑一批真实数据为准。本工具只帮你节省初筛那一步。

---

## 致谢

- 北大 [OpenDCAI/One-Eval](https://github.com/OpenDCAI/One-Eval)：评测框架的 bench 配置来源
- [DataFlow](https://github.com/OpenDCAI/DataFlow) 团队：张文涛教授组
- 各家开源模型厂商

---

## License

MIT

---

**作者**：01fish（鱼头头）
**Contact**：[公众号 @01fish](https://mp.weixin.qq.com/s/TODO) / GitHub Issues
