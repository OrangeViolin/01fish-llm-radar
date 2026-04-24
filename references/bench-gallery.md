# 7 个 benchmark 深度拆解

本 skill 选用的 7 个 benchmark 在配置、打分方式、局限性上的详细说明。

参照北大 One-Eval 的 [bench_gallery.json](https://github.com/OpenDCAI/One-Eval/blob/main/one_eval/utils/bench_table/bench_gallery.json) 和 [bench_config.json](https://github.com/OpenDCAI/One-Eval/blob/main/one_eval/utils/bench_table/bench_config.json)。

---

## 1. GSM8K

- **发布**：OpenAI 2021，全名 Grade School Math 8K
- **规模**：8.5K 道**人工编写**的小学水平数学应用题（非合成）
- **考察**：多步算术推理 + 自然语言到数学符号转换
- **数据源**：`openai/gsm8k` → `main/test` split（1,319 题）
- **打分**：正则匹配 `#### <数字>`，失败取输出末尾最后一个数字
- **本次抽样**：100 题（seed=42）
- **送分率**：76%（已经刷烂，2026 年不推荐用作 headline 指标）

## 2. MATH

- **发布**：Hendrycks et al. 2021
- **规模**：12.5K 道真实数学竞赛题（AMC / AIME / MATHCOUNTS）
- **考察**：多步数学推理 + LaTeX 符号操作
- **数据源**：`HuggingFaceH4/MATH-500` 精选子集（500 题）
- **打分**：正则 `\boxed{...}`，SymPy 风格归一化（去空格、统一 \frac/\dfrac、剥离 \text{}、美元符号）后字符串/数值比对
- **本次抽样**：50 题
- **区分度**：2026 年最有区分度的数学 bench 之一（分差 21 分）
- **局限**：SymPy 归一化不完美，部分格式差异会误判（V4-Flash 的 66.7% 可能被低估）

## 3. MMLU-数学子集

- **发布**：Hendrycks 2020，全名 Massive Multitask Language Understanding
- **规模**：57 学科共 15K 四选一选择题
- **本次只取**：5 个数学子集（abstract_algebra / college_mathematics / elementary_mathematics / high_school_mathematics / high_school_statistics）
- **考察**：数学知识记忆 + 理解应用
- **数据源**：`cais/mmlu`，每个子集 `test` split
- **打分**：正则 `Answer: [ABCD]`，兜底从尾部找字母
- **本次抽样**：每子集 20 题 × 5 = 100
- **送分率**：65%（数学部分的 MMLU 已被高度优化，区分度下降）

## 4. MMLU-Pro

- **发布**：TIGER-Lab 2024
- **规模**：12K 道「下一代 MMLU」
- **改进**：10 选项（原 4）、过滤送分题、补充 14 专业领域
- **考察**：真实高阶知识（物理 / 化学 / 商业 / 法律 / 心理 / 工程等）
- **数据源**：`TIGER-Lab/MMLU-Pro`
- **打分**：正则 `Answer: [A-J]`
- **本次抽样**：50 题
- **区分度**：**本评测最高（分差 36 分）** → 强烈推荐作为主测 bench

## 5. C-Eval

- **发布**：上海交通大学 2023
- **规模**：52 学科共 13K 中文多选题
- **覆盖**：理工科 / 人文社科 / 中国特色（马克思主义 / 毛泽东思想 / 中国特色法律等）
- **考察**：中文理解能力 + 中国教育体系下的知识
- **数据源**：`ceval/ceval-exam`（52 个 subject，每个 `val` split 有答案，`test` 不公开）
- **打分**：正则 `Answer: [ABCD]`
- **本次抽样**：52 学科均匀抽样 50 题
- **送分率**：62%（偏高中水平，区分度中等）

## 6. IFEval

- **发布**：Google 2023
- **规模**：541 个任务，每个带 1-多个"可程序化验证"的 instruction
- **核心设计**：**只选那些能用代码验证的指令**（长度、格式、关键词、引用、语言等 ~25 条 instruction_id）
- **考察**：Agentic 场景的底层能力（让它做 X 它能不能做）
- **数据源**：`google/IFEval`
- **打分**：覆盖 ~20+ 条 instruction_id 的 strict 模式（所有 instruction 都要满足）
- **本次抽样**：50 题
- **示例 instruction**：
  - `keywords:existence`：`keywords` 必须在输出中出现
  - `length_constraints:number_words`：字数 >= 300
  - `detectable_format:json_format`：输出必须是合法 JSON
  - `startend:end_checker`：必须以指定短语结尾
  - 等...

## 7. HumanEval

- **发布**：OpenAI 2021
- **规模**：164 个 Python 函数生成任务
- **每题包含**：函数签名 + docstring + 官方单元测试（几个 assert）
- **考察**：函数级代码生成 + 基础 Python / 算法 / 边界条件
- **数据源**：`openai_humaneval`
- **打分**：`pass@1` —— 沙箱执行模型生成的代码 + 官方 test，通过所有 assert 算对
- **本次抽样**：50 题
- **沙箱实现**：
  1. 抽取 ```python 代码块（兜底：全部当代码）
  2. 拼接官方 test + `check(<entry_point>)`
  3. subprocess 执行 Python，15s timeout
  4. `returncode == 0` → 1 分
- **送分率**：80%（**2026 年已基本失效**，该换 SWE-Bench Pro）

---

## 如果你想扩展新 bench

1. 在 `scripts/benches.py` 加一个 loader 函数：

```python
def load_my_bench(n: int, seed: int = 42) -> list[dict]:
    ds = load_dataset("my/dataset", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[:n]:
        r = ds[i]
        out.append({
            "id": f"mybench-{i}",
            "prompt": r["question"],
            "gold": r["answer"],
        })
    return out
```

2. 加打分函数：

```python
def score_my_bench(output, gold, item=None):
    # 返回 0 或 1
    return int(output.strip() == gold.strip())
```

3. 注册到 `BENCHES` 字典：

```python
BENCHES = {
    ...,
    "mybench": (load_my_bench, score_my_bench),
}
```

4. 跑它：

```bash
python runner.py --model xxx --bench mybench --n 50
```
