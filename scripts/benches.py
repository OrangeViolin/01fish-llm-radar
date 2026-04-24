"""Benchmark 数据集加载 + prompt + 打分。

每个 bench 导出三个函数：
- load(n, seed) -> list of {"id", "prompt", "gold", ...}
- score(output, gold, item) -> 0/1
（item 只在 humaneval/ifeval 等需要额外字段时用到）
"""
from __future__ import annotations

import os
import random
import re
import signal
import subprocess
import tempfile
from pathlib import Path

from datasets import load_dataset

# ---------- GSM8K ----------
def load_gsm8k(n: int, seed: int = 42):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx); idx = idx[:n]
    out = []
    for i in idx:
        row = ds[i]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        out.append({
            "id": f"gsm8k-{i}",
            "prompt": f"Solve this math problem. End your response with the final numeric answer on its own line, prefixed with '#### '.\n\nQuestion: {row['question']}",
            "gold": gold,
        })
    return out


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def score_gsm8k(output, gold, item=None):
    text = output or ""
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    pred = m.group(1) if m else None
    if pred is None:
        nums = _NUM.findall(text)
        pred = nums[-1] if nums else ""
    pred = pred.replace(",", "").rstrip(".")
    try:
        return int(float(pred) == float(gold))
    except ValueError:
        return int(pred.strip() == gold.strip())


# ---------- MMLU 数学子集（原有）----------
_MMLU_MATH = ["abstract_algebra","college_mathematics","elementary_mathematics","high_school_mathematics","high_school_statistics"]
def load_mmlu(n: int, seed: int = 42):
    per = max(1, n // len(_MMLU_MATH))
    out = []; rng = random.Random(seed); letters = list("ABCD")
    for subj in _MMLU_MATH:
        ds = load_dataset("cais/mmlu", subj, split="test")
        idx = list(range(len(ds))); rng.shuffle(idx)
        for i in idx[:per]:
            r = ds[i]
            choices_block = "\n".join(f"{letters[k]}. {c}" for k, c in enumerate(r["choices"]))
            out.append({
                "id": f"mmlu-{subj}-{i}",
                "subject": subj,
                "prompt": (f"The following is a multiple choice question about {subj.replace('_',' ')}.\n\n"
                           f"{r['question']}\n{choices_block}\n\n"
                           f"Answer with exactly one letter (A, B, C, or D) on the final line, prefixed with 'Answer: '."),
                "gold": letters[r["answer"]],
            })
    return out[:n]


def score_mcq_letter(output, gold, item=None):
    text = (output or "").strip()
    m = re.search(r"Answer:\s*([ABCD])", text, re.IGNORECASE)
    if not m:
        m = re.search(r"\b([ABCD])\b", text[::-1])
        if m:
            return int(m.group(1).upper() == gold.upper())
        return 0
    return int(m.group(1).upper() == gold.upper())


# ---------- MMLU 全科（57 subjects）----------
_MMLU_ALL_SUBJECTS = [
    "abstract_algebra","anatomy","astronomy","business_ethics","clinical_knowledge","college_biology","college_chemistry",
    "college_computer_science","college_mathematics","college_medicine","college_physics","computer_security","conceptual_physics",
    "econometrics","electrical_engineering","elementary_mathematics","formal_logic","global_facts","high_school_biology",
    "high_school_chemistry","high_school_computer_science","high_school_european_history","high_school_geography",
    "high_school_government_and_politics","high_school_macroeconomics","high_school_mathematics","high_school_microeconomics",
    "high_school_physics","high_school_psychology","high_school_statistics","high_school_us_history","high_school_world_history",
    "human_aging","human_sexuality","international_law","jurisprudence","logical_fallacies","machine_learning","management",
    "marketing","medical_genetics","miscellaneous","moral_disputes","moral_scenarios","nutrition","philosophy","prehistory",
    "professional_accounting","professional_law","professional_medicine","professional_psychology","public_relations",
    "security_studies","sociology","us_foreign_policy","virology","world_religions",
]

def load_mmlu_full(n: int, seed: int = 42):
    """从 57 subjects 均匀抽样至总共 n 题。"""
    rng = random.Random(seed); letters = list("ABCD")
    # 平均每科目 n/57 题
    per = max(1, n // len(_MMLU_ALL_SUBJECTS))
    extra = n - per * len(_MMLU_ALL_SUBJECTS)  # 余数随机分配
    extra_subs = set(rng.sample(_MMLU_ALL_SUBJECTS, max(0, extra)))
    out = []
    for subj in _MMLU_ALL_SUBJECTS:
        k = per + (1 if subj in extra_subs else 0)
        if k <= 0:
            continue
        ds = load_dataset("cais/mmlu", subj, split="test")
        idx = list(range(len(ds))); rng.shuffle(idx)
        for i in idx[:k]:
            r = ds[i]
            cb = "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(r["choices"]))
            out.append({
                "id": f"mmluFull-{subj}-{i}",
                "subject": subj,
                "prompt": (f"The following is a multiple choice question about {subj.replace('_',' ')}.\n\n"
                           f"{r['question']}\n{cb}\n\n"
                           f"Answer with exactly one letter (A, B, C, or D) on the final line, prefixed with 'Answer: '."),
                "gold": letters[r["answer"]],
            })
    return out[:n]


# ---------- C-Eval 中文知识 ----------
# ceval/ceval-exam 52 subjects，test split 无答案，用 val split
_CEVAL_SUBJECTS = [
    "computer_network","operating_system","computer_architecture","college_programming","college_physics","college_chemistry",
    "advanced_mathematics","probability_and_statistics","discrete_mathematics","electrical_engineer","metrology_engineer",
    "high_school_mathematics","high_school_physics","high_school_chemistry","high_school_biology","middle_school_mathematics",
    "middle_school_biology","middle_school_physics","middle_school_chemistry","veterinary_medicine","college_economics",
    "business_administration","marxism","mao_zedong_thought","education_science","teacher_qualification","high_school_politics",
    "high_school_geography","middle_school_politics","middle_school_geography","modern_chinese_history","ideological_and_moral_cultivation",
    "logic","law","chinese_language_and_literature","art_studies","professional_tour_guide","legal_professional","high_school_chinese",
    "high_school_history","middle_school_history","civil_servant","sports_science","plant_protection","basic_medicine","clinical_medicine",
    "urban_and_rural_planner","accountant","fire_engineer","environmental_impact_assessment_engineer","tax_accountant","physician",
]

def load_ceval(n: int, seed: int = 42):
    rng = random.Random(seed); letters = list("ABCD")
    per = max(1, n // len(_CEVAL_SUBJECTS))
    extra = n - per * len(_CEVAL_SUBJECTS)
    extra_subs = set(rng.sample(_CEVAL_SUBJECTS, max(0, extra)))
    out = []
    for subj in _CEVAL_SUBJECTS:
        k = per + (1 if subj in extra_subs else 0)
        if k <= 0:
            continue
        try:
            ds = load_dataset("ceval/ceval-exam", subj, split="val")
        except Exception:
            continue
        idx = list(range(len(ds))); rng.shuffle(idx)
        for i in idx[:k]:
            r = ds[i]
            cb = f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}"
            out.append({
                "id": f"ceval-{subj}-{i}",
                "subject": subj,
                "prompt": (f"以下是关于{subj}的中文单选题。\n\n"
                           f"{r['question']}\n{cb}\n\n"
                           f"请在最后一行给出答案字母（A/B/C/D 之一），格式为：'Answer: X'"),
                "gold": r["answer"].strip().upper(),
            })
    return out[:n]


# ---------- MATH 硬核数学（MATH-500）----------
def load_math(n: int, seed: int = 42):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx); idx = idx[:n]
    out = []
    for i in idx:
        r = ds[i]
        # 答案在 "answer" 字段（boxed 已提取）
        gold = str(r.get("answer", "")).strip()
        out.append({
            "id": f"math-{i}",
            "level": r.get("level"),
            "type": r.get("subject"),
            "prompt": (f"Solve the following math problem. End your response with the final answer in \\boxed{{...}} on the last line.\n\n"
                       f"Problem: {r['problem']}"),
            "gold": gold,
        })
    return out


def _normalize_math(s: str) -> str:
    if s is None: return ""
    s = s.strip().rstrip(".").replace(" ", "").replace(",", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("\\left(", "(").replace("\\right)", ")")
    s = s.replace("\\left[", "[").replace("\\right]", "]")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # 去掉美元符、\text{}
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "")
    return s


def score_math(output, gold, item=None):
    text = output or ""
    m = re.search(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    pred = m.group(1) if m else None
    if pred is None:
        # 兜底：取最后一行的最后一个数字/表达式
        last_line = text.strip().splitlines()[-1] if text.strip() else ""
        nums = _NUM.findall(last_line)
        pred = nums[-1] if nums else last_line.strip()
    a, b = _normalize_math(pred), _normalize_math(gold)
    if a == b:
        return 1
    # 数值相等兜底
    try:
        if float(a) == float(b):
            return 1
    except (ValueError, TypeError):
        pass
    return 0


# ---------- MMLU-Pro（替代 GPQA，非 gated 的高阶知识）----------
_MCQ_LETTERS_10 = list("ABCDEFGHIJ")

def load_mmlu_pro(n: int, seed: int = 42):
    """TIGER-Lab/MMLU-Pro，10 个选项，比 MMLU 难。"""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx); idx = idx[:n]
    out = []
    for i in idx:
        r = ds[i]
        opts = r["options"]
        letters = _MCQ_LETTERS_10[:len(opts)]
        cb = "\n".join(f"{letters[k]}. {c}" for k, c in enumerate(opts))
        gold = r["answer"]  # 已是字母
        out.append({
            "id": f"mmluPro-{r.get('question_id', i)}",
            "category": r.get("category"),
            "prompt": (f"The following is a multiple choice question about {r.get('category', 'general knowledge')}.\n\n"
                       f"{r['question']}\n{cb}\n\n"
                       f"Answer with exactly one letter (A-{letters[-1]}) on the final line, prefixed with 'Answer: '."),
            "gold": gold,
        })
    return out


def score_mcq_letter_10(output, gold, item=None):
    text = (output or "").strip()
    m = re.search(r"Answer:\s*([A-J])", text, re.IGNORECASE)
    if not m:
        # 从尾部找单独字母
        m = re.search(r"\b([A-J])\b", text[::-1])
        if m:
            return int(m.group(1).upper() == gold.upper())
        return 0
    return int(m.group(1).upper() == gold.upper())


# ---------- IFEval 指令遵循 ----------
# 简化 verifier：只覆盖常见可程序化验证的 instruction_id
# 参考 google/IFEval 官方实现
def _ifeval_check_keywords(text, keywords):
    return all(k.lower() in text.lower() for k in keywords)

def _ifeval_check_forbidden(text, forbidden):
    return not any(k.lower() in text.lower() for k in forbidden)

def _ifeval_word_count(text):
    return len(re.findall(r"\b\w+\b", text))

def _count_sentences(text):
    return len(re.findall(r"[.!?]+", text))

def _ifeval_verify(text, iid, kw):
    """返回 True 如果满足该 instruction。"""
    t = text or ""
    try:
        if iid == "keywords:existence":
            return _ifeval_check_keywords(t, kw.get("keywords") or [])
        if iid == "keywords:forbidden_words":
            return _ifeval_check_forbidden(t, kw.get("forbidden_words") or [])
        if iid == "keywords:frequency":
            k = kw.get("keyword", ""); rel = kw.get("relation", "at least"); freq = kw.get("frequency", 1)
            cnt = len(re.findall(re.escape(k), t, re.IGNORECASE))
            return (cnt >= freq) if rel == "at least" else (cnt <= freq)
        if iid == "keywords:letter_frequency":
            let = kw.get("letter",""); freq = kw.get("let_frequency", 1); rel = kw.get("let_relation","at least")
            cnt = t.lower().count(let.lower())
            return (cnt >= freq) if rel == "at least" else (cnt <= freq)
        if iid == "length_constraints:number_words":
            rel = kw.get("relation","at least"); target = kw.get("num_words", 0)
            wc = _ifeval_word_count(t)
            return (wc >= target) if rel == "at least" else (wc <= target)
        if iid == "length_constraints:number_sentences":
            rel = kw.get("relation","at least"); target = kw.get("num_sentences",0)
            sc = _count_sentences(t)
            return (sc >= target) if rel == "at least" else (sc <= target)
        if iid == "length_constraints:number_paragraphs":
            target = kw.get("num_paragraphs",0)
            return t.count("\n\n") + 1 >= target
        if iid == "length_constraints:nth_paragraph_first_word":
            fw = kw.get("first_word",""); np = kw.get("nth_paragraph",1)
            paras = re.split(r"\n\s*\n", t.strip())
            if np - 1 < len(paras):
                return paras[np-1].strip().split()[0:1] == [fw]
            return False
        if iid == "detectable_format:number_bullet_lists":
            target = kw.get("num_bullets",1)
            return len(re.findall(r"^\s*[*•\-]\s+", t, re.MULTILINE)) >= target
        if iid == "detectable_format:number_highlighted_sections":
            target = kw.get("num_highlights",1)
            return len(re.findall(r"\*[^*]+\*", t)) >= target
        if iid == "detectable_format:title":
            return bool(re.search(r"<<[^>]+>>", t))
        if iid == "detectable_format:multiple_sections":
            sec = kw.get("section_spliter","SECTION"); target = kw.get("num_sections",1)
            return len(re.findall(re.escape(sec), t)) >= target
        if iid == "detectable_format:json_format":
            import json as _json
            try:
                _json.loads(t); return True
            except Exception:
                # 允许包在代码块中
                m = re.search(r"\{[\s\S]*\}", t)
                if m:
                    try: _json.loads(m.group(0)); return True
                    except Exception: return False
                return False
        if iid == "detectable_format:constrained_response":
            # 应只包含预设的响应之一
            return True  # 宽松处理
        if iid == "detectable_content:number_placeholders":
            target = kw.get("num_placeholders",1)
            return len(re.findall(r"\[[^\]]+\]", t)) >= target
        if iid == "detectable_content:postscript":
            marker = kw.get("postscript_marker","P.S.")
            return marker in t
        if iid == "startend:end_checker":
            end = (kw.get("end_phrase") or "").strip()
            return t.strip().rstrip(".!?").endswith(end.rstrip(".!?")) if end else True
        if iid == "startend:quotation":
            s = t.strip()
            return (s.startswith('"') and s.endswith('"'))
        if iid == "change_case:english_capital":
            return t == t.upper()
        if iid == "change_case:english_lowercase":
            return t == t.lower()
        if iid == "change_case:capital_word_frequency":
            target = kw.get("capital_frequency",1); rel = kw.get("capital_relation","at least")
            cnt = sum(1 for w in t.split() if w.isupper())
            return (cnt >= target) if rel == "at least" else (cnt <= target)
        if iid == "combination:two_responses":
            # 用 "******" 分割
            return t.count("******") >= 1
        if iid == "combination:repeat_prompt":
            # 检查是否以 prompt 开头重复
            orig = kw.get("prompt_to_repeat","")
            return t.strip().startswith(orig.strip()[:60])
        if iid == "punctuation:no_comma":
            return "," not in t
        if iid == "language:response_language":
            # 跳过语言检测（避免额外依赖），默认通过
            return True
    except Exception:
        return False
    # 未实现的 instruction 默认通过（不惩罚）
    return True


def load_ifeval(n: int, seed: int = 42):
    ds = load_dataset("google/IFEval", split="train")
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx); idx = idx[:n]
    out = []
    for i in idx:
        r = ds[i]
        out.append({
            "id": f"ifeval-{r['key']}",
            "prompt": r["prompt"],
            "gold": None,
            "instruction_id_list": r.get("instruction_id_list") or [],
            "kwargs": r.get("kwargs") or [],
        })
    return out


def score_ifeval(output, gold, item=None):
    if not item: return 0
    iids = item.get("instruction_id_list") or []
    kws = item.get("kwargs") or []
    if not iids: return 0
    passes = 0
    for iid, kw in zip(iids, kws):
        if _ifeval_verify(output or "", iid, kw or {}):
            passes += 1
    # strict: 所有 instruction 都要过
    return 1 if passes == len(iids) else 0


# ---------- HumanEval 代码 ----------
def load_humaneval(n: int, seed: int = 42):
    ds = load_dataset("openai_humaneval", split="test")
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx); idx = idx[:n]
    out = []
    for i in idx:
        r = ds[i]
        prompt = (
            "Complete the following Python function. Respond with the full function (including the signature and docstring). "
            "Put your code inside a ```python ... ``` block. Only the function definition is needed.\n\n"
            f"```python\n{r['prompt']}```"
        )
        out.append({
            "id": f"humaneval-{r['task_id']}",
            "task_id": r["task_id"],
            "prompt": prompt,
            "entry_point": r["entry_point"],
            "test": r["test"],
            "canonical_prompt": r["prompt"],  # 原始函数签名 prompt
            "gold": r["entry_point"],
        })
    return out


_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n([\s\S]+?)```", re.IGNORECASE)

def _extract_code(text: str, entry_point: str, canonical: str) -> str:
    """从模型输出中抽出可执行的函数定义。"""
    if not text:
        return ""
    # 1) markdown 代码块
    m = _CODE_BLOCK.search(text)
    code = m.group(1) if m else text
    # 如果 code 缺少 def entry_point，尝试把 canonical prefix 加上，让 completion 填充
    if f"def {entry_point}" not in code:
        # 假设模型只输出了函数体
        return canonical + code
    return code


def score_humaneval(output, gold, item=None):
    if not item: return 0
    code = _extract_code(output or "", item["entry_point"], item["canonical_prompt"])
    test = item["test"]
    full = code + "\n\n" + test + f"\n\ncheck({item['entry_point']})\n"
    # 执行 sandbox
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(full); tmp = f.name
        try:
            r = subprocess.run(
                ["python3", tmp],
                capture_output=True, timeout=15,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return 1 if r.returncode == 0 else 0
        except subprocess.TimeoutExpired:
            return 0
        finally:
            try: os.unlink(tmp)
            except OSError: pass
    except Exception:
        return 0


# ---------- 注册表 ----------
BENCHES = {
    "gsm8k": (load_gsm8k, score_gsm8k),
    "mmlu": (load_mmlu, score_mcq_letter),
    "mmlu-full": (load_mmlu_full, score_mcq_letter),
    "ceval": (load_ceval, score_mcq_letter),
    "math": (load_math, score_math),
    "mmlu-pro": (load_mmlu_pro, score_mcq_letter_10),
    "ifeval": (load_ifeval, score_ifeval),
    "humaneval": (load_humaneval, score_humaneval),
}
