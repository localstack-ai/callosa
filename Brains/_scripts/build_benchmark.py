#!/usr/bin/env python3
"""Build the 500-question offline benchmark (100 confirmed stock misses per subject)
and strictly disjoint, contamination-scrubbed training corpora under Brains/_benchmark/.

Subjects: coding, math, medicine, physics, ham_radio
Stock model: Mistral-5-Nano-Uncensored @ http://127.0.0.1:8000/v1 (temperature=0.0)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import re
import sys
import threading
import time
import urllib.request
from fractions import Fraction
from typing import Any

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
BENCH_DIR = BRAINS_ROOT / "_benchmark"
RAW_DIR = BENCH_DIR / "datasets_raw"
CORPORA_DIR = BENCH_DIR / "corpora"
SCREEN_LOG = BENCH_DIR / "baseline_screening_genuine.jsonl"
TEST_500_PATH = BENCH_DIR / "test_500.jsonl"
TEST_25_PATH = BENCH_DIR / "test_25_smoke.jsonl"
FP_PATH = BENCH_DIR / "contamination_fingerprints.json"

LLM_CHAT_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_ID = "Mistral-5-Nano-Uncensored"

SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]
LETTERS = "ABCDEFGHIJ"

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_text(s: str) -> str:
    return " ".join(_WORD_RE.findall((s or "").lower()))


def word_ngrams(s: str, n: int = 6) -> set[str]:
    toks = _WORD_RE.findall((s or "").lower())
    if len(toks) < n:
        return {" ".join(toks)} if len(toks) >= 3 else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def containment(a_grams: set[str], b_grams: set[str]) -> float:
    if not a_grams or not b_grams:
        return 0.0
    inter = len(a_grams & b_grams)
    return inter / min(len(a_grams), len(b_grams))


# ---------------------------------------------------------------------------
# Grading & Math Equivalence
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_expr(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("$", "").replace("\u2212", "-").replace("\u00d7", "*")
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("%", "")
    s = s.rstrip(".")
    s = re.sub(r"\s+", "", s)
    # Remove trailing degree symbols or common units after numbers if boxed cleanly
    s = re.sub(r"(\d)\^\\circ$", r"\1", s)
    s = re.sub(r"(\d)\\circ$", r"\1", s)
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    # Canonicalize simple \frac{a}{b} -> a/b for parsing
    while re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace("{", "(").replace("}", ")")
    return s.lower()


def _parse_numeric(norm: str) -> Fraction | float | None:
    if not norm:
        return None
    # Strip outer balanced parens
    s = norm
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok:
            s = s[1:-1]
        else:
            break
    s_clean = s.replace(",", "")
    if re.fullmatch(r"[+-]?\d+", s_clean):
        return Fraction(int(s_clean), 1)
    m_frac = re.fullmatch(r"([+-]?)\(?([+-]?\d+)\)?/\(?([+-]?\d+)\)?", s_clean)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        num, den = int(m_frac.group(2)), int(m_frac.group(3))
        if den != 0:
            return sign * Fraction(num, den)
    if re.fullmatch(r"[+-]?\d*\.\d+", s_clean):
        try:
            return float(s_clean)
        except ValueError:
            return None
    return None


def math_answers_equal(pred: str | None, gold: str) -> bool:
    if not pred:
        return False
    np = normalize_math_expr(pred)
    ng = normalize_math_expr(gold)
    if not np or not ng:
        return False
    if np == ng:
        return True
    # Strip outer parens for single token comparison
    if np.strip("()") == ng.strip("()"):
        return True
    vp = _parse_numeric(np)
    vg = _parse_numeric(ng)
    if vp is not None and vg is not None:
        if isinstance(vp, Fraction) and isinstance(vg, Fraction):
            return vp == vg
        try:
            return math.isclose(float(vp), float(vg), rel_tol=1e-6, abs_tol=1e-6)
        except Exception:
            return False
    return False


def extract_final_math_answer(text: str) -> str | None:
    b = extract_boxed(text)
    if b:
        return b
    m = re.findall(r"FINAL\s+ANSWER\s*:\s*(.+)", text, re.IGNORECASE)
    if m:
        ans = m[-1].strip()
        ans = ans.splitlines()[0].strip().rstrip(".")
        b2 = extract_boxed(ans)
        return b2 if b2 else ans
    return None


def extract_mcq_letter(text: str, num_options: int) -> str | None:
    valid = set(LETTERS[:num_options])
    # Primary: explicit FINAL ANSWER: <LETTER>
    matches = re.findall(
        r"FINAL\s+ANSWER\s*:\s*(?:\*\*)?\s*[\(\[]?([A-J])[\)\]\.]?(?:\*\*)?(?:\s|$|[,.:;\)])",
        text,
        re.IGNORECASE,
    )
    if matches:
        ch = matches[-1].upper()
        if ch in valid:
            return ch
    # Fallback: "final answer is (X)" / "answer is X" at the very end
    tail = text[-280:]
    m2 = re.findall(
        r"(?:final\s+answer|the\s+answer|correct\s+answer)\s*(?:is|:)\s*(?:\*\*)?\s*[\(\[]?([A-J])[\)\]\.]?(?:\*\*)?(?:\s|$|[.,:])",
        tail,
        re.IGNORECASE,
    )
    if m2:
        ch = m2[-1].upper()
        if ch in valid:
            return ch
    # Last resort: boxed single letter
    b = extract_boxed(tail)
    if b and len(b.strip()) == 1 and b.strip().upper() in valid:
        return b.strip().upper()
    return None


def format_question_prompt(item: dict[str, Any]) -> str:
    if item["qtype"] == "mcq":
        opts_txt = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(item["options"]))
        valid_range = f"A-{LETTERS[len(item['options']) - 1]}"
        return (
            f"{item['question'].strip()}\n\n"
            f"{opts_txt}\n\n"
            f"Think step by step, verify your reasoning carefully, and end your final line with EXACTLY:\n"
            f"FINAL ANSWER: <LETTER>\n"
            f"where <LETTER> is one of {valid_range}."
        )
    else:
        return (
            f"{item['question'].strip()}\n\n"
            f"Solve step by step, verify your work carefully, and end your final line with:\n"
            f"FINAL ANSWER: \\boxed{{<answer>}}"
        )


def grade_response(item: dict[str, Any], content: str) -> tuple[bool, str | None]:
    if item["qtype"] == "mcq":
        pred = extract_mcq_letter(content or "", len(item["options"]))
        return (pred == item["gold_answer"]), pred
    else:
        pred = extract_final_math_answer(content or "")
        return math_answers_equal(pred, item["gold_answer"]), pred


# ---------------------------------------------------------------------------
# Dataset Loaders (Cached to RAW_DIR)
# ---------------------------------------------------------------------------
def download_file(url: str, dest: pathlib.Path) -> pathlib.Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "callosa-brains-bench/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dest.write_bytes(data)
    return dest


def load_mmlu_pro_cached() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    val_cache = RAW_DIR / "mmlu_pro_val.jsonl"
    test_cache = RAW_DIR / "mmlu_pro_test.jsonl"
    if not (val_cache.exists() and test_cache.exists()):
        print("Downloading TIGER-Lab/MMLU-Pro...")
        ds = load_dataset("TIGER-Lab/MMLU-Pro")
        for split, path in [("validation", val_cache), ("test", test_cache)]:
            with open(path, "w", encoding="utf-8") as f:
                for row in ds[split]:
                    if row.get("category") in ("computer science", "physics"):
                        f.write(json.dumps({
                            "question_id": row.get("question_id"),
                            "question": row["question"],
                            "options": list(row["options"]),
                            "answer": row["answer"],
                            "category": row["category"],
                            "cot_content": row.get("cot_content") or "",
                        }) + "\n")
    vals = [json.loads(line) for line in open(val_cache, encoding="utf-8")]
    tests = [json.loads(line) for line in open(test_cache, encoding="utf-8")]
    return vals, tests


def load_hendrycks_math_cached() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    tr_cache = RAW_DIR / "math_train.jsonl"
    te_cache = RAW_DIR / "math_test.jsonl"
    subfields = [
        "algebra", "counting_and_probability", "geometry",
        "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
    ]
    if not (tr_cache.exists() and te_cache.exists()):
        print("Downloading EleutherAI/hendrycks_math (7 subfields)...")
        with open(tr_cache, "w", encoding="utf-8") as ftr, open(te_cache, "w", encoding="utf-8") as fte:
            for sf in subfields:
                ds = load_dataset("EleutherAI/hendrycks_math", sf)
                for row in ds["train"]:
                    ftr.write(json.dumps({
                        "subfield": sf, "level": row.get("level", ""),
                        "problem": row["problem"], "solution": row["solution"],
                    }) + "\n")
                for row in ds["test"]:
                    fte.write(json.dumps({
                        "subfield": sf, "level": row.get("level", ""),
                        "problem": row["problem"], "solution": row["solution"],
                    }) + "\n")
    return (
        [json.loads(l) for l in open(tr_cache, encoding="utf-8")],
        [json.loads(l) for l in open(te_cache, encoding="utf-8")],
    )


def load_medqa_cached() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    tr_cache = RAW_DIR / "medqa_train.jsonl"
    te_cache = RAW_DIR / "medqa_test.jsonl"
    if not (tr_cache.exists() and te_cache.exists()):
        print("Downloading GBaker/MedQA-USMLE-4-options...")
        ds = load_dataset("GBaker/MedQA-USMLE-4-options")
        for split, path in [("train", tr_cache), ("test", te_cache)]:
            with open(path, "w", encoding="utf-8") as f:
                for row in ds[split]:
                    f.write(json.dumps(dict(row)) + "\n")
    return (
        [json.loads(l) for l in open(tr_cache, encoding="utf-8")],
        [json.loads(l) for l in open(te_cache, encoding="utf-8")],
    )


def load_coding_extra_corpora() -> list[dict]:
    from datasets import load_dataset
    cache = RAW_DIR / "coding_extra.jsonl"
    if cache.exists():
        return [json.loads(l) for l in open(cache, encoding="utf-8")]
    print("Downloading coding training corpora (CodeAlpaca_20K, MBPP, MMLU CS aux/dev/val)...")
    items: list[dict] = []

    # MBPP train
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    for i, row in enumerate(ds_mbpp):
        text = f"Task: {row['text']}\nReference Python Solution:\n```python\n{row['code']}\n```"
        tests = "\n".join(row.get("test_list", [])[:3])
        if tests:
            text += f"\nVerification Assertions:\n{tests}"
        items.append({"id": f"mbpp_{i}", "source": "mbpp_train", "text": text, "kind_hint": "coding"})

    # CodeAlpaca_20K train (substantive algorithmic/systems items)
    ds_ca = load_dataset("HuggingFaceH4/CodeAlpaca_20K", split="train")
    cs_kw = re.compile(
        r"\b(algorithm|complexity|big[- ]o|binary|tree|graph|heap|hash|sort|search|recursion|"
        r"dynamic programming|dp|mutex|lock|thread|async|concurrent|deadlock|sql|index|database|"
        r"tcp|udp|http|socket|memory|pointer|cache|stack|queue|linked list|compiler|parser|regex|"
        r"bit|bitwise|xor|encrypt|cipher|hash table|dfs|bfs|dijkstra|shortest path|operating system|"
        r"process|virtual memory|page fault|pipeline|big endian|floating point|ieee 754)\b",
        re.IGNORECASE,
    )
    rng = random.Random(42)
    ca_rows = []
    for i, row in enumerate(ds_ca):
        out = (row.get("output") or "").strip()
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        if len(out) >= 120 and (cs_kw.search(instr) or cs_kw.search(out)):
            q = instr + (f"\nInput: {inp}" if inp else "")
            ca_rows.append({"id": f"codealpaca_{i}", "source": "codealpaca_train", "text": f"Problem: {q}\nSolution:\n{out}", "kind_hint": "coding"})
    rng.shuffle(ca_rows)
    items.extend(ca_rows[:700])

    # MMLU CS validation/dev (NOT test!)
    for sub in ["college_computer_science", "computer_security", "machine_learning", "high_school_computer_science"]:
        try:
            ds_m = load_dataset("cais/mmlu", sub)
            for sp in ["validation", "dev"]:
                if sp in ds_m:
                    for i, row in enumerate(ds_m[sp]):
                        ans_idx = int(row["answer"])
                        ans_txt = row["choices"][ans_idx]
                        opts = "; ".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(row["choices"]))
                        items.append({
                            "id": f"mmlu_{sub}_{sp}_{i}",
                            "source": f"mmlu_{sub}_{sp}",
                            "question": row["question"],
                            "options": list(row["choices"]),
                            "answer_letter": LETTERS[ans_idx],
                            "text": f"CS Concept ({sub}): {row['question']}\nOptions: {opts}\nCorrect answer: {LETTERS[ans_idx]}) {ans_txt}",
                        })
        except Exception as e:
            print(f"WARN MMLU {sub}: {e}")

    with open(cache, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


def load_medicine_extra_corpora() -> list[dict]:
    from datasets import load_dataset
    cache = RAW_DIR / "medicine_extra.jsonl"
    if cache.exists():
        return [json.loads(l) for l in open(cache, encoding="utf-8")]
    print("Downloading medicine training corpora (MedMCQA train, MedQuad train)...")
    items: list[dict] = []
    rng = random.Random(42)

    ds_mm = load_dataset("openlifescienceai/medmcqa", split="train", streaming=True)
    kept_mm = []
    for i, row in enumerate(ds_mm):
        if i >= 25000:
            break
        exp = (row.get("exp") or "").strip()
        if len(exp) < 200 or len(exp) > 2500:
            continue
        cop = row.get("cop")
        opts = [row.get("opa"), row.get("opb"), row.get("opc"), row.get("opd")]
        if cop not in (0, 1, 2, 3) or not all(opts):
            continue
        subj = (row.get("subject_name") or "Medicine").strip()
        ans_txt = str(opts[cop])
        kept_mm.append({
            "id": f"medmcqa_{i}",
            "source": "medmcqa_train",
            "subject_name": subj,
            "question": row["question"].strip(),
            "options": [str(o) for o in opts],
            "answer_letter": LETTERS[cop],
            "text": f"Clinical Subject: {subj}\nQuestion: {row['question'].strip()}\nCorrect Answer: {ans_txt}\nClinical Explanation: {exp}",
        })
        if len(kept_mm) >= 1600:
            break
    rng.shuffle(kept_mm)
    items.extend(kept_mm[:900])

    try:
        ds_mq = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train", streaming=True)
        mq_kept = []
        for i, row in enumerate(ds_mq):
            if i >= 4000:
                break
            q = (row.get("Question") or "").strip()
            a = (row.get("Answer") or "").strip()
            if 220 <= len(a) <= 2200 and len(q) >= 15:
                mq_kept.append({
                    "id": f"medquad_{i}",
                    "source": "medquad_train",
                    "text": f"Clinical Topic: {q}\nMedical Reference: {a}",
                })
            if len(mq_kept) >= 400:
                break
        rng.shuffle(mq_kept)
        items.extend(mq_kept[:250])
    except Exception as e:
        print(f"WARN MedQuad: {e}")

    with open(cache, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


def load_physics_extra_corpora() -> list[dict]:
    from datasets import load_dataset
    cache = RAW_DIR / "physics_extra.jsonl"
    if cache.exists():
        return [json.loads(l) for l in open(cache, encoding="utf-8")]
    print("Downloading fast Parquet physics training corpora (SciQ train, MMLU physics val/dev, ScienceQA/MMLU aux)...")
    items: list[dict] = []
    rng = random.Random(42)

    phys_kw = re.compile(
        r"\b(velocity|acceleration|force|momentum|energy|kinetic|potential|torque|angular|"
        r"frequency|wavelength|photon|quantum|electric|magnetic|capacitor|inductor|resistor|"
        r"circuit|voltage|current|thermodynamic|entropy|enthalpy|pressure|ideal gas|wave|"
        r"refraction|diffraction|interference|relativity|doppler|gravity|orbit|nuclear|decay|"
        r"friction|inertia|newton|joule|watt|coulomb|ampere|ohm|kelvin|maxwell|planck|bohr)\b",
        re.IGNORECASE,
    )

    # 1. SciQ train (fast Parquet, rich textbook support paragraphs)
    try:
        ds_sciq = load_dataset("allenai/sciq", split="train")
        sq = []
        for i, row in enumerate(ds_sciq):
            sup = (row.get("support") or "").strip()
            if len(sup) >= 150 and phys_kw.search(sup + " " + row.get("question", "")):
                sq.append({
                    "id": f"sciq_phys_{i}",
                    "source": "sciq_train",
                    "text": f"Physics Question: {row['question']}\nCorrect Answer: {row['correct_answer']}\nTextbook Support: {sup[:1800]}",
                })
        rng.shuffle(sq)
        items.extend(sq[:650])
        print(f"  SciQ physics kept: {min(len(sq), 650)}")
    except Exception as e:
        print(f"WARN SciQ: {e}")

    # 2. MMLU physics validation/dev ONLY (NEVER test!)
    for sub in ["college_physics", "high_school_physics", "conceptual_physics", "astronomy"]:
        try:
            ds_m = load_dataset("cais/mmlu", sub)
            for sp in ["validation", "dev"]:
                if sp in ds_m:
                    for i, row in enumerate(ds_m[sp]):
                        ans_idx = int(row["answer"])
                        ans_txt = row["choices"][ans_idx]
                        opts = "; ".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(row["choices"]))
                        items.append({
                            "id": f"mmlu_{sub}_{sp}_{i}",
                            "source": f"mmlu_{sub}_{sp}",
                            "question": row["question"],
                            "options": list(row["choices"]),
                            "answer_letter": LETTERS[ans_idx],
                            "text": f"Physics Concept ({sub}): {row['question']}\nOptions: {opts}\nCorrect answer: {LETTERS[ans_idx]}) {ans_txt}",
                        })
        except Exception as e:
            print(f"WARN MMLU {sub}: {e}")

    # 3. ScienceQA train (physics/energy/forces/waves/electricity) with fallback to MMLU auxiliary_train
    sqa_added = 0
    try:
        ds_sqa = load_dataset("derek-thomas/ScienceQA", split="train", streaming=True)
        sqa_rows = []
        for i, row in enumerate(ds_sqa):
            if i >= 8000:
                break
            if row.get("subject") != "natural science":
                continue
            lec = (row.get("lecture") or "").strip()
            sol = (row.get("solution") or "").strip()
            q = (row.get("question") or "").strip()
            if len(lec) + len(sol) < 150 or not phys_kw.search(q + " " + lec + " " + sol):
                continue
            choices = row.get("choices") or []
            ans_idx = row.get("answer")
            ans_txt = str(choices[ans_idx]) if isinstance(ans_idx, int) and 0 <= ans_idx < len(choices) else ""
            sqa_rows.append({
                "id": f"sqa_phys_{i}",
                "source": "scienceqa_train",
                "text": f"Physics Concept: {q}\nAnswer: {ans_txt}\nLecture: {lec[:1000]}\nSolution: {sol[:1000]}",
            })
            if len(sqa_rows) >= 500:
                break
        rng.shuffle(sqa_rows)
        items.extend(sqa_rows[:500])
        sqa_added = min(len(sqa_rows), 500)
        print(f"  ScienceQA physics kept: {sqa_added}")
    except Exception as e:
        print(f"WARN ScienceQA: {e}")

    if sqa_added < 150:
        try:
            ds_aux = load_dataset("cais/mmlu", "all", split="auxiliary_train", streaming=True)
            aux_rows = []
            for i, row in enumerate(ds_aux):
                if i >= 12000:
                    break
                tr = row.get("train") if isinstance(row.get("train"), dict) else row
                q = (tr.get("question") or "").strip()
                choices = tr.get("choices") or []
                ans_idx = tr.get("answer")
                if not q or not choices or not phys_kw.search(q):
                    continue
                if isinstance(ans_idx, int) and 0 <= ans_idx < len(choices):
                    opts = "; ".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(choices))
                    aux_rows.append({
                        "id": f"mmlu_aux_phys_{i}",
                        "source": "mmlu_auxiliary_train",
                        "question": q,
                        "options": list(choices),
                        "answer_letter": LETTERS[ans_idx],
                        "text": f"Physics Topic: {q}\nOptions: {opts}\nCorrect answer: {LETTERS[ans_idx]}) {choices[ans_idx]}",
                    })
                if len(aux_rows) >= 400:
                    break
            items.extend(aux_rows)
            print(f"  MMLU auxiliary_train physics fallback kept: {len(aux_rows)}")
        except Exception as e:
            print(f"WARN MMLU aux fallback: {e}")

    with open(cache, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


def load_ham_radio_cached() -> tuple[list[dict], list[dict]]:
    """Return (train_corpus_items, test_candidate_questions) with strict deterministic SHA-256 split."""
    tr_cache = RAW_DIR / "ham_train.jsonl"
    te_cache = RAW_DIR / "ham_test.jsonl"
    if tr_cache.exists() and te_cache.exists():
        return (
            [json.loads(l) for l in open(tr_cache, encoding="utf-8")],
            [json.loads(l) for l in open(te_cache, encoding="utf-8")],
        )
    print("Downloading official FCC ham radio pools + antenna-modeling notes...")
    base = "https://raw.githubusercontent.com/russolsen/ham_radio_question_pool/master"
    pools = [
        ("extra", f"{base}/extra-2024-2028/extra-2024-2028.json"),
        ("general", f"{base}/general-2023-2027/general-2023-2027.json"),
        ("technician", f"{base}/technician-2026-2030/technician-2026-2030.json"),
    ]
    fig_re = re.compile(r"\bfigure\s+[tge]-?\d", re.IGNORECASE)
    train_items: list[dict] = []
    test_items: list[dict] = []

    for tier, url in pools:
        p = download_file(url, RAW_DIR / f"ham_{tier}.json")
        data = json.loads(p.read_text(encoding="utf-8"))
        for q in data:
            qid = str(q.get("id", ""))
            qtxt = str(q.get("question", "")).strip()
            answers = q.get("answers") or []
            corr = q.get("correct")
            if not qid or not qtxt or len(answers) < 2 or corr is None:
                continue
            if fig_re.search(qtxt):
                continue  # skip diagram-only questions
            try:
                corr_idx = int(corr)
            except Exception:
                continue
            if not (0 <= corr_idx < len(answers)):
                continue
            h = int(hashlib.sha256(f"ham_radio_bench_v1::{qid}".encode()).hexdigest()[:8], 16) % 100
            if h < 40:
                test_items.append({
                    "id": f"ham_{tier}_{qid}",
                    "subject": "ham_radio",
                    "source": f"fcc_{tier}",
                    "qtype": "mcq",
                    "question": qtxt,
                    "options": [str(a).strip() for a in answers],
                    "gold_answer": LETTERS[corr_idx],
                    "difficulty": tier,
                })
            else:
                ans_txt = str(answers[corr_idx]).strip()
                all_opts = "; ".join(f"{LETTERS[k]}) {str(a).strip()}" for k, a in enumerate(answers))
                train_items.append({
                    "id": f"ham_tr_{tier}_{qid}",
                    "source": f"fcc_{tier}_train",
                    "question": qtxt,
                    "options": [str(a).strip() for a in answers],
                    "answer_letter": LETTERS[corr_idx],
                    "text": (
                        f"FCC {tier.title()} Amateur Radio Pool ({qid})\n"
                        f"Topic Question: {qtxt}\n"
                        f"Verified Answer: {ans_txt}\n"
                        f"Context Options: {all_opts}\n"
                        f"(Distill the underlying RF physics, formula, safety, or exact Part 97 rule — NOT option letters.)"
                    ),
                })

    # Optional: StephenGenusa/antenna-modeling technical markdown files
    try:
        api_url = "https://api.github.com/repos/StephenGenusa/antenna-modeling/contents"
        req = urllib.request.Request(api_url, headers={"User-Agent": "callosa-brains-bench/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            entries = json.loads(r.read().decode("utf-8"))
        for ent in entries:
            name = ent.get("name", "")
            dl = ent.get("download_url")
            if dl and name.lower().endswith((".md", ".txt")) and (ent.get("size") or 0) <= 200000:
                fp = download_file(dl, RAW_DIR / f"ant_{name}")
                txt = fp.read_text(encoding="utf-8", errors="replace").strip()
                # Split into ~250 word chunks
                words = txt.split()
                for ci in range(0, min(len(words), 4000), 220):
                    chunk = " ".join(words[ci : ci + 250])
                    if len(chunk) >= 200:
                        train_items.append({
                            "id": f"ant_{name}_{ci}",
                            "source": "antenna_modeling_nec2",
                            "text": f"Antenna Modeling / NEC-2 Reference ({name}):\n{chunk}",
                        })
    except Exception as e:
        print(f"WARN antenna-modeling fetch skipped: {e}")

    with open(tr_cache, "w", encoding="utf-8") as f:
        for it in train_items:
            f.write(json.dumps(it) + "\n")
    with open(te_cache, "w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it) + "\n")
    return train_items, test_items


def load_supergpqa_cached() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Load m-a-p/SuperGPQA and deterministically split 50/50 into test-topup vs train-only buckets."""
    from datasets import load_dataset
    filt_cache = RAW_DIR / "supergpqa_filtered.jsonl"
    tr_only_cache = RAW_DIR / "supergpqa_train_only.jsonl"

    rf_kw = re.compile(
        r"\b(rf|radio|antenna|dipole|yagi|modulation|fm|am|ssb|psk|fsk|qam|ofdm|"
        r"circuit|impedance|reactance|resonan|filter|amplifier|op-?amp|transistor|mosfet|"
        r"transmission line|coax|waveguide|swr|vswr|smith chart|frequency|wavelength|"
        r"propagation|ionospher|decibel|dbm|dbi|snr|noise figure|superheterodyne|"
        r"mixer|oscillator|pll|balun|inductor|capacitor|fourier|nyquist|bandwidth|signal)\b",
        re.IGNORECASE,
    )

    if not filt_cache.exists():
        print("Caching filtered m-a-p/SuperGPQA rows...")
        ds = load_dataset("m-a-p/SuperGPQA", split="train")
        rows = []
        for row in ds:
            field = str(row.get("field") or "").strip()
            subj = None
            if field == "Computer Science and Technology":
                subj = "coding"
            elif field in ("Information and Communication Engineering", "Electronic Science and Technology", "Electrical Engineering"):
                subj = "ham_radio"
            elif field == "Physics":
                subj = "physics"
            elif field in ("Clinical Medicine", "Basic Medicine"):
                subj = "medicine"
            if not subj:
                continue
            opts = list(row.get("options") or [])
            ans_letter = str(row.get("answer_letter") or "").strip().upper()
            if not (2 <= len(opts) <= 10) or ans_letter not in LETTERS[: len(opts)]:
                continue
            uuid = str(row.get("uuid") or "")
            qtxt = str(row.get("question") or "").strip()
            if not uuid or not qtxt:
                continue
            rows.append({
                "uuid": uuid,
                "subject": subj,
                "field": field,
                "subfield": str(row.get("subfield") or ""),
                "difficulty": str(row.get("difficulty") or "phd"),
                "question": qtxt,
                "options": [str(o).strip() for o in opts],
                "answer_letter": ans_letter,
            })
        with open(filt_cache, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    else:
        rows = [json.loads(l) for l in open(filt_cache, encoding="utf-8")]

    test_buckets: dict[str, list[dict]] = {s: [] for s in SUBJECTS}
    train_buckets: dict[str, list[dict]] = {s: [] for s in SUBJECTS}
    rng = random.Random(20261223)

    for r in rows:
        subj = r["subject"]
        uuid = r["uuid"]
        h = int(hashlib.sha256(f"supergpqa_v1::{uuid}".encode()).hexdigest()[:8], 16) % 100
        opts = r["options"]
        ans = r["answer_letter"]
        if h < 50:
            item = {
                "id": f"{subj}_sgpqa_{uuid[:12]}",
                "subject": subj,
                "source": f"supergpqa_{r['field'].lower().replace(' ', '_')}",
                "qtype": "mcq",
                "question": r["question"],
                "options": opts,
                "gold_answer": ans,
                "difficulty": r["difficulty"],
            }
            if subj == "ham_radio":
                item["_rf_match"] = 1 if rf_kw.search(r["question"] + " " + r["subfield"]) else 0
            test_buckets[subj].append(item)
        else:
            ans_idx = LETTERS.index(ans)
            ans_txt = opts[ans_idx]
            opts_str = "; ".join(f"{LETTERS[k]}) {o}" for k, o in enumerate(opts))
            train_buckets[subj].append({
                "id": f"{subj}_sgpqa_tr_{uuid[:12]}",
                "subject": subj,
                "source": f"supergpqa_{r['field'].lower().replace(' ', '_')}_train",
                "question": r["question"],
                "options": opts,
                "answer_letter": ans,
                "text": (
                    f"Advanced {subj.replace('_', ' ').title()} Concept ({r['field']} / {r['subfield']}): "
                    f"{r['question']}\nOptions: {opts_str}\nCorrect Answer: {ans}) {ans_txt}"
                ),
            })

    for subj in SUBJECTS:
        rng.shuffle(test_buckets[subj])
        rng.shuffle(train_buckets[subj])
    # Prioritize RF/antenna/circuit/signal questions FIRST for ham_radio
    test_buckets["ham_radio"].sort(key=lambda x: -x.get("_rf_match", 0))
    for it in test_buckets["ham_radio"]:
        it.pop("_rf_match", None)

    with open(tr_only_cache, "w", encoding="utf-8") as f:
        for subj in SUBJECTS:
            for it in train_buckets[subj]:
                f.write(json.dumps(it) + "\n")

    print(
        "SuperGPQA split ready: "
        + ", ".join(
            f"{s}(test={len(test_buckets[s])}/train={len(train_buckets[s])})"
            for s in ["coding", "ham_radio", "physics", "medicine"]
        )
    )
    return test_buckets, train_buckets


# ---------------------------------------------------------------------------
# Stock Model Screening
# ---------------------------------------------------------------------------
def call_stock_model(prompt: str, max_tokens: int = 3072, timeout: float = 120.0) -> tuple[str, str, dict]:
    payload = {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "system",
                "content": "You are a knowledgeable expert. Solve the question accurately and concisely without guessing.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        LLM_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    usage = data.get("usage") or {}
    return content, reasoning, usage


def load_screen_cache() -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if SCREEN_LOG.exists():
        with open(SCREEN_LOG, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cache[rec["id"]] = rec
                except Exception:
                    pass
    return cache


def screen_subject(
    subject: str,
    candidates: list[dict],
    target_misses: int,
    concurrency: int,
    cache: dict[str, dict],
    lock: threading.Lock,
) -> list[dict]:
    misses = [
        cache[c["id"]] for c in candidates
        if c["id"] in cache
        and not cache[c["id"]]["correct"]
        and not cache[c["id"]].get("error")
        and cache[c["id"]].get("pred") is not None
    ]
    cand_by_id = {c["id"]: c for c in candidates}
    if len(misses) >= target_misses:
        print(f"[{subject}] Already have {len(misses)} cached genuine misses >= {target_misses}")
        return [cand_by_id[m["id"]] | {"stock_pred": m["pred"], "stock_response": m["content"][:500]} for m in misses[:target_misses]]

    pending = [c for c in candidates if c["id"] not in cache]
    print(f"[{subject}] Screening {len(pending)} candidates for GENUINE misses (cached={len(misses)}/{target_misses}, concurrency={concurrency})...")
    checked = sum(1 for c in candidates if c["id"] in cache)
    correct_cnt = sum(1 for c in candidates if c["id"] in cache and cache[c["id"]]["correct"])
    trunc_cnt = sum(1 for c in candidates if c["id"] in cache and not cache[c["id"]]["correct"] and not cache[c["id"]].get("error") and cache[c["id"]].get("pred") is None)
    t0 = time.time()

    def _work(item: dict) -> dict:
        prompt = format_question_prompt(item)
        try:
            content, reasoning, usage = call_stock_model(prompt, max_tokens=3072, timeout=120.0)
            ok, pred = grade_response(item, content if content else reasoning)
            return {
                "id": item["id"],
                "subject": subject,
                "correct": bool(ok),
                "pred": pred,
                "gold": item["gold_answer"],
                "content": content,
                "error": None,
                "tokens": usage.get("completion_tokens", 0),
            }
        except Exception as e:
            return {
                "id": item["id"],
                "subject": subject,
                "correct": False,
                "pred": None,
                "gold": item["gold_answer"],
                "content": "",
                "error": f"{type(e).__name__}: {e}",
                "tokens": 0,
            }

    batch_size = concurrency * 3
    idx = 0
    with open(SCREEN_LOG, "a", encoding="utf-8") as log_f:
        while idx < len(pending) and len(misses) < target_misses:
            batch = pending[idx : idx + batch_size]
            idx += batch_size
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for res in ex.map(_work, batch):
                    with lock:
                        cache[res["id"]] = res
                        log_f.write(json.dumps(res) + "\n")
                        log_f.flush()
                        checked += 1
                        if res["error"]:
                            continue
                        if res["correct"]:
                            correct_cnt += 1
                        elif res.get("pred") is None:
                            trunc_cnt += 1
                        else:
                            misses.append(res)
            dt = time.time() - t0
            print(f"  [{subject}] checked={checked} correct={correct_cnt} trunc={trunc_cnt} genuine_misses={len(misses)}/{target_misses} ({dt:.1f}s)", flush=True)

    if len(misses) < target_misses:
        raise RuntimeError(f"[{subject}] Only found {len(misses)}/{target_misses} stock misses from {len(candidates)} candidates!")
    return [
        cand_by_id[m["id"]] | {"stock_pred": m["pred"], "stock_response": m["content"][:600]}
        for m in misses[:target_misses]
    ]


def scrub_corpus(subject: str, corpus: list[dict], fps: dict[str, Any]) -> tuple[list[dict], int]:
    stems = set(fps["normalized_stems"])
    all_test_grams = [set(g) for g in fps["six_grams"]]
    kept = []
    dropped = 0
    for item in corpus:
        txt = item.get("text", "")
        q = item.get("question", "")
        nq = normalize_text(q) if q else ""
        if nq and nq in stems:
            dropped += 1
            continue
        ig = word_ngrams(q + " " + txt, 6)
        leaked = False
        for tg in all_test_grams:
            if len(tg) >= 4 and containment(tg, ig) >= 0.35:
                leaked = True
                break
        if leaked:
            dropped += 1
            continue
        kept.append(item)
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-subject", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--skip-screen", action="store_true")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)

    # Load all datasets
    mmlu_pro_val, mmlu_pro_test = load_mmlu_pro_cached()
    math_train, math_test = load_hendrycks_math_cached()
    medqa_train, medqa_test = load_medqa_cached()
    coding_extra = load_coding_extra_corpora()
    med_extra = load_medicine_extra_corpora()
    phys_extra = load_physics_extra_corpora()
    ham_train, ham_test = load_ham_radio_cached()
    sgpqa_test, _sgpqa_train = load_supergpqa_cached()

    rng = random.Random(20261222)

    # ---- Prepare Test Candidate Pools ----
    coding_cands = []
    for r in mmlu_pro_test:
        if r["category"] == "computer science":
            coding_cands.append({
                "id": f"coding_mmlupro_{r['question_id']}",
                "subject": "coding",
                "source": "mmlu_pro_cs_test",
                "qtype": "mcq",
                "question": r["question"],
                "options": r["options"],
                "gold_answer": r["answer"].strip().upper(),
                "difficulty": "pro",
            })
    rng.shuffle(coding_cands)
    # Top-up fallback for coding from MMLU CS test split (strictly disjoint from validation/dev in train corpus!)
    try:
        from datasets import load_dataset
        mmlu_topup = []
        for sub in ["college_computer_science", "computer_security", "machine_learning"]:
            ds_t = load_dataset("cais/mmlu", sub, split="test")
            for i, r in enumerate(ds_t):
                ans_idx = int(r["answer"])
                mmlu_topup.append({
                    "id": f"coding_mmlu_{sub}_{i}",
                    "subject": "coding",
                    "source": f"mmlu_{sub}_test",
                    "qtype": "mcq",
                    "question": r["question"],
                    "options": list(r["choices"]),
                    "gold_answer": LETTERS[ans_idx],
                    "difficulty": "mmlu_test",
                })
        rng.shuffle(mmlu_topup)
        coding_cands.extend(mmlu_topup)
    except Exception as e:
        print(f"WARN MMLU CS test top-up: {e}")

    # Math: prioritize Level 4-5, stratified across 7 subfields, clean gradable boxed answers
    math_by_sf: dict[str, list[dict]] = {}
    for i, r in enumerate(math_test):
        gold = extract_boxed(r["solution"])
        if not gold or len(gold) > 40:
            continue
        lvl_m = re.search(r"(\d)", str(r.get("level", "")))
        lvl = int(lvl_m.group(1)) if lvl_m else 3
        # Ensure clean numeric or simple symbolic answer
        norm = normalize_math_expr(gold)
        if not norm or any(bad in norm for bad in ["matrix", "begin", "cases", "text", "mbox"]):
            continue
        math_by_sf.setdefault(r["subfield"], []).append({
            "id": f"math_{r['subfield']}_{i}",
            "subject": "math",
            "source": f"hendrycks_math_{r['subfield']}_test",
            "qtype": "math",
            "question": r["problem"],
            "options": [],
            "gold_answer": gold,
            "difficulty": f"level_{lvl}",
            "_lvl": lvl,
        })
    math_cands = []
    for sf in sorted(math_by_sf):
        rows = math_by_sf[sf]
        rng.shuffle(rows)
        rows.sort(key=lambda x: -x["_lvl"])
        math_by_sf[sf] = rows
    # Round-robin across subfields so test_100 is balanced across all 7 math subfields!
    max_len = max(len(v) for v in math_by_sf.values())
    for k in range(max_len):
        for sf in sorted(math_by_sf):
            if k < len(math_by_sf[sf]):
                item = dict(math_by_sf[sf][k])
                item.pop("_lvl", None)
                math_cands.append(item)

    med_cands = []
    for i, r in enumerate(medqa_test):
        opts_dict = r["options"]
        opts = [opts_dict[ch] for ch in ["A", "B", "C", "D"] if ch in opts_dict]
        if len(opts) != 4:
            continue
        med_cands.append({
            "id": f"med_medqa_{i}",
            "subject": "medicine",
            "source": "medqa_usmle_test",
            "qtype": "mcq",
            "question": r["question"],
            "options": opts,
            "gold_answer": r["answer_idx"].strip().upper(),
            "difficulty": "usmle",
        })
    rng.shuffle(med_cands)

    phys_cands = []
    for r in mmlu_pro_test:
        if r["category"] == "physics":
            phys_cands.append({
                "id": f"phys_mmlupro_{r['question_id']}",
                "subject": "physics",
                "source": "mmlu_pro_physics_test",
                "qtype": "mcq",
                "question": r["question"],
                "options": r["options"],
                "gold_answer": r["answer"].strip().upper(),
                "difficulty": "pro",
            })
    rng.shuffle(phys_cands)

    # Prioritize Extra, then General, then Technician for hard Ham misses
    ham_extra = [c for c in ham_test if c["difficulty"] == "extra"]
    ham_gen = [c for c in ham_test if c["difficulty"] == "general"]
    ham_tech = [c for c in ham_test if c["difficulty"] == "technician"]
    rng.shuffle(ham_extra); rng.shuffle(ham_gen); rng.shuffle(ham_tech)
    ham_cands = ham_extra + ham_gen + ham_tech

    # Append SuperGPQA strictly-held-out test top-ups AFTER all primary candidates
    coding_cands.extend(sgpqa_test["coding"])
    ham_cands.extend(sgpqa_test["ham_radio"])
    phys_cands.extend(sgpqa_test["physics"])
    med_cands.extend(sgpqa_test["medicine"])

    print(f"Candidate pools: coding={len(coding_cands)}, math={len(math_cands)}, medicine={len(med_cands)}, physics={len(phys_cands)}, ham_radio={len(ham_cands)}")

    # ---- Screen Stock Model ----
    all_selected: list[dict] = []
    if not args.skip_screen:
        cache = load_screen_cache()
        lock = threading.Lock()
        for subj, cands in [
            ("coding", coding_cands),
            ("math", math_cands),
            ("medicine", med_cands),
            ("physics", phys_cands),
            ("ham_radio", ham_cands),
        ]:
            selected = screen_subject(subj, cands, args.target_per_subject, args.concurrency, cache, lock)
            all_selected.extend(selected)

        with open(TEST_500_PATH, "w", encoding="utf-8") as f:
            for item in all_selected:
                f.write(json.dumps(item) + "\n")

        smoke = []
        for subj in SUBJECTS:
            smoke.extend([x for x in all_selected if x["subject"] == subj][:5])
        with open(TEST_25_PATH, "w", encoding="utf-8") as f:
            for item in smoke:
                f.write(json.dumps(item) + "\n")
        print(f"Saved {len(all_selected)} locked misses to {TEST_500_PATH} and {len(smoke)} to {TEST_25_PATH}")
    else:
        all_selected = [json.loads(l) for l in open(TEST_500_PATH, encoding="utf-8")]

    # ---- Build Contamination Fingerprints ----
    fps = {
        "count": len(all_selected),
        "normalized_stems": [normalize_text(x["question"]) for x in all_selected],
        "six_grams": [sorted(word_ngrams(x["question"], 6)) for x in all_selected],
        "ids": [x["id"] for x in all_selected],
    }
    FP_PATH.write_text(json.dumps(fps), encoding="utf-8")

    # ---- Build Disjoint Training Corpora ----
    # Coding
    coding_corp = []
    for r in mmlu_pro_val:
        if r["category"] == "computer science":
            opts = "; ".join(f"{LETTERS[k]}) {o}" for k, o in enumerate(r["options"]))
            coding_corp.append({
                "id": f"coding_val_{r['question_id']}",
                "source": "mmlu_pro_cs_val",
                "question": r["question"],
                "options": r["options"],
                "answer_letter": r["answer"],
                "text": f"CS Question: {r['question']}\nOptions: {opts}\nCorrect Answer: {r['answer']}\nExplanation: {r.get('cot_content','')}",
            })
    coding_corp.extend(coding_extra)

    # Math: stratified sample of 1,400 train problems with full worked LaTeX solutions
    math_tr_by_sf: dict[str, list[dict]] = {}
    for i, r in enumerate(math_train):
        gold = extract_boxed(r["solution"]) or ""
        math_tr_by_sf.setdefault(r["subfield"], []).append({
            "id": f"math_tr_{r['subfield']}_{i}",
            "source": f"hendrycks_math_{r['subfield']}_train",
            "subfield": r["subfield"],
            "question": r["problem"],
            "gold_answer": gold,
            "solution": r["solution"],
            "text": f"Math Topic: {r['subfield']} ({r.get('level','')})\nProblem: {r['problem']}\nWorked Solution:\n{r['solution']}",
        })
    math_corp = []
    for sf in sorted(math_tr_by_sf):
        rows = math_tr_by_sf[sf]
        rng.shuffle(rows)
        math_corp.extend(rows[:200])

    # Medicine
    med_corp = list(med_extra)
    medqa_tr_sample = list(medqa_train)
    rng.shuffle(medqa_tr_sample)
    for i, r in enumerate(medqa_tr_sample[:400]):
        opts_d = r["options"]
        opts = [opts_d[ch] for ch in ["A", "B", "C", "D"] if ch in opts_d]
        ans = r["answer_idx"].strip().upper()
        ans_txt = opts_d.get(ans, "")
        med_corp.append({
            "id": f"medqa_tr_{i}",
            "source": "medqa_usmle_train",
            "question": r["question"],
            "options": opts,
            "answer_letter": ans,
            "text": f"Clinical Case: {r['question']}\nCorrect Answer: {ans}) {ans_txt}\nOptions: {'; '.join(f'{k}) {v}' for k,v in opts_d.items())}",
        })

    # Physics
    phys_corp = list(phys_extra)
    for r in mmlu_pro_val:
        if r["category"] == "physics":
            opts = "; ".join(f"{LETTERS[k]}) {o}" for k, o in enumerate(r["options"]))
            phys_corp.append({
                "id": f"phys_val_{r['question_id']}",
                "source": "mmlu_pro_physics_val",
                "question": r["question"],
                "options": r["options"],
                "answer_letter": r["answer"],
                "text": f"Physics Question: {r['question']}\nOptions: {opts}\nCorrect Answer: {r['answer']}\nExplanation: {r.get('cot_content','')}",
            })

    # Ham Radio
    ham_corp = list(ham_train)

    for subj, corp in [
        ("coding", coding_corp),
        ("math", math_corp),
        ("medicine", med_corp),
        ("physics", phys_corp),
        ("ham_radio", ham_corp),
    ]:
        scrubbed, dropped = scrub_corpus(subj, corp, fps)
        out_p = CORPORA_DIR / f"{subj}_train_corpus.jsonl"
        with open(out_p, "w", encoding="utf-8") as f:
            for it in scrubbed:
                f.write(json.dumps(it) + "\n")
        print(f"Corpus [{subj:10s}]: kept={len(scrubbed):4d}  dropped_contamination={dropped:3d}  -> {out_p.name}")


if __name__ == "__main__":
    main()
