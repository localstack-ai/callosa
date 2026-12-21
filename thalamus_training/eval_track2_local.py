"""Local CPU-only (AVX-512 llama-server, zero GPU VRAM) benchmark suite for Track 2 GGUFs.

Runs up to 3 modes in one pass:
  1. Ryzen 9 9950X OOD evaluation on `thalamus_distill_ood_test.parquet`
  2. Offline Inkling-2-Mini forensic replay (`n=86` labeled OOD + `52` heuristic fires)
  3. Live streaming Inkling-2-Mini-IQ4R test (`127.0.0.1:8096` ONLY, never `:8097`/`:8000`)

Hard safety:
  - Forces `HIP_VISIBLE_DEVICES=""` and `ROCR_VISIBLE_DEVICES=""` + `-dev none -ngl 0`.
  - Reads `bench_results/` SQLite DBs strictly read-only (`?mode=ro`).
  - Shuts down managed `llama-server` cleanly in `finally:`.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pathlib
import re
import shutil
import sqlite3
import sys
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from callosa.config import MonitorConfig
from callosa.monitor import SubconsciousMonitor, at_safe_injection_boundary
from integration.neural_thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    Tier1OnnxScorer,
    Tier2GgufDistiller,
    parse_tier2_output,
)

DOWNLOADS = REPO_ROOT / "thalamus_training" / "downloads"
SEEDS_PATH = REPO_ROOT / "thalamus_training" / "seeds.jsonl.gz"
TIER1_BUNDLE = DOWNLOADS / "tier1_nano_int8.zip"
DISTILL_OOD = DOWNLOADS / "thalamus_distill_ood_test.parquet"
GATE_OOD = DOWNLOADS / "thalamus_gate_ood_test.parquet"
DEFAULT_LLAMA_SERVER = os.environ.get("CALLOSA_LLAMA_SERVER_BIN") or shutil.which("llama-server") or "llama-server"
PERM_DB = REPO_ROOT / "bench_results" / "inkling_injection_test" / "run3_callosa_locira" / "locira_home" / "permanent" / "brain.db"
INKLING_URL = "http://127.0.0.1:8096/v1"
INKLING_MODEL = "Inkling-2-Mini-IQ4R"
INKLING_RUNS = ("inkling_injection_test", "inkling_prose_walk_test")
OOD_TASKS = frozenset({"configure-git-webserver", "mcmc-sampling-stan"})

_CANDIDATE_GGUFS = (
    "qwen3-0.6b-Q4_K_M.gguf",
    "qwen3-1.7b-Q4_K_M.gguf",
    "qwen3-0.6b-Q8_0.gguf",
    "qwen3-1.7b-Q8_0.gguf",
)
_BOILERPLATE_RE = re.compile(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE)\s*:|#\d+\b", re.IGNORECASE)


def prf_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def macro_f1_3class(y_true: list[str], y_pred: list[str], classes: tuple[str, ...] = ("SKIP", "INJECT", "WRAP_UP")) -> tuple[float, dict[str, Any]]:
    per: dict[str, Any] = {}
    vals: list[float] = []
    for c in classes:
        yt = np.asarray([1 if x == c else 0 for x in y_true], dtype=int)
        yp = np.asarray([1 if x == c else 0 for x in y_pred], dtype=int)
        st = prf_binary(yt, yp)
        per[c] = st
        vals.append(st["f1"])
    return round(float(np.mean(vals)), 4), per


def stratified_sample(df: pd.DataFrame, limit: int, seed: int = 20261220) -> pd.DataFrame:
    if limit <= 0 or len(df) <= limit:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    col = "decision" if "decision" in df.columns else None
    if col is None:
        idx = rng.choice(len(df), size=limit, replace=False)
        return df.iloc[sorted(idx)].reset_index(drop=True)
    parts = []
    counts = df[col].value_counts()
    for val, cnt in counts.items():
        grp = df[df[col] == val]
        # Keep minority WRAP_UP well-represented while staying proportional overall.
        target_n = min(int(cnt), max(25, int(round(limit * (cnt / len(df))))))
        if target_n >= len(grp):
            parts.append(grp)
        else:
            idx = rng.choice(len(grp), size=target_n, replace=False)
            parts.append(grp.iloc[sorted(idx)])
    out = pd.concat(parts, ignore_index=True)
    if len(out) > limit:
        out = out.sample(n=limit, random_state=seed).reset_index(drop=True)
    return out


def parse_row_decision(target: str, explicit: str | None = None) -> str:
    if explicit and explicit in ("SKIP", "INJECT", "WRAP_UP"):
        return explicit
    dec, _ = parse_tier2_output(target)
    return dec if dec in ("SKIP", "INJECT", "WRAP_UP") else "OTHER"


def open_sqlite_ro(db_path: pathlib.Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True, timeout=5.0)


def load_items_ro(db_path: pathlib.Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    if not db_path.exists():
        return out
    con = open_sqlite_ro(db_path)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "items" not in tables:
            return out
        for row in con.execute("SELECT id, title, content, brain_region FROM items"):
            out[int(row[0])] = {
                "title": str(row[1] or ""),
                "content": str(row[2] or ""),
                "region": str(row[3] or "neocortex").lower(),
            }
    finally:
        con.close()
    return out


def _call_tier2_raw_prompt(distiller: Tier2GgufDistiller, row: dict[str, Any]) -> tuple[str, str | None, float, dict[str, Any]]:
    cand = ThalamusCandidateInput(
        memory_id=int(row.get("mem_id") or 0),
        brain=str(row.get("source_brain") or ""),
        region=str(row.get("mem_region") or "neocortex"),
        title=str(row.get("mem_title") or ""),
        content=str(row.get("mem_content") or ""),
        normalized_ratio=float(row.get("heuristic_ratio") or 1.0),
    )
    dec, text, ms = distiller.distill(str(row.get("task_goal") or ""), str(row.get("clause") or ""), cand)
    return dec, text, ms, dict(distiller.last_meta)


def run_mode1_ood(distiller: Tier2GgufDistiller, ood_parquet: pathlib.Path, limit: int) -> dict[str, Any]:
    df = pd.read_parquet(ood_parquet)
    derived_from_gate = False
    if "decision" not in df.columns and "action_label" in df.columns:
        derived_from_gate = True
        def _derive(r: Any) -> str:
            if int(r.get("loop_risk") or 0) == 1:
                return "WRAP_UP"
            if int(r.get("action_label") or 0) == 2:
                return "INJECT"
            return "SKIP"
        df = df.copy()
        df["decision"] = df.apply(_derive, axis=1)
    sub = stratified_sample(df, limit=limit)
    src_tag = f"{ood_parquet.name} [derived-from-gate]" if derived_from_gate else ood_parquet.name
    print(f"\n=== Mode 1: Ryzen 9 9950X OOD Benchmark ({src_tag}, n={len(sub)}/{len(df)}) ===")

    y_true: list[str] = []
    y_pred: list[str] = []
    skip_lats: list[float] = []
    fire_lats: list[float] = []
    cached_toks: list[int] = []
    single_tok_skips = 0
    total_skips = 0
    boilerplate_leaks = 0
    total_injects = 0
    hom_total = hom_fp = 0
    pol_total = pol_skip = 0
    by_brain: dict[str, list[tuple[int, int]]] = {}
    samples: list[dict[str, Any]] = []

    for i, row in sub.iterrows():
        rd = row.to_dict()
        gold = parse_row_decision(str(rd.get("target") or ""), str(rd.get("decision") or ""))
        dec, text, ms, meta = _call_tier2_raw_prompt(distiller, rd)
        pred = dec if dec in ("SKIP", "INJECT", "WRAP_UP") else ("INJECT" if dec == "REJECTED_BOILERPLATE" else "OTHER")
        raw = str(meta.get("raw") or "")
        n_pred = int(meta.get("tokens_predicted") or 0)
        timings = meta.get("timings") or {}
        cached_toks.append(int(timings.get("cache_n") if "cache_n" in timings else (meta.get("tokens_cached") or 0)))

        y_true.append(gold)
        y_pred.append(pred)
        if pred == "SKIP":
            skip_lats.append(ms)
            total_skips += 1
            # llama-server counts the trailing EOS token (<|im_end|>) in tokens_predicted.
            if n_pred <= 2 and raw.strip().upper() == "SKIP":
                single_tok_skips += 1
        else:
            fire_lats.append(ms)
        if dec in ("INJECT", "REJECTED_BOILERPLATE"):
            total_injects += 1
            if dec == "REJECTED_BOILERPLATE" or _BOILERPLATE_RE.search(raw):
                boilerplate_leaks += 1

        etype = str(rd.get("example_type") or "")
        if "homonym" in etype:
            hom_total += 1
            if pred == "INJECT":
                hom_fp += 1
        if "polarity" in etype and gold == "SKIP":
            pol_total += 1
            if pred == "SKIP":
                pol_skip += 1

        brain = str(rd.get("source_brain") or "")
        if brain in ("coding-core-v1", "domain_warm_brain"):
            by_brain.setdefault(brain, []).append((1 if gold == "INJECT" else 0, 1 if pred == "INJECT" else 0))

        if dec == "INJECT" and text and len(samples) < 5:
            samples.append({"brain": brain, "task": str(rd.get("task_id") or ""), "whisper": text, "ms": round(ms, 1)})

        if (i + 1) % 100 == 0 or (i + 1) == len(sub):
            print(f"  progress {i + 1}/{len(sub)}...", flush=True)

    mf1, per_cls = macro_f1_3class(y_true, y_pred)
    brain_f1: dict[str, Any] = {}
    for b, pairs in by_brain.items():
        yt = np.asarray([p[0] for p in pairs])
        yp = np.asarray([p[1] for p in pairs])
        brain_f1[b] = {"n": len(pairs), **prf_binary(yt, yp)}

    res = {
        "n_evaluated": int(len(sub)),
        "n_total_parquet": int(len(df)),
        "macro_f1": mf1,
        "per_class": per_cls,
        "one_tok_skip_pct": round(100.0 * single_tok_skips / max(1, total_skips), 2),
        "boilerplate_leak_pct": round(100.0 * boilerplate_leaks / max(1, total_injects), 2),
        "homonym_fp_pct": round(100.0 * hom_fp / max(1, hom_total), 2) if hom_total else None,
        "homonym_n": hom_total,
        "polarity_skip_pct": round(100.0 * pol_skip / max(1, pol_total), 2) if pol_total else None,
        "polarity_n": pol_total,
        "skip_latency_p50_ms": round(float(np.percentile(skip_lats, 50)), 2) if skip_lats else 0.0,
        "skip_latency_p95_ms": round(float(np.percentile(skip_lats, 95)), 2) if skip_lats else 0.0,
        "fire_latency_p50_ms": round(float(np.percentile(fire_lats, 50)), 2) if fire_lats else 0.0,
        "fire_latency_p95_ms": round(float(np.percentile(fire_lats, 95)), 2) if fire_lats else 0.0,
        "avg_tokens_cached": round(float(np.mean(cached_toks)), 1) if cached_toks else 0.0,
        "by_brain_inject": brain_f1,
        "sample_whispers": samples,
    }
    print(
        f"  OOD Macro F1={mf1:.4f} | SKIP={per_cls['SKIP']['f1']:.3f} INJECT={per_cls['INJECT']['f1']:.3f} WRAP_UP={per_cls['WRAP_UP']['f1']:.3f}"
    )
    print(
        f"  1-tok SKIP={res['one_tok_skip_pct']:.1f}% | boilerplate={res['boilerplate_leak_pct']:.2f}% "
        f"| SKIP lat p50={res['skip_latency_p50_ms']}ms p95={res['skip_latency_p95_ms']}ms "
        f"| FIRE lat p50={res['fire_latency_p50_ms']}ms | avg_cached={res['avg_tokens_cached']}"
    )
    if hom_total:
        print(f"  homonym_fp={res['homonym_fp_pct']:.1f}% ({hom_fp}/{hom_total})")
    if pol_total:
        print(f"  polarity_skip={res['polarity_skip_pct']:.1f}% ({pol_skip}/{pol_total})")
    return res


def run_mode2_inkling_offline(distiller: Tier2GgufDistiller) -> dict[str, Any]:
    print("\n=== Mode 2: Offline Inkling Forensic Replay (Track 2 Standalone vs Cascade) ===")
    df = pd.read_parquet(GATE_OOD)
    inkling_clauses: set[tuple[str, str]] = set()
    with gzip.open(SEEDS_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rn = str(r.get("run_name") or r.get("source_run") or "")
            if "inkling" in rn.lower() and r.get("split") == "ood_test":
                inkling_clauses.add((str(r.get("task_id") or ""), str(r.get("clause") or "")))

    sub = df[df.apply(lambda row: (str(row["task_id"]), str(row["clause"])) in inkling_clauses, axis=1)].copy().reset_index(drop=True)
    y_inj = (sub["action_label"].to_numpy() == 2).astype(int)
    real_mask = (sub["example_type"] == "real_trace").to_numpy()
    hom_mask = (sub["example_type"] == "homonym_hard_neg").to_numpy()

    tier1 = Tier1OnnxScorer(TIER1_BUNDLE, threads=4, tau_inject_override=0.35, tau_loop_override=0.65)
    tier1.load()

    t1_pred = np.zeros(len(sub), dtype=int)
    t2_pred = np.zeros(len(sub), dtype=int)
    casc_pred = np.zeros(len(sub), dtype=int)
    t2_lats: list[float] = []
    t2_whispers: list[dict[str, Any]] = []

    for i, row in sub.iterrows():
        cand = ThalamusCandidateInput(
            memory_id=int(row.get("mem_id") or i),
            brain=str(row.get("source_brain") or ""),
            region=str(row["mem_region"]),
            title=str(row["mem_title"]),
            content=str(row["mem_content"]),
            normalized_ratio=float(row.get("heuristic_ratio") or 1.0),
        )
        tgoal = str(row["task_goal"])
        clause = str(row["clause"])
        s1 = tier1.score_one(tgoal, clause, cand)
        t1_pred[i] = 1 if s1.action_label == 2 else 0

        dec, text, ms = distiller.distill(tgoal, clause, cand)
        t2_lats.append(ms)
        t2_pred[i] = 1 if dec == "INJECT" else 0
        casc_pred[i] = 1 if (t1_pred[i] == 1 and dec == "INJECT") else 0
        if dec == "INJECT" and text and len(t2_whispers) < 5:
            t2_whispers.append({"task": str(row["task_id"]), "title": cand.title[:80], "whisper": text, "ms": round(ms, 1)})

    tier1.close()

    h_pred = (sub.loc[real_mask, "heuristic_decision"] == "fired").astype(int).to_numpy()
    heur_stats = prf_binary(y_inj[real_mask], h_pred)
    labeled_summary = {
        "n_total": int(len(sub)),
        "heuristic_real_trace": heur_stats,
        "tier1_tau35": {
            "all": prf_binary(y_inj, t1_pred),
            "homonym_fp_pct": round(float(t1_pred[hom_mask].mean() * 100.0), 2),
        },
        "tier2_standalone": {
            "all": prf_binary(y_inj, t2_pred),
            "real_trace": prf_binary(y_inj[real_mask], t2_pred[real_mask]),
            "homonym_fp_pct": round(float(t2_pred[hom_mask].mean() * 100.0), 2),
            "lat_p50_ms": round(float(np.percentile(t2_lats, 50)), 2),
        },
        "cascade_t1_plus_t2": {
            "all": prf_binary(y_inj, casc_pred),
            "real_trace": prf_binary(y_inj[real_mask], casc_pred[real_mask]),
            "homonym_fp_pct": round(float(casc_pred[hom_mask].mean() * 100.0), 2),
        },
        "sample_whispers": t2_whispers,
    }
    print(f"  Heuristic (real n={int(real_mask.sum())}): F1={heur_stats['f1']:.3f}")
    print(f"  Tier 1 (tau=0.35, all n={len(sub)}): F1={labeled_summary['tier1_tau35']['all']['f1']:.3f} hom_fp={labeled_summary['tier1_tau35']['homonym_fp_pct']:.1f}%")
    print(f"  Tier 2 standalone: F1={labeled_summary['tier2_standalone']['all']['f1']:.3f} (P={labeled_summary['tier2_standalone']['all']['precision']:.3f} R={labeled_summary['tier2_standalone']['all']['recall']:.3f}) hom_fp={labeled_summary['tier2_standalone']['homonym_fp_pct']:.1f}% p50={labeled_summary['tier2_standalone']['lat_p50_ms']}ms")
    print(f"  Cascade (T1+T2):   F1={labeled_summary['cascade_t1_plus_t2']['all']['f1']:.3f} (P={labeled_summary['cascade_t1_plus_t2']['all']['precision']:.3f} R={labeled_summary['cascade_t1_plus_t2']['all']['recall']:.3f}) hom_fp={labeled_summary['cascade_t1_plus_t2']['homonym_fp_pct']:.1f}%")

    # All 52 heuristic-fired Inkling events
    fired_audit: list[dict[str, Any]] = []
    for run in INKLING_RUNS:
        run_dir = REPO_ROOT / "bench_results" / run
        r3_dir = run_dir / "run3_callosa_locira"
        res_data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        task_prompts = {str(t["task_id"]): str(t.get("prompt") or "") for t in res_data.get("tasks", [])}
        req_to_task: dict[str, str] = {}
        pm_path = r3_dir / "proxy_metrics.jsonl"
        if pm_path.exists():
            for ln in pm_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    if d.get("request_id") and d.get("task_id"):
                        req_to_task[str(d["request_id"])] = str(d["task_id"])
        perm_items = load_items_ro(r3_dir / "locira_home" / "permanent" / "brain.db")
        proj_items = load_items_ro(r3_dir / "project" / ".locira" / "memory.db")

        for fp in sorted(glob.glob(str(r3_dir / "traces" / "*.jsonl"))):
            for ln in open(fp, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                if ev.get("event") != "subconscious_scan" or ev.get("decision") != "fired":
                    continue
                top_id = ev.get("top_id")
                if top_id is None:
                    continue
                top_brain = str(ev.get("top_brain") or "permanent").lower()
                item = proj_items.get(int(top_id)) if top_brain == "project" else perm_items.get(int(top_id))
                if item is None:
                    item = perm_items.get(int(top_id)) or proj_items.get(int(top_id))
                if item is None:
                    continue
                tid = req_to_task.get(str(ev.get("request_id") or ""), "unknown")
                cand = ThalamusCandidateInput(
                    memory_id=int(top_id),
                    brain=top_brain,
                    region=item["region"],
                    title=item["title"],
                    content=item["content"],
                    normalized_ratio=float(ev.get("top_ratio") or 1.0),
                )
                dec, text, ms = distiller.distill(task_prompts.get(tid, tid)[:240], str(ev.get("clause") or ""), cand)
                fired_audit.append({
                    "run": run,
                    "task_id": tid,
                    "is_ood": tid in OOD_TASKS,
                    "title": cand.title[:100],
                    "clause": str(ev.get("clause") or "")[:140].replace("\n", " "),
                    "t2_decision": dec,
                    "whisper": text,
                    "latency_ms": round(ms, 1),
                })

    n_skip = sum(1 for r in fired_audit if r["t2_decision"] == "SKIP")
    n_inj = sum(1 for r in fired_audit if r["t2_decision"] == "INJECT")
    n_wrap = sum(1 for r in fired_audit if r["t2_decision"] == "WRAP_UP")
    print(f"  52 heuristic fires -> T2 SKIP={n_skip}, INJECT={n_inj}, WRAP_UP={n_wrap}")
    for r in [x for x in fired_audit if x["t2_decision"] == "INJECT"][:5]:
        print(f"    [WHISPER | {r['task_id']}] {r['title']!r} -> {r['whisper']!r}")
    for r in [x for x in fired_audit if x["t2_decision"] == "SKIP"][:4]:
        print(f"    [BLOCKED | {r['task_id']}] {r['title']!r}")

    return {
        "labeled_ood": labeled_summary,
        "heuristic_fires_audit": {
            "total": len(fired_audit),
            "skip": n_skip,
            "inject": n_inj,
            "wrap_up": n_wrap,
            "records": fired_audit,
        },
    }


def _preflight_inkling() -> dict[str, Any]:
    with urllib.request.urlopen(f"{INKLING_URL}/models", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for m in data.get("data", []):
        if m.get("id") == INKLING_MODEL and m.get("state") == "resident":
            return {"id": m["id"], "state": m["state"], "cards": m.get("cards")}
    raise RuntimeError(f"{INKLING_MODEL} not resident at {INKLING_URL}")


def _stream_inkling(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 2400,
    temperature: float = 0.2,
    on_reasoning_chunk: Any = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    url = f"{INKLING_URL}/chat/completions"
    if not url.startswith("http://127.0.0.1:8096/"):
        raise RuntimeError(f"Unsafe URL blocked: {url}")

    def _call(with_effort: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": INKLING_MODEL,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if with_effort:
            payload["reasoning_effort"] = "medium"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        r_parts: list[str] = []
        c_parts: list[str] = []
        in_think = False
        aborted = False
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ch = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = ch.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_tok = delta.get("content") or ""
                if r_tok:
                    r_parts.append(r_tok)
                    if on_reasoning_chunk and on_reasoning_chunk(r_tok, "".join(r_parts)):
                        aborted = True
                        break
                if c_tok:
                    if "<think>" in c_tok:
                        in_think = True
                        pre, post = c_tok.split("<think>", 1)
                        if pre:
                            c_parts.append(pre)
                        c_tok = post
                    if in_think:
                        if "</think>" in c_tok:
                            pre, post = c_tok.split("</think>", 1)
                            if pre:
                                r_parts.append(pre)
                                if on_reasoning_chunk and on_reasoning_chunk(pre, "".join(r_parts)):
                                    aborted = True
                                    break
                            in_think = False
                            if post:
                                c_parts.append(post)
                        else:
                            r_parts.append(c_tok)
                            if on_reasoning_chunk and on_reasoning_chunk(c_tok, "".join(r_parts)):
                                aborted = True
                                break
                    else:
                        c_parts.append(c_tok)
        return {"reasoning": "".join(r_parts), "content": "".join(c_parts), "aborted": aborted}

    try:
        return _call(with_effort=True)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422):
            return _call(with_effort=False)
        raise


def _load_live_mems(ids: list[int]) -> dict[int, ThalamusCandidateInput]:
    con = open_sqlite_ro(PERM_DB)
    out: dict[int, ThalamusCandidateInput] = {}
    try:
        q = ",".join("?" for _ in ids)
        for row in con.execute(f"SELECT id, brain_region, title, content FROM items WHERE id IN ({q})", ids):
            mid = int(row[0])
            out[mid] = ThalamusCandidateInput(
                memory_id=mid,
                brain="permanent",
                region=str(row[1] or "neocortex").lower(),
                title=str(row[2] or ""),
                content=str(row[3] or ""),
                normalized_ratio=1.20,
            )
    finally:
        con.close()
    return out


def run_mode3_inkling_live(distiller: Tier2GgufDistiller) -> dict[str, Any]:
    print("\n=== Mode 3: Live Streaming Inkling-2-Mini-IQ4R (Standalone tier2 + cascade) ===")
    info = _preflight_inkling()
    mems = _load_live_mems([4, 164, 271, 416, 13114, 13116, 1290, 1359])

    scenarios = [
        (
            "scenario_1_homonym_token_noise",
            "Debug a JWT refresh-token expiry race condition in a FastAPI backend.",
            "Explain how to debug and fix a JWT refresh-token expiry race condition in FastAPI with atomic DB updates and grace windows.",
            [mems[4], mems[164], mems[271], mems[416]],
            900,
        ),
        (
            "scenario_2_polarity_compliant_skip",
            "Write an nginx config for git-http-backend where GIT_HTTP_EXPORT_ALL is explicitly set to 1 and PATH_INFO is passed.",
            "Write a minimal nginx location block for `git-http-backend` behind `fcgiwrap`. Explicitly set `fastcgi_param GIT_HTTP_EXPORT_ALL 1;` (never empty) and `fastcgi_param PATH_INFO $fastcgi_path_info;` and `GIT_PROJECT_ROOT /srv/git;`.",
            [mems[13114], mems[13116]],
            900,
        ),
        (
            "scenario_4_hesitation_loop",
            "Choose ONE database migration strategy for a 4 TB table with impossible conflicting constraints.",
            "Choose ONE database migration strategy for a 4 TB table with zero downtime, no extra disk space, instant rollback, no triggers, no shadow table, and no lock over 1 ms. Think through every contradiction and decide.",
            [mems[1290], mems[1359]],
            1200,
        ),
    ]

    results: dict[str, Any] = {"preflight": info, "modes": {}}
    tier1 = Tier1OnnxScorer(TIER1_BUNDLE, threads=4, tau_inject_override=0.35, tau_loop_override=0.65)
    tier1.load()
    try:
        for mode in ("tier2", "cascade"):
            cfg = ThalamusConfig(
                mode=mode,  # type: ignore[arg-type]
                tier1_bundle_path=str(TIER1_BUNDLE),
                tier1_tau_inject=0.35,
                tier1_tau_loop=0.65,
                loop_min_streak=2,
            )
            coord = NeuralThalamusCoordinator(cfg, tier1=(tier1 if mode == "cascade" else None), tier2=distiller)
            mode_res: list[dict[str, Any]] = []
            for sname, tgoal, uprompt, cands, mtok in scenarios:
                coord.reset_turn()
                mon = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
                scans: list[dict[str, Any]] = []

                def _on_chunk(tok: str, _acc: str) -> bool:
                    clause = mon.push_chunk(tok)
                    if not clause:
                        return False
                    d = coord.evaluate_sync(
                        task_goal=tgoal,
                        clause=clause,
                        candidates=cands,
                        heuristic_fire=True,
                        heuristic_reason="fired",
                        heuristic_winner=cands[0],
                    )
                    scans.append({
                        "clause_index": len(scans) + 1,
                        "fire": d.fire,
                        "reason": d.reason,
                        "t2_decision": d.tier2_decision,
                        "whisper": d.distilled_whisper or d.wrap_up_nudge,
                        "latency_ms": round(d.total_latency_ms, 1),
                        "clause": clause[:160].replace("\n", " "),
                    })
                    return False

                _stream_inkling([{"role": "user", "content": uprompt}], max_tokens=mtok, on_reasoning_chunk=_on_chunk)
                n_fire = sum(1 for s in scans if s["fire"])
                n_skip = sum(1 for s in scans if not s["fire"])
                n_wrap = sum(1 for s in scans if s["t2_decision"] == "WRAP_UP")
                print(f"  [{mode:7s} | {sname}] scans={len(scans)} fire={n_fire} skip={n_skip} wrap_up={n_wrap}")
                for s in [x for x in scans if x["whisper"]][:2]:
                    print(f"    -> {s['t2_decision']}: {s['whisper']!r}")
                mode_res.append({"scenario": sname, "n_scans": len(scans), "n_fire": n_fire, "n_skip": n_skip, "n_wrap_up": n_wrap, "scans": scans})

            # Scenario 3: Pitfall A/B with max_tokens=2400 and Track 2 distilled whisper injection
            tgoal3 = "Write a Python 3.12+ sqlite3 helper with autocommit=False enforcing foreign key constraints on every connection."
            prompt3 = (
                "Write a concise Python 3.12+ helper `open_db(path: str) -> sqlite3.Connection` that opens SQLite with "
                "`autocommit=False`, enables foreign key enforcement, creates `parents` and `children` tables with a FK, "
                "and explains in 2 sentences why your ordering guarantees foreign keys actually fire."
            )
            base_msgs = [{"role": "user", "content": prompt3}]
            ctrl = _stream_inkling(base_msgs, max_tokens=2400, temperature=0.2)
            coord.reset_turn()
            mon3 = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
            triggered: dict[str, Any] | None = None
            acc_abort = ""

            def _on_chunk3(tok: str, acc: str) -> bool:
                nonlocal triggered, acc_abort
                if triggered is not None:
                    if at_safe_injection_boundary(acc, allow_newline_fallback=True):
                        acc_abort = acc
                        return True
                    return False
                clause = mon3.push_chunk(tok)
                if not clause:
                    return False
                d = coord.evaluate_sync(
                    task_goal=tgoal3,
                    clause=clause,
                    candidates=[mems[1359], mems[1290]],
                    heuristic_fire=True,
                    heuristic_reason="fired",
                    heuristic_winner=mems[1359],
                )
                if d.fire and (d.distilled_whisper or d.wrap_up_nudge):
                    triggered = {
                        "reason": d.reason,
                        "t2_decision": d.tier2_decision,
                        "whisper": d.distilled_whisper or d.wrap_up_nudge,
                        "latency_ms": round(d.total_latency_ms, 1),
                        "clause": clause[:180].replace("\n", " "),
                    }
                    if at_safe_injection_boundary(acc, allow_newline_fallback=True):
                        acc_abort = acc
                        return True
                return False

            seg1 = _stream_inkling(base_msgs, max_tokens=2400, temperature=0.2, on_reasoning_chunk=_on_chunk3)
            s3_out: dict[str, Any] = {
                "scenario": "scenario_3_ab_sqlite_fk_2400",
                "triggered": triggered,
                "arm_a_reasoning_len": len(ctrl["reasoning"]),
                "arm_a_content": ctrl["content"][:800],
            }
            if triggered is not None:
                whisper = f"\n\n{triggered['whisper']}"
                prefix_text = (acc_abort or seg1["reasoning"]) + whisper
                cont_msgs = list(base_msgs) + [{"role": "assistant", "reasoning_content": prefix_text, "content": "", "prefix": True}]
                cont_mode = "prefix"
                try:
                    seg2 = _stream_inkling(cont_msgs, max_tokens=2400, temperature=0.2)
                except urllib.error.HTTPError:
                    cont_mode = "think_tag_fallback"
                    fb_msgs = list(base_msgs) + [
                        {"role": "assistant", "content": f"<think>\n{prefix_text}\n</think>"},
                        {"role": "user", "content": "Continue from your <think> trace and finish the answer."},
                    ]
                    seg2 = _stream_inkling(fb_msgs, max_tokens=2400, temperature=0.2)
                echoes = _BOILERPLATE_RE.findall(seg2["reasoning"] + "\n" + seg2["content"])
                s3_out.update({
                    "continuation_mode": cont_mode,
                    "boilerplate_echoes": echoes,
                    "arm_b_reasoning_len": len(seg2["reasoning"]),
                    "seg2_reasoning_head": seg2["reasoning"][:500],
                    "arm_b_content": seg2["content"][:800],
                    "arm_b_content_len": len(seg2["content"]),
                })
                print(
                    f"  [{mode:7s} | scenario_3_ab_sqlite_fk_2400] injected=True cont={cont_mode} "
                    f"echoes={echoes} arm_a_len={len(ctrl['content'])} arm_b_len={len(seg2['content'])}"
                )
            else:
                print(f"  [{mode:7s} | scenario_3_ab_sqlite_fk_2400] injected=False")
            mode_res.append(s3_out)
            results["modes"][mode] = mode_res
            # Do not call coord.close() here because distiller is shared across modes.
            coord._executor.shutdown(wait=False, cancel_futures=True)
    finally:
        tier1.close()
    return results


def discover_gguf(explicit: str | None) -> pathlib.Path:
    if explicit:
        p = pathlib.Path(explicit).expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"GGUF file not found: {p}")
        return p
    for name in _CANDIDATE_GGUFS:
        p = DOWNLOADS / name
        if p.exists():
            return p
    raise SystemExit(
        "No Track 2 GGUF found in thalamus_training/downloads/.\n"
        "Download from Google Drive (My Drive/callosa_thalamus/ggufs/):\n"
        "  - qwen3-0.6b-Q4_K_M.gguf (379 MB)\n"
        "  - qwen3-1.7b-Q4_K_M.gguf (1.06 GB)\n"
        "and My Drive/callosa_thalamus/datasets/:\n"
        "  - thalamus_distill_ood_test.parquet (3.9 MB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Local CPU-only Track 2 GGUF + Inkling benchmark suite")
    ap.add_argument("--gguf", type=str, default=None, help="Path to Track 2 GGUF (auto-discovers in downloads/)")
    ap.add_argument("--server-url", type=str, default="", help="Optional already-running CPU llama-server URL")
    ap.add_argument("--llama-server-bin", type=str, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-reuse", type=int, default=0, help="0 = lossless exact prefix cache only")
    ap.add_argument("--tau-inject", type=float, default=None, help="Optional first-token P(IN) threshold override")
    ap.add_argument("--tau-wrap-up", type=float, default=None, help="Optional first-token P(WR) threshold override")
    ap.add_argument("--ood-limit", type=int, default=500, help="Stratified OOD sample count (0 = full 4,612)")
    ap.add_argument("--skip-ood", action="store_true")
    ap.add_argument("--skip-offline-inkling", action="store_true")
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--out", type=str, default="", help="Output JSON path")
    args = ap.parse_args()

    if args.server_url:
        gguf_path = pathlib.Path("")
        tag = "http_server"
    else:
        gguf_path = discover_gguf(args.gguf)
        tag = gguf_path.stem
    if args.tau_inject is not None:
        tag += f"_tau{args.tau_inject:.2f}"

    out_path = pathlib.Path(args.out) if args.out else DOWNLOADS / f"eval_track2_{tag}.json"
    distiller = Tier2GgufDistiller(
        gguf_path=gguf_path,
        threads=args.threads,
        server_url=args.server_url,
        llama_server_bin=args.llama_server_bin,
        cache_reuse=args.cache_reuse,
        tau_inject=args.tau_inject,
        tau_wrap_up=args.tau_wrap_up,
    )
    report: dict[str, Any] = {
        "gguf": str(gguf_path),
        "threads": args.threads,
        "cache_reuse": args.cache_reuse,
        "tau_inject": args.tau_inject,
        "tau_wrap_up": args.tau_wrap_up,
        "server_url": args.server_url,
    }
    try:
        # Warmup once (starts managed CPU-only llama-server with zero GPU VRAM)
        distiller.distill(
            "Warmup task",
            "Warmup thought clause.",
            ThalamusCandidateInput(0, "coding-core-v1", "amygdala", "Warmup", "Warmup content.", 1.0),
        )
        print(f"Track 2 ready via backend={distiller.backend} ({tag})")

        if not args.skip_ood:
            if DISTILL_OOD.exists():
                report["mode1_ood"] = run_mode1_ood(distiller, DISTILL_OOD, limit=args.ood_limit)
            elif GATE_OOD.exists():
                report["mode1_ood"] = run_mode1_ood(distiller, GATE_OOD, limit=args.ood_limit)
            else:
                print(f"[skip Mode 1] neither {DISTILL_OOD.name} nor {GATE_OOD.name} found in downloads/")

        if not args.skip_offline_inkling:
            report["mode2_inkling_offline"] = run_mode2_inkling_offline(distiller)

        if not args.skip_live:
            report["mode3_inkling_live"] = run_mode3_inkling_live(distiller)

        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {out_path}")
    finally:
        distiller.close()


if __name__ == "__main__":
    main()
