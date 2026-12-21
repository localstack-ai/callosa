#!/usr/bin/env python3
"""Offline local CPU evaluator for Callosa Neural Thalamus Track 1 (ONNX) & Track 2 (GGUF).

Benchmarks on Ryzen 9 9950X CPU (zero GPU VRAM) without touching callosa/proxy.py
or configs/default.toml.

Modes:
  1. Baseline heuristic summary (no extra deps required):
     .venv/bin/python thalamus_training/eval_offline.py \
       --baseline-only --seeds thalamus_training/seeds.jsonl.gz

  2. Track 1 INT8 ONNX bundle evaluation (requires: onnxruntime, tokenizers):
     .venv/bin/python thalamus_training/eval_offline.py \
       --tier1-bundle thalamus_training/downloads/tier1_small_int8.zip \
       --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet

  3. Track 2 GGUF evaluation (requires: llama-cpp-python OR --llama-cli):
     .venv/bin/python thalamus_training/eval_offline.py \
       --tier2-gguf thalamus_training/downloads/qwen3-0.6b-Q4_K_M.gguf \
       --distill-parquet thalamus_training/downloads/thalamus_distill_ood_test.parquet
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import pathlib
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Any

import numpy as np

ACTION_NAMES = {0: "SKIP_IRRELEVANT", 1: "SKIP_COMPLIANT_OR_REDUNDANT", 2: "INJECT_NOW"}
_BOILERPLATE_RE = re.compile(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE)\s*:|#\d+\b", re.IGNORECASE)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return round(float(np.percentile(arr, q)), 3)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-4)
    z = logits / t
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid_np(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    t = max(float(temp), 1e-4)
    z = np.clip(x / t, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def prf1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    per_class = {}
    f1s = []
    for c in (0, 1, 2):
        res = prf1((y_true == c).astype(int), (y_pred == c).astype(int))
        per_class[ACTION_NAMES[c]] = res
        f1s.append(res["f1"])
    return {"macro_f1": round(sum(f1s) / len(f1s), 4), "per_class": per_class}


def format_track1_input(task_goal: str, clause: str, region: str, title: str, content: str) -> str:
    tg = re.sub(r"\s+", " ", (task_goal or "").strip())[:240]
    th = re.sub(r"\s+", " ", (clause or "").strip())[:450]
    ti = re.sub(r"\s+", " ", (title or "").strip())[:160]
    co = re.sub(r"\s+", " ", (content or "").strip())[:700]
    return f"TASK: {tg} | THINK: {th} [SEP] MEM ({region}): {ti} — {co}"


def load_ood_from_seeds(seeds_path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(seeds_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("split") == "ood_test" and rec.get("record_type") == "trace_scan":
                mem = rec.get("memory", {})
                rows.append({
                    "input_text": format_track1_input(
                        rec.get("task_goal", ""),
                        rec.get("clause", ""),
                        mem.get("region", "neocortex"),
                        mem.get("title", ""),
                        mem.get("content", ""),
                    ),
                    "task_id": rec.get("task_id", ""),
                    "domain_group": rec.get("domain_group", ""),
                    "source_brain": rec.get("source_brain", ""),
                    "heuristic_decision": rec.get("heuristic_decision", ""),
                    "heuristic_ratio": float(rec.get("heuristic_ratio") or 0.0),
                    "example_type": "real_trace",
                    "action_label": None,
                    "loop_risk": None,
                })
    return rows


def load_parquet_rows(parquet_path: pathlib.Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required to read parquet files: .venv/bin/pip install pyarrow") from exc
    table = pq.read_table(parquet_path)
    return table.to_pylist()


def run_baseline_only(seeds_path: pathlib.Path, parquet_path: pathlib.Path | None) -> dict[str, Any]:
    if parquet_path and parquet_path.exists():
        rows = load_parquet_rows(parquet_path)
        src_desc = str(parquet_path)
    else:
        rows = load_ood_from_seeds(seeds_path)
        src_desc = str(seeds_path)

    print(f"=== Heuristic Baseline (MetacognitiveGate) on {src_desc} ===")
    print(f"Total ood_test rows: {len(rows)}")

    by_brain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_dec = collections.Counter()
    by_type = collections.Counter()
    for r in rows:
        by_brain[str(r.get("source_brain") or "unknown")].append(r)
        if r.get("heuristic_decision"):
            by_dec[str(r["heuristic_decision"])] += 1
        by_type[str(r.get("example_type") or "unknown")] += 1

    print(f"Example types: {dict(by_type)}")
    print(f"Heuristic decisions: {dict(by_dec)}")

    report: dict[str, Any] = {
        "source": src_desc,
        "total_rows": len(rows),
        "example_types": dict(by_type),
        "heuristic_decisions": dict(by_dec),
        "slices": {},
    }

    has_labels = any(r.get("action_label") is not None for r in rows)
    for brain_name in sorted(by_brain.keys()):
        brows = by_brain[brain_name]
        b_dec = collections.Counter(str(r.get("heuristic_decision") or "") for r in brows)
        ratios = [float(r.get("heuristic_ratio") or 0.0) for r in brows if r.get("heuristic_ratio") is not None]
        fired_cnt = b_dec.get("fired", 0)
        entry: dict[str, Any] = {
            "count": len(brows),
            "fired": fired_cnt,
            "fire_rate": round(fired_cnt / max(1, len(brows)), 4),
            "decisions": dict(b_dec),
            "ratio_p50": percentile(ratios, 50),
            "ratio_p95": percentile(ratios, 95),
        }
        if has_labels:
            labeled = [r for r in brows if r.get("action_label") is not None and r.get("heuristic_decision")]
            if labeled:
                y_true = np.asarray([1 if int(r["action_label"]) == 2 else 0 for r in labeled])
                y_pred = np.asarray([1 if str(r["heuristic_decision"]) == "fired" else 0 for r in labeled])
                entry["heuristic_inject_prf1"] = prf1(y_true, y_pred)
        report["slices"][brain_name] = entry
        msg = f"  [{brain_name:20s}] n={entry['count']:5d} fired={fired_cnt:4d} ({entry['fire_rate']*100:5.1f}%) ratio p50={entry['ratio_p50']:.3f} p95={entry['ratio_p95']:.3f}"
        if "heuristic_inject_prf1" in entry:
            hp = entry["heuristic_inject_prf1"]
            msg += f" | P={hp['precision']:.3f} R={hp['recall']:.3f} F1={hp['f1']:.3f}"
        print(msg)

    return report


def _extract_bundle(bundle_path: pathlib.Path) -> tuple[pathlib.Path, tempfile.TemporaryDirectory[str] | None]:
    if bundle_path.is_dir():
        return bundle_path, None
    if bundle_path.suffix == ".zip" and bundle_path.exists():
        td = tempfile.TemporaryDirectory(prefix="callosa_t1_")
        with zipfile.ZipFile(bundle_path, "r") as zf:
            zf.extractall(td.name)
        return pathlib.Path(td.name), td
    raise SystemExit(f"Bundle not found or unsupported format: {bundle_path}")


def _load_tokenizer(bundle_dir: pathlib.Path, max_length: int):
    try:
        from tokenizers import Tokenizer
        tok_json = bundle_dir / "tokenizer.json"
        if tok_json.exists():
            tok = Tokenizer.from_file(str(tok_json))
            if hasattr(tok, "enable_truncation"):
                tok.enable_truncation(max_length=max_length)
                tok.enable_padding(length=None)
                runner = tok
                backend = "tokenizers.Tokenizer"
            else:
                from tokenizers import Truncation
                tok.truncation = Truncation(max_length=max_length, strategy="longest_first", direction="right")
                tok.padding = None
                runner = tok.compile()
                backend = "tokenizers.CompiledTokenizer"
            def encode_fn(text: str) -> tuple[np.ndarray, np.ndarray]:
                enc = runner.encode(text)
                ids = np.asarray([enc.ids], dtype=np.int64)
                mask = np.asarray([enc.attention_mask], dtype=np.int64)
                return ids, mask
            return encode_fn, backend
    except ImportError:
        pass
    try:
        cfg_path = bundle_dir / "thalamus_config.json"
        hf_id = ""
        if cfg_path.exists():
            hf_id = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("hf_id", ""))
        if "deberta" in hf_id.lower() or (bundle_dir / "spm.model").exists():
            from transformers import DebertaV2Tokenizer
            tok = DebertaV2Tokenizer.from_pretrained(str(bundle_dir))
            backend = "transformers.DebertaV2Tokenizer"
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(bundle_dir))
            backend = "transformers.AutoTokenizer"
        def encode_fn(text: str) -> tuple[np.ndarray, np.ndarray]:
            enc = tok(text, truncation=True, max_length=max_length, return_tensors="np")
            return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)
        return encode_fn, backend
    except ImportError as exc:
        raise SystemExit(
            "Missing tokenizer library. Install with:\n"
            "  .venv/bin/pip install onnxruntime tokenizers\n"
            "(or add transformers for DeBERTa SentencePiece fallback)"
        ) from exc


def run_tier1_eval(
    bundle_path: pathlib.Path,
    parquet_path: pathlib.Path | None,
    seeds_path: pathlib.Path,
    threads: int,
    max_samples: int,
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "onnxruntime is not installed in this environment. Install with:\n"
            "  .venv/bin/pip install onnxruntime tokenizers"
        ) from exc

    bundle_dir, td = _extract_bundle(bundle_path)
    try:
        cfg_path = bundle_dir / "thalamus_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        max_length = int(cfg.get("max_length", 384))
        action_temp = float(cfg.get("action_temperature", 1.0))
        loop_temp = float(cfg.get("loop_temperature", 1.0))
        tau_inject = float(cfg.get("tau_inject", 0.5))
        tau_loop = float(cfg.get("tau_loop", 0.5))

        encode_fn, tok_backend = _load_tokenizer(bundle_dir, max_length=max_length)
        model_path = bundle_dir / "model.onnx"
        if not model_path.exists():
            raise SystemExit(f"model.onnx missing inside {bundle_dir}")
        model_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        in_names = {i.name for i in sess.get_inputs()}

        if parquet_path and parquet_path.exists():
            rows = load_parquet_rows(parquet_path)
            src_desc = str(parquet_path)
        else:
            rows = load_ood_from_seeds(seeds_path)
            src_desc = str(seeds_path)
        if max_samples > 0:
            rows = rows[:max_samples]

        # Warmup (10 iterations)
        for r in rows[: min(10, len(rows))]:
            ids, mask = encode_fn(str(r.get("input_text", "")))
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in in_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            sess.run(None, feeds)

        latencies_ms: list[float] = []
        action_probs_list: list[np.ndarray] = []
        loop_probs_list: list[float] = []
        pred_action_list: list[int] = []
        pred_loop_list: list[int] = []

        for r in rows:
            t0 = time.perf_counter()
            ids, mask = encode_fn(str(r.get("input_text", "")))
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in in_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            outs = sess.run(None, feeds)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            a_logits = np.asarray(outs[0])[0]
            l_logit = float(np.asarray(outs[1]).reshape(-1)[0])
            a_prob = softmax_np(a_logits, action_temp)
            l_prob = float(sigmoid_np(np.asarray([l_logit]), loop_temp)[0])

            pred_a = 2 if a_prob[2] >= tau_inject else int(np.argmax(a_prob[:2]))
            pred_l = 1 if l_prob >= tau_loop else 0
            action_probs_list.append(a_prob)
            loop_probs_list.append(l_prob)
            pred_action_list.append(pred_a)
            pred_loop_list.append(pred_l)

        rss_mb = peak_rss_mb()
        pred_action = np.asarray(pred_action_list, dtype=int)
        pred_loop = np.asarray(pred_loop_list, dtype=int)

        report: dict[str, Any] = {
            "bundle": str(bundle_path),
            "model_size_mb": model_mb,
            "tokenizer_backend": tok_backend,
            "threads": threads,
            "provider": sess.get_providers(),
            "source": src_desc,
            "n_samples": len(rows),
            "config": {
                "max_length": max_length,
                "action_temperature": action_temp,
                "loop_temperature": loop_temp,
                "tau_inject": tau_inject,
                "tau_loop": tau_loop,
            },
            "latency_ms": {
                "p50": percentile(latencies_ms, 50),
                "p95": percentile(latencies_ms, 95),
                "p99": percentile(latencies_ms, 99),
                "mean": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
            },
            "peak_rss_mb": rss_mb,
            "pred_action_dist": {ACTION_NAMES[k]: int(np.sum(pred_action == k)) for k in (0, 1, 2)},
            "pred_loop_rate": round(float(np.mean(pred_loop)) if len(pred_loop) else 0.0, 4),
        }

        has_action = all(r.get("action_label") is not None for r in rows) and len(rows) > 0
        if has_action:
            y_action = np.asarray([int(r["action_label"]) for r in rows], dtype=int)
            report["action_metrics"] = macro_f1_3class(y_action, pred_action)
            report["inject_binary"] = prf1((y_action == 2).astype(int), (pred_action == 2).astype(int))

            # Homonym false-positive rate
            hom_idx = [i for i, r in enumerate(rows) if r.get("example_type") == "homonym_hard_neg"]
            if hom_idx:
                report["homonym_fp_rate"] = round(float(np.mean(pred_action[hom_idx] == 2)), 4)

            # Polarity minimal-pair accuracy (label==1 should NOT inject)
            pol_idx = [i for i, r in enumerate(rows) if r.get("example_type") == "polarity_minimal_pair"]
            if pol_idx:
                report["polarity_skip_acc"] = round(float(np.mean(pred_action[pol_idx] != 2)), 4)
                report["polarity_exact_cls1_acc"] = round(float(np.mean(pred_action[pol_idx] == 1)), 4)

            # Loop-risk F1
            if all(r.get("loop_risk") is not None for r in rows):
                y_loop = np.asarray([int(r["loop_risk"]) for r in rows], dtype=int)
                report["loop_metrics"] = prf1(y_loop, pred_loop)

            # Slice by source_brain (coding-core-v1 vs domain_warm_brain) + heuristic comparison
            slices = {}
            for brain in ("coding-core-v1", "domain_warm_brain"):
                b_idx = [i for i, r in enumerate(rows) if str(r.get("source_brain") or "") == brain]
                if not b_idx:
                    continue
                b_true = (y_action[b_idx] == 2).astype(int)
                b_pred = (pred_action[b_idx] == 2).astype(int)
                entry = {
                    "n": len(b_idx),
                    "tier1_inject": prf1(b_true, b_pred),
                    "tier1_macro_f1": macro_f1_3class(y_action[b_idx], pred_action[b_idx])["macro_f1"],
                }
                h_idx = [i for i in b_idx if rows[i].get("heuristic_decision")]
                if h_idx:
                    h_true = (y_action[h_idx] == 2).astype(int)
                    h_pred = np.asarray([1 if str(rows[i]["heuristic_decision"]) == "fired" else 0 for i in h_idx])
                    entry["heuristic_inject"] = prf1(h_true, h_pred)
                slices[brain] = entry
            report["slices"] = slices

        print(f"=== Tier 1 INT8 ONNX Eval: {bundle_path.name} ({model_mb} MB) ===")
        print(
            f"  CPU ({threads}t) latency: p50={report['latency_ms']['p50']} ms | "
            f"p95={report['latency_ms']['p95']} ms | p99={report['latency_ms']['p99']} ms | "
            f"peak RSS={rss_mb} MB"
        )
        print(f"  Pred dist: {report['pred_action_dist']} | loop_rate={report['pred_loop_rate']:.3f}")
        if "action_metrics" in report:
            print(
                f"  OOD Macro F1: {report['action_metrics']['macro_f1']:.4f} | "
                f"INJECT_NOW P={report['inject_binary']['precision']:.4f} "
                f"R={report['inject_binary']['recall']:.4f} F1={report['inject_binary']['f1']:.4f}"
            )
            if "homonym_fp_rate" in report:
                print(f"  Homonym FP rate: {report['homonym_fp_rate']*100:.2f}%")
            if "polarity_skip_acc" in report:
                print(
                    f"  Polarity minimal-pair skip acc: {report['polarity_skip_acc']*100:.2f}% "
                    f"(exact cls1: {report['polarity_exact_cls1_acc']*100:.2f}%)"
                )
            if "loop_metrics" in report:
                print(f"  Loop-risk F1: {report['loop_metrics']['f1']:.4f}")
            for brain, s in report.get("slices", {}).items():
                line = f"  [{brain}] n={s['n']} T1 F1={s['tier1_inject']['f1']:.3f} (P={s['tier1_inject']['precision']:.3f}, R={s['tier1_inject']['recall']:.3f})"
                if "heuristic_inject" in s:
                    h = s["heuristic_inject"]
                    line += f" vs Heuristic F1={h['f1']:.3f} (P={h['precision']:.3f}, R={h['recall']:.3f})"
                print(line)
        return report
    finally:
        if td is not None:
            td.cleanup()


def _parse_tier2_decision(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("INJECT:"):
        return "INJECT"
    if t.startswith("WRAP_UP:"):
        return "WRAP_UP"
    if t.upper().startswith("SKIP"):
        return "SKIP"
    return "OTHER"


def run_tier2_eval(
    gguf_path: pathlib.Path,
    distill_parquet: pathlib.Path,
    threads: int,
    max_samples: int,
    llama_cli: str | None,
) -> dict[str, Any]:
    rows = load_parquet_rows(distill_parquet)
    if max_samples > 0:
        rows = rows[:max_samples]

    generate_fn = None
    backend = ""
    if llama_cli:
        cli_bin = shutil.which(llama_cli) or llama_cli
        backend = f"llama-cli:{cli_bin}"

        def generate_fn(prompt: str) -> tuple[str, int, float]:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    cli_bin,
                    "-m", str(gguf_path),
                    "-t", str(threads),
                    "-ngl", "0",
                    "-n", "48",
                    "--temp", "0",
                    "-p", prompt,
                    "--no-display-prompt",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            out = (proc.stdout or "").strip()
            toks = len(out.split())
            return out, toks, ms
    else:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise SystemExit(
                "Neither --llama-cli nor llama-cpp-python is available. Install llama-cpp-python "
                "or pass --llama-cli /path/to/llama-cli."
            ) from exc
        llm = Llama(model_path=str(gguf_path), n_ctx=1024, n_threads=threads, n_gpu_layers=0, verbose=False)
        backend = "llama_cpp"

        def generate_fn(prompt: str) -> tuple[str, int, float]:
            t0 = time.perf_counter()
            resp = llm(prompt, max_tokens=48, temperature=0.0, stop=["\n", "<|im_end|>"])
            ms = (time.perf_counter() - t0) * 1000.0
            text = resp["choices"][0]["text"].strip()
            toks = int(resp.get("usage", {}).get("completion_tokens", len(text.split())))
            return text, toks, ms

    skip_lat: list[float] = []
    fire_lat: list[float] = []
    out_toks: list[int] = []
    y_true_dec: list[str] = []
    y_pred_dec: list[str] = []
    single_tok_skips = 0
    total_skips = 0
    boilerplate_leaks = 0
    total_injects = 0

    for r in rows:
        prompt = str(r["prompt"])
        gold_target = str(r["target"])
        gold_dec = _parse_tier2_decision(gold_target)
        pred_text, n_toks, ms = generate_fn(prompt)
        pred_dec = _parse_tier2_decision(pred_text)

        y_true_dec.append(gold_dec)
        y_pred_dec.append(pred_dec)
        out_toks.append(n_toks)
        if pred_dec == "SKIP":
            skip_lat.append(ms)
            total_skips += 1
            if n_toks <= 2 and pred_text.strip().upper() == "SKIP":
                single_tok_skips += 1
        elif pred_dec == "INJECT":
            fire_lat.append(ms)
            total_injects += 1
            if _BOILERPLATE_RE.search(pred_text):
                boilerplate_leaks += 1
        else:
            fire_lat.append(ms)

    f1s = {}
    for cls in ("SKIP", "INJECT", "WRAP_UP"):
        yt = np.asarray([1 if x == cls else 0 for x in y_true_dec])
        yp = np.asarray([1 if x == cls else 0 for x in y_pred_dec])
        f1s[cls] = prf1(yt, yp)

    report = {
        "gguf": str(gguf_path),
        "backend": backend,
        "threads": threads,
        "n_samples": len(rows),
        "peak_rss_mb": peak_rss_mb(),
        "skip_latency_ms": {"p50": percentile(skip_lat, 50), "p95": percentile(skip_lat, 95)},
        "fire_latency_ms": {"p50": percentile(fire_lat, 50), "p95": percentile(fire_lat, 95)},
        "output_tokens": {"mean": round(float(np.mean(out_toks)), 2) if out_toks else 0.0, "p95": percentile([float(x) for x in out_toks], 95)},
        "single_token_skip_rate": round(single_tok_skips / max(1, total_skips), 4),
        "boilerplate_leak_rate": round(boilerplate_leaks / max(1, total_injects), 4),
        "decision_metrics": f1s,
        "macro_f1": round(sum(v["f1"] for v in f1s.values()) / 3.0, 4),
    }
    print(f"=== Tier 2 GGUF Eval: {gguf_path.name} ({backend}) ===")
    print(f"  SKIP latency: p50={report['skip_latency_ms']['p50']} ms | p95={report['skip_latency_ms']['p95']} ms | 1-tok SKIP rate={report['single_token_skip_rate']*100:.1f}%")
    print(f"  FIRE latency: p50={report['fire_latency_ms']['p50']} ms | p95={report['fire_latency_ms']['p95']} ms | peak RSS={report['peak_rss_mb']} MB")
    print(f"  Decision Macro F1: {report['macro_f1']:.4f} | boilerplate leak={report['boilerplate_leak_rate']*100:.2f}%")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline CPU evaluator for Callosa Neural Thalamus")
    ap.add_argument("--baseline-only", action="store_true", help="Print heuristic MetacognitiveGate baseline only")
    ap.add_argument("--seeds", type=pathlib.Path, default=pathlib.Path("thalamus_training/seeds.jsonl.gz"))
    ap.add_argument("--parquet", type=pathlib.Path, default=None, help="Track 1 ood_test parquet")
    ap.add_argument("--tier1-bundle", type=pathlib.Path, default=None, help="Path to tier1_*_int8.zip or extracted dir")
    ap.add_argument("--tier2-gguf", type=pathlib.Path, default=None, help="Path to Tier 2 GGUF file")
    ap.add_argument("--distill-parquet", type=pathlib.Path, default=None, help="Track 2 ood_test parquet")
    ap.add_argument("--llama-cli", type=str, default=None, help="Optional llama-cli binary path for Tier 2")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for ONNX (default 4)")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick smoke evals (0 = all)")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Optional path to save JSON report")
    args = ap.parse_args()

    result: dict[str, Any] = {}
    if args.tier1_bundle:
        result = run_tier1_eval(args.tier1_bundle, args.parquet, args.seeds, args.threads, args.max_samples)
    elif args.tier2_gguf:
        if not args.distill_parquet:
            raise SystemExit("--distill-parquet is required with --tier2-gguf")
        result = run_tier2_eval(args.tier2_gguf, args.distill_parquet, max(args.threads, 8), args.max_samples, args.llama_cli)
    else:
        result = run_baseline_only(args.seeds, args.parquet)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out_json}")


if __name__ == "__main__":
    main()
