"""Controlled root-cause & first-token calibration diagnostic for Track 2 GGUFs.

Tests:
  1. Exact JSON shape of `llama-server` `/completion` `completion_probabilities[0]`
  2. `--cache-reuse 32` vs exact prefix caching only (`cache_reuse=0`)
  3. `Q4_K_M` vs `Q8_0` quantization for both `qwen3-1.7b` and `qwen3-0.6b`
  4. Offline threshold sweep on first-token `P(INJECT)` (zero extra runtime tokens!)

Strictly CPU-only (`HIP_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `-dev none -ngl 0`).
"""
from __future__ import annotations

import atexit
import gzip
import json
import math
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from integration.neural_thalamus import format_tier2_prompt, parse_tier2_output

DOWNLOADS = REPO_ROOT / "thalamus_training" / "downloads"
SEEDS_PATH = REPO_ROOT / "thalamus_training" / "seeds.jsonl.gz"
GATE_OOD = DOWNLOADS / "thalamus_gate_ood_test.parquet"
LLAMA_SERVER_BIN = os.environ.get("CALLOSA_LLAMA_SERVER_BIN") or shutil.which("llama-server") or "llama-server"
OUT_JSON = DOWNLOADS / "diag_t2_quant_cache.json"
TAUS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.50)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(url: str, proc: subprocess.Popen[bytes], timeout_s: float = 40.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"Health check timed out for {url}")


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def _extract_first_tok_probs(cp_list: list[dict[str, Any]]) -> tuple[float, float, float, list[tuple[str, float]]]:
    if not cp_list:
        return 0.0, 0.0, 0.0, []
    first = cp_list[0]
    entries = first.get("top_logprobs") or first.get("top_probs") or first.get("probs") or []
    p_skip = p_inj = p_wrap = 0.0
    top_dbg: list[tuple[str, float]] = []
    for e in entries:
        tok = str(e.get("token") if "token" in e else e.get("tok_str", ""))
        if "prob" in e:
            prob = float(e["prob"])
        elif "logprob" in e:
            prob = float(math.exp(max(-50.0, float(e["logprob"]))))
        else:
            prob = 0.0
        top_dbg.append((tok, round(prob, 4)))
        u = tok.strip().upper()
        # Qwen3 BPE exact first tokens for SKIP / INJECT: / WRAP_UP: (verified via raw schema dump).
        if tok == "SKIP" or u == "SKIP":
            p_skip += prob
        elif tok == "IN" or u in ("IN", "INJECT", "INJ", "INJE", "INJECT:"):
            p_inj += prob
        elif tok == "WR" or u in ("WR", "WRAP", "WRAP_"):
            p_wrap += prob
    return p_skip, p_inj, p_wrap, top_dbg[:6]


def run_cell(label: str, gguf: pathlib.Path, cache_reuse: int, sub: pd.DataFrame, print_schema: bool = False) -> dict[str, Any]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [
        LLAMA_SERVER_BIN,
        "-m", str(gguf),
        "-dev", "none",
        "-ngl", "0",
        "-t", "8",
        "-tb", "8",
        "-c", "2048",
        "-np", "1",
        "--no-webui",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if cache_reuse > 0:
        cmd.extend(["--cache-reuse", str(cache_reuse)])
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _cleanup() -> None:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()

    atexit.register(_cleanup)
    try:
        _wait_health(url, proc)
        y_inj = (sub["action_label"].to_numpy() == 2).astype(int)
        hom_mask = (sub["example_type"] == "homonym_hard_neg").to_numpy()
        greedy_pred = np.zeros(len(sub), dtype=int)
        p_inj_arr = np.zeros(len(sub), dtype=float)
        p_skip_arr = np.zeros(len(sub), dtype=float)
        p_wrap_arr = np.zeros(len(sub), dtype=float)
        lats: list[float] = []
        cache_ns: list[int] = []
        first_schema: dict[str, Any] | None = None
        seen_first_toks: dict[str, int] = {}
        dec_counts: dict[str, int] = {}

        # 1-prompt schema warmup
        def _req(prompt: str, n_predict: int = 16) -> tuple[dict[str, Any], float]:
            payload = {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0.0,
                "cache_prompt": True,
                "n_probs": 10,
                "stop": ["<|im_end|>", "\n\n"],
            }
            req = urllib.request.Request(
                f"{url}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data, (time.perf_counter() - t0) * 1000.0

        for i, row in sub.iterrows():
            prompt = format_tier2_prompt(
                str(row["task_goal"]),
                str(row["clause"]),
                str(row["mem_region"]),
                str(row["mem_title"]),
                str(row["mem_content"]),
            )
            data, ms = _req(prompt, n_predict=1)
            cp0_tok = str(((data.get("completion_probabilities") or [{}])[0] or {}).get("token") or "")
            if cp0_tok == "IN":
                dec = "INJECT"
            elif cp0_tok == "WR":
                dec = "WRAP_UP"
            elif cp0_tok == "SKIP":
                dec = "SKIP"
            else:
                dec = f"OTHER({cp0_tok})"
            dec_counts[dec] = dec_counts.get(dec, 0) + 1
            greedy_pred[i] = 1 if dec == "INJECT" else 0
            ps, pi, pw, top_dbg = _extract_first_tok_probs(data.get("completion_probabilities") or [])
            for tok, _ in top_dbg:
                seen_first_toks[tok] = seen_first_toks.get(tok, 0) + 1
            p_skip_arr[i] = ps
            p_inj_arr[i] = pi
            p_wrap_arr[i] = pw
            lats.append(ms)
            timings = data.get("timings") or {}
            cache_ns.append(int(timings.get("cache_n") or 0))

        greedy = _prf(y_inj, greedy_pred)
        greedy_hom = round(float(greedy_pred[hom_mask].mean() * 100.0), 2)
        sweep: dict[str, Any] = {}
        for tau in TAUS:
            pr = (p_inj_arr >= tau).astype(int)
            st = _prf(y_inj, pr)
            st["hom_fp_pct"] = round(float(pr[hom_mask].mean() * 100.0), 2)
            sweep[f"{tau:.2f}"] = st

        best_tau = max(sweep.items(), key=lambda kv: (kv[1]["f1"], -kv[1]["hom_fp_pct"]))
        print(f"\n[{label}] cache_reuse={cache_reuse} decs={dec_counts}")
        print(
            f"  Greedy: P={greedy['p']:.3f} R={greedy['r']:.3f} F1={greedy['f1']:.3f} "
            f"(TP={greedy['tp']} FP={greedy['fp']} FN={greedy['fn']}) hom_fp={greedy_hom:.1f}% "
            f"| p50={np.percentile(lats, 50):.1f}ms avg_cache_n={np.mean(cache_ns):.1f}"
        )
        print(
            f"  p_inj quantiles: p50={np.percentile(p_inj_arr, 50):.3f} "
            f"p75={np.percentile(p_inj_arr, 75):.3f} p90={np.percentile(p_inj_arr, 90):.3f} max={p_inj_arr.max():.3f}"
        )
        print(f"  top seen first tokens: {sorted(seen_first_toks.items(), key=lambda kv: -kv[1])[:12]}")
        for tk, sv in sweep.items():
            print(f"    tau={tk}: P={sv['p']:.3f} R={sv['r']:.3f} F1={sv['f1']:.3f} (TP={sv['tp']} FP={sv['fp']} FN={sv['fn']}) hom_fp={sv['hom_fp_pct']:.1f}%")

        return {
            "label": label,
            "gguf": str(gguf.name),
            "cache_reuse": cache_reuse,
            "dec_counts": dec_counts,
            "greedy": greedy,
            "greedy_hom_fp_pct": greedy_hom,
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "avg_cache_n": round(float(np.mean(cache_ns)), 1),
            "p_inj_quantiles": {
                "p50": round(float(np.percentile(p_inj_arr, 50)), 4),
                "p75": round(float(np.percentile(p_inj_arr, 75)), 4),
                "p90": round(float(np.percentile(p_inj_arr, 90)), 4),
                "max": round(float(p_inj_arr.max()), 4),
            },
            "top_seen_first_tokens": sorted(seen_first_toks.items(), key=lambda kv: -kv[1])[:16],
            "tau_sweep": sweep,
            "best_tau": {"tau": best_tau[0], **best_tau[1]},
            "first_schema": first_schema if print_schema else None,
        }
    finally:
        _cleanup()


def main() -> None:
    df = pd.read_parquet(GATE_OOD)
    inkling_clauses: set[tuple[str, str]] = set()
    with gzip.open(SEEDS_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rn = str(r.get("run_name") or r.get("source_run") or "")
            if "inkling" in rn.lower() and r.get("split") == "ood_test":
                inkling_clauses.add((str(r.get("task_id") or ""), str(r.get("clause") or "")))
    sub = df[df.apply(lambda row: (str(row["task_id"]), str(row["clause"])) in inkling_clauses, axis=1)].copy().reset_index(drop=True)
    print(f"Loaded {len(sub)} labeled Inkling OOD rows (pos={(sub['action_label']==2).sum()}, hom={(sub['example_type']=='homonym_hard_neg').sum()})")

    cells = [
        ("1.7b-Q8_0_nocache", DOWNLOADS / "qwen3-1.7b-Q8_0.gguf", 0, False),
        ("1.7b-Q4_K_M_nocache", DOWNLOADS / "qwen3-1.7b-Q4_K_M.gguf", 0, False),
        ("0.6b-Q8_0_nocache", DOWNLOADS / "qwen3-0.6b-Q8_0.gguf", 0, False),
        ("0.6b-Q4_K_M_nocache", DOWNLOADS / "qwen3-0.6b-Q4_K_M.gguf", 0, False),
    ]
    results = []
    for label, path, cr, pschema in cells:
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        results.append(run_cell(label, path, cr, sub, print_schema=pschema))

    OUT_JSON.write_text(json.dumps({"n_rows": len(sub), "cells": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
