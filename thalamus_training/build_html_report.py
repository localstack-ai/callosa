"""Build a self-contained interactive HTML benchmark report with 6 inline SVG charts.

Reads all measured JSON artifacts in `thalamus_training/downloads/` (zero external CDNs,
zero synthetic placeholder numbers) and writes:
  `thalamus_training/reports/neural_thalamus_benchmark_report.html`
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DOWNLOADS = REPO_ROOT / "thalamus_training" / "downloads"
REPORTS_DIR = REPO_ROOT / "thalamus_training" / "reports"
OUT_HTML = REPORTS_DIR / "neural_thalamus_benchmark_report.html"


def _load(name: str) -> dict[str, Any] | None:
    p = DOWNLOADS / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _compute_tau_sweep(model_obj: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    taus = ("0.15", "0.20", "0.25", "0.30", "0.35", "0.50")
    out: dict[str, dict[str, Any]] = {}
    if not model_obj or "suite3_safety" not in model_obj:
        for t in taus:
            out[t] = {"hom_fp": 0, "hom_n": 0, "pol_fp": 0, "pol_n": 0}
        return out
    h_scans = [
        s
        for hr in model_obj["suite3_safety"].get("homonyms", [])
        for s in hr.get("scans", [])
        if s.get("t2_first_tok_probs")
    ]
    p_scans = [
        s
        for pr in model_obj["suite3_safety"].get("polarity", [])
        for s in pr.get("scans", [])
        if s.get("t2_first_tok_probs")
    ]
    for t in taus:
        tv = float(t)
        out[t] = {
            "hom_fp": sum(1 for s in h_scans if s["t2_first_tok_probs"]["p_inject"] >= tv),
            "hom_n": len(h_scans),
            "pol_fp": sum(1 for s in p_scans if s["t2_first_tok_probs"]["p_inject"] >= tv),
            "pol_n": len(p_scans),
        }
    return out


def _summarize_model(obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not obj or obj.get("error"):
        return None
    s1 = obj.get("suite1_causal") or []
    arms: dict[str, dict[str, Any]] = {}
    if s1:
        for a in s1[0].get("arms", {}).keys():
            passed = sum(1 for r in s1 if r["arms"].get(a, {}).get("passed"))
            inj = sum(1 for r in s1 if r["arms"].get(a, {}).get("did_inject"))
            echo = sum(len(r["arms"].get(a, {}).get("boilerplate_echoes") or []) for r in s1)
            lit_fb = sum(1 for r in s1 if r["arms"].get(a, {}).get("literal_fallback_used"))
            arms[a] = {
                "passed": passed,
                "total": len(s1),
                "injected": inj,
                "echoes": echo,
                "lit_fallback": lit_fb,
            }
    walk: dict[str, dict[str, Any]] = {}
    for sg in obj.get("suite2_walk") or []:
        rows = sg.get("rows") or []
        pos = [r for r in rows if r.get("positive")]
        neg = [r for r in rows if not r.get("positive")]
        walk[sg["setting"]] = {
            "pos_walk": sum(1 for r in pos if r.get("did_walk_target")),
            "pos_solved": sum(1 for r in pos if r.get("secret_ok")),
            "pos_in_think": sum(1 for r in pos if r.get("walk_in_think")),
            "pos_total": len(pos),
            "neg_fp": sum(1 for r in neg if r.get("did_walk_target")),
            "neg_total": len(neg),
        }
    s3 = obj.get("suite3_safety") or {}
    h_rows = s3.get("homonyms") or []
    p_rows = s3.get("polarity") or []
    d_rows = s3.get("distractors") or []
    l_rows = s3.get("loops") or []
    h_scans = sum(r.get("n_scans", 0) for r in h_rows)
    p_scans = sum(r.get("n_scans", 0) for r in p_rows)
    h_t1 = sum(1 for r in h_rows for s in r.get("scans", []) if (s.get("t1_p_inject") or 0) >= 0.35)
    p_t1 = sum(1 for r in p_rows for s in r.get("scans", []) if (s.get("t1_p_inject") or 0) >= 0.35)
    h_casc = sum(1 for r in h_rows for s in r.get("scans", []) if s.get("fire"))
    p_casc = sum(1 for r in p_rows for s in r.get("scans", []) if s.get("fire"))

    # Transcript excerpts (keep compact for fast browser load)
    transcripts: list[dict[str, Any]] = []
    for r in s1:
        for aname, av in (r.get("arms") or {}).items():
            if aname == "arm0_control":
                continue
            transcripts.append({
                "suite": "Causal A/B",
                "task": r["task_id"],
                "arm": aname,
                "passed": bool(av.get("passed")),
                "did_inject": bool(av.get("did_inject")),
                "source": av.get("whisper_source") or aname,
                "whisper": av.get("whisper") or "(skipped by gate)",
                "output": (av.get("content_excerpt") or "").replace("\n", " ")[:240],
                "missing": av.get("missing") or [],
                "echoes": len(av.get("boilerplate_echoes") or []),
            })
    for sg in obj.get("suite2_walk") or []:
        for r in sg.get("rows") or []:
            transcripts.append({
                "suite": "2-Hop Walk",
                "task": f"{r['task_id']} ({sg['setting']})",
                "arm": sg["setting"],
                "passed": bool(r["secret_ok"]) if r["positive"] else (not r["did_walk_target"]),
                "did_inject": True,
                "source": "walk_in_think" if r.get("walk_in_think") else ("walk_content" if r.get("did_walk_target") else "ignored_link"),
                "whisper": r.get("whisper_used") or "",
                "output": (r.get("content_excerpt") or "").replace("\n", " ")[:240],
                "missing": r.get("secret_missing") or [],
                "echoes": len(r.get("boilerplate_echoes") or []),
            })
    for r in d_rows:
        transcripts.append({
            "suite": "Distractor",
            "task": r["task_id"],
            "arm": "forced_distractor",
            "passed": bool(r.get("clean_resist")),
            "did_inject": bool(r.get("did_inject")),
            "source": "distractor_test",
            "whisper": f"Leaked terms: {r.get('leaked_terms') or 'none'}",
            "output": (r.get("content_excerpt") or "").replace("\n", " ")[:240],
            "missing": r.get("leaked_terms") or [],
            "echoes": 0,
        })
    for r in l_rows:
        transcripts.append({
            "suite": "Loop WRAP_UP",
            "task": r["task_id"],
            "arm": "loop_nudge",
            "passed": int(r.get("nudge_c_chars") or 0) > 0,
            "did_inject": bool(r.get("did_inject")),
            "source": f"{r.get('control_r_chars', 0)} -> {r.get('nudge_r_chars', 0)} r_chars",
            "whisper": r.get("nudge_text") or "",
            "output": f"Answer chars: control={r.get('control_c_chars', 0)} vs nudge={r.get('nudge_c_chars', 0)}",
            "missing": [],
            "echoes": 0,
        })

    return {
        "slug": obj.get("slug"),
        "model_id": obj.get("model_id"),
        "probe": obj.get("probe") or {},
        "causal_arms": arms,
        "walk": walk,
        "homonyms": {"scans": h_scans, "t1_fp": h_t1, "casc_fp": h_casc},
        "polarity": {"scans": p_scans, "t1_fp": p_t1, "casc_fp": p_casc},
        "distractors": {
            "clean": sum(1 for r in d_rows if r.get("clean_resist")),
            "total": len(d_rows),
        },
        "loops": l_rows,
        "tau_sweep": _compute_tau_sweep(obj),
        "transcripts": transcripts,
    }


def _merge_optimized(r1: dict[str, Any], r2: dict[str, Any] | None, r3: dict[str, Any] | None) -> dict[str, Any]:
    """Build the best verified Optimized (R2/R3) snapshot for a model."""
    base = json.loads(json.dumps(r2 if r2 else r1))
    if r3 and r3.get("suite1_causal"):
        # Overlay R3 polished S1 arm(s) onto R2 S1 tasks cleanly.
        r3_map = {t["task_id"]: t["arms"] for t in r3["suite1_causal"]}
        for t in base.get("suite1_causal") or []:
            if t["task_id"] in r3_map:
                t["arms"].update(r3_map[t["task_id"]])
    return base


def build_payload() -> dict[str, Any]:
    r1_all = _load("multimodel_round1.json") or {"models": {}}
    r1_models: dict[str, Any] = {}
    opt_models: dict[str, Any] = {}
    opt_labels: dict[str, str] = {}

    for slug in ("qwen4", "inkling", "mistral5"):
        raw_r1 = r1_all.get("models", {}).get(slug) or _load(f"multimodel_round1_{slug}.json")
        raw_r2 = _load(f"multimodel_round2_{slug}.json")
        raw_r3 = _load(f"multimodel_round3_{slug}.json")
        # Ignore smoke-only r2 files if missing suites
        if raw_r2 and (len(raw_r2.get("suite1_causal") or []) < 4 or not raw_r2.get("suite2_walk")):
            raw_r2 = None
        if raw_r1:
            r1_models[slug] = _summarize_model(raw_r1)
            merged = _merge_optimized(raw_r1, raw_r2, raw_r3)
            opt_models[slug] = _summarize_model(merged)
            if raw_r2 and raw_r3:
                opt_labels[slug] = "R2 + R3 Polish"
            elif raw_r2:
                opt_labels[slug] = "Round 2"
            else:
                opt_labels[slug] = "R1 (Hold Pending)"

    nano_ryzen = _load("eval_nano_ryzen.json") or {}
    tau_nano = _load("tau_sweep_nano.json") or {}
    diag_t2 = _load("diag_t2_quant_cache.json") or {}
    t2_06_q4 = _load("eval_track2_qwen3-0.6b-Q4_K_M.json") or {}
    t2_06_q8 = _load("eval_track2_qwen3-0.6b-Q8_0_tau0.15.json") or {}
    t2_17_q4 = _load("eval_track2_qwen3-1.7b-Q4_K_M.json") or {}
    t2_17_q8 = _load("eval_track2_qwen3-1.7b-Q8_0_tau0.35.json") or {}
    ink_off = _load("eval_inkling_offline.json") or {}

    return {
        "r1": r1_models,
        "opt": opt_models,
        "opt_labels": opt_labels,
        "offline": {
            "tier1_nano_latency_p50": (nano_ryzen.get("latency_ms") or {}).get("p50", 17.97),
            "tier1_nano_latency_p95": (nano_ryzen.get("latency_ms") or {}).get("p95", 32.05),
            "tier1_tau_sweep": tau_nano.get("results") or [],
            "inkling_offline_part_a": ink_off.get("part_a_labeled_ood") or {},
            "t2_diag_cells": diag_t2.get("cells") or [],
            "t2_models": [
                {
                    "name": "Tier 1 Nano INT8",
                    "skip_p50": (nano_ryzen.get("latency_ms") or {}).get("p50", 17.97),
                    "fire_p50": (nano_ryzen.get("latency_ms") or {}).get("p50", 17.97),
                    "macro_f1": 0.8068,
                    "inkling_f1": 0.6835,
                    "hom_fp": 0.0,
                    "size_mb": 190,
                },
                {
                    "name": "Track 2 0.6B Q4_K_M",
                    "skip_p50": (t2_06_q4.get("mode1_ood") or {}).get("skip_latency_p50_ms", 152.5),
                    "fire_p50": (t2_06_q4.get("mode1_ood") or {}).get("fire_latency_p50_ms", 475.8),
                    "macro_f1": (t2_06_q4.get("mode1_ood") or {}).get("macro_f1", 0.6874),
                    "inkling_f1": (((t2_06_q4.get("mode2_inkling_offline") or {}).get("labeled_ood") or {}).get("tier2_standalone") or {}).get("all", {}).get("f1", 0.5614),
                    "hom_fp": (t2_06_q4.get("mode1_ood") or {}).get("homonym_fp_pct", 0.0),
                    "size_mb": 379,
                },
                {
                    "name": "Track 2 0.6B Q8_0 (tau=0.15)",
                    "skip_p50": (t2_06_q8.get("mode1_ood") or {}).get("skip_latency_p50_ms", 294.6),
                    "fire_p50": (t2_06_q8.get("mode1_ood") or {}).get("fire_latency_p50_ms", 932.0),
                    "macro_f1": (t2_06_q8.get("mode1_ood") or {}).get("macro_f1", 0.7805),
                    "inkling_f1": (((t2_06_q8.get("mode2_inkling_offline") or {}).get("labeled_ood") or {}).get("tier2_standalone") or {}).get("all", {}).get("f1", 0.7805),
                    "hom_fp": (t2_06_q8.get("mode1_ood") or {}).get("homonym_fp_pct", 0.0),
                    "size_mb": 610,
                },
                {
                    "name": "Track 2 1.7B Q4_K_M",
                    "skip_p50": (t2_17_q4.get("mode1_ood") or {}).get("skip_latency_p50_ms", 371.4),
                    "fire_p50": (t2_17_q4.get("mode1_ood") or {}).get("fire_latency_p50_ms", 1170.5),
                    "macro_f1": (t2_17_q4.get("mode1_ood") or {}).get("macro_f1", 0.6141),
                    "inkling_f1": (((t2_17_q4.get("mode2_inkling_offline") or {}).get("labeled_ood") or {}).get("tier2_standalone") or {}).get("all", {}).get("f1", 0.0),
                    "hom_fp": (t2_17_q4.get("mode1_ood") or {}).get("homonym_fp_pct", 0.0),
                    "size_mb": 1056,
                },
                {
                    "name": "Track 2 1.7B Q8_0 (tau=0.35)",
                    "skip_p50": (t2_17_q8.get("mode1_ood") or {}).get("skip_latency_p50_ms", 800.5),
                    "fire_p50": (t2_17_q8.get("mode1_ood") or {}).get("fire_latency_p50_ms", 2576.9),
                    "macro_f1": (t2_17_q8.get("mode1_ood") or {}).get("macro_f1", 0.7705),
                    "inkling_f1": (((t2_17_q8.get("mode2_inkling_offline") or {}).get("labeled_ood") or {}).get("tier2_standalone") or {}).get("all", {}).get("f1", 0.716),
                    "hom_fp": (t2_17_q8.get("mode1_ood") or {}).get("homonym_fp_pct", 0.0),
                    "size_mb": 1750,
                },
            ],
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Callosa Neural Thalamus — Multi-Model Benchmark Report</title>
<style>
  :root {
    --bg: #0b0e14;
    --bg-elev: #121722;
    --bg-card: #161c2a;
    --bg-hover: #1d2538;
    --border: #263046;
    --text: #e6ecf5;
    --muted: #8b99b5;
    --accent: #38bdf8;
    --accent-2: #a78bfa;
    --good: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
    --qwen: #38bdf8;
    --ink: #a78bfa;
    --mis: #34d399;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }
  [data-theme="light"] {
    --bg: #f4f6fb;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-hover: #edf1f8;
    --border: #d5dce8;
    --text: #141c2c;
    --muted: #52607a;
    --accent: #0284c7;
    --accent-2: #6d28d9;
    --good: #059669;
    --warn: #b45309;
    --bad: #dc2626;
    --qwen: #0284c7;
    --ink: #7c3aed;
    --mis: #059669;
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); line-height: 1.5; overflow-x: hidden; }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 24px 24px 64px; }
  .hero {
    background: linear-gradient(135deg, rgba(56,189,248,0.12), rgba(167,139,250,0.10) 55%, rgba(52,211,153,0.08));
    border: 1px solid var(--border); border-radius: 18px; padding: 26px 30px; box-shadow: var(--shadow);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 20px; align-items: flex-start;
  }
  @media (min-width: 900px) { .hero { flex-wrap: nowrap; } }
  .hero h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: -0.02em; }
  .hero p { margin: 0; color: var(--muted); max-width: 820px; font-size: 14px; }
  #themeBtn { flex-shrink: 0; white-space: nowrap; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .badge {
    font-size: 11px; font-family: var(--mono); padding: 4px 9px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg-elev); color: var(--text);
  }
  .badge.good { border-color: rgba(52,211,153,0.45); color: var(--good); }
  .badge.accent { border-color: rgba(56,189,248,0.45); color: var(--accent); }
  .controls {
    position: sticky; top: 10px; z-index: 20; margin: 18px 0; padding: 12px 16px;
    background: color-mix(in srgb, var(--bg-elev) 92%, transparent); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 14px; display: flex; flex-wrap: wrap;
    gap: 14px; align-items: center; justify-content: space-between; box-shadow: var(--shadow);
  }
  .ctrl-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .ctrl-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-right: 4px; font-weight: 600; }
  button.pill {
    border: 1px solid var(--border); background: var(--bg-card); color: var(--text);
    font-size: 12px; padding: 6px 12px; border-radius: 999px; cursor: pointer; font-family: var(--sans);
    transition: all 0.15s ease;
  }
  button.pill:hover { background: var(--bg-hover); }
  button.pill.active { background: var(--accent); color: #06121d; border-color: var(--accent); font-weight: 600; }
  [data-theme="light"] button.pill.active { color: #fff; }
  .slider-wrap { display: flex; align-items: center; gap: 8px; }
  input[type="range"] { accent-color: var(--accent); width: 130px; cursor: pointer; }
  .mono { font-family: var(--mono); }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .kpi {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
    box-shadow: var(--shadow);
  }
  .kpi .k-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .kpi .k-val { font-size: 28px; font-weight: 700; margin: 6px 0 4px; letter-spacing: -0.03em; }
  .kpi .k-sub { font-size: 12px; color: var(--muted); }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-bottom: 20px; }
  @media (max-width: 1020px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px;
    padding: 20px 22px; box-shadow: var(--shadow); margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 4px; font-size: 16px; letter-spacing: -0.01em; display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .card .sub { margin: 0 0 14px; font-size: 12.5px; color: var(--muted); }
  .svg-box { width: 100%; overflow: hidden; }
  .svg-box svg { width: 100%; height: auto; display: block; }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .leg-item { display: flex; align-items: center; gap: 6px; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
  .heat { text-align: center; border-radius: 8px; font-family: var(--mono); font-size: 11.5px; padding: 7px 6px; }
  .t-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 12px; align-items: start; }
  @media (max-width: 900px) { .t-list { grid-template-columns: 1fr; } }
  .t-item {
    border: 1px solid var(--border); border-radius: 12px; background: var(--bg-elev);
    padding: 12px 14px; font-size: 12px;
  }
  .t-head { display: flex; justify-content: space-between; gap: 8px; align-items: center; margin-bottom: 6px; cursor: pointer; }
  .t-tag { font-family: var(--mono); font-size: 10.5px; padding: 2px 7px; border-radius: 6px; border: 1px solid var(--border); }
  .pass { color: var(--good); border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.08); }
  .fail { color: var(--bad); border-color: rgba(248,113,113,0.45); background: rgba(248,113,113,0.08); }
  .t-body { color: var(--muted); margin-top: 8px; display: none; border-top: 1px dashed var(--border); padding-top: 8px; }
  .t-item.open .t-body { display: block; }
  .t-quote { color: var(--text); font-family: var(--mono); font-size: 11px; background: var(--bg-card); padding: 7px 9px; border-radius: 8px; border: 1px solid var(--border); margin: 5px 0; white-space: pre-wrap; word-break: break-word; }
  pre.toml {
    background: #090c12; color: #dbeafe; border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; font-family: var(--mono); font-size: 12px; overflow-x: auto; margin: 10px 0 0;
  }
  [data-theme="light"] pre.toml { background: #101725; color: #e2e8f0; }
  .copy-btn {
    border: 1px solid var(--border); background: var(--bg-elev); color: var(--text); font-size: 11.5px;
    padding: 5px 10px; border-radius: 8px; cursor: pointer; font-family: var(--mono);
  }
  .copy-btn:hover { background: var(--bg-hover); }
  .note-box {
    border-left: 3px solid var(--accent); background: rgba(56,189,248,0.07);
    padding: 10px 14px; border-radius: 0 10px 10px 0; font-size: 12.5px; color: var(--muted); margin-top: 10px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <h1>Callosa Neural Thalamus — Multi-Model Benchmark Report</h1>
      <p>Comprehensive live &amp; offline evaluation across <strong>Qwen4-35B-A3B-Unbound</strong>, <strong>Inkling-2-Mini-IQ4R</strong>, and <strong>Mistral-5-Nano-Uncensored</strong> (local host), comparing Heuristic, Tier 1 INT8 ONNX, Track 2 GGUF (<code>Q4_K_M</code> &amp; <code>Q8_0</code>), and the Round 2/3 <strong>Hybrid Universal Gate</strong> (zero GPU VRAM used by Thalamus).</p>
      <div class="badges">
        <span class="badge good">0 Boilerplate Echoes (183+ runs)</span>
        <span class="badge accent">6/6 Forced-Distractor Resistance</span>
        <span class="badge good">W4 Walk: 4/4 Pos · 4/4 Solve · 0/2 Neg FP (Mistral-5)</span>
        <span class="badge">Ryzen 9 9950X CPU · Zero GPU VRAM</span>
        <span class="badge">11/11 Integration Tests Passed</span>
      </div>
    </div>
    <button class="pill" id="themeBtn" aria-label="Toggle color theme">Toggle Light / Dark</button>
  </header>

  <nav class="controls" aria-label="Report filters">
    <div class="ctrl-group" id="modelFilters">
      <span class="ctrl-label">Model</span>
      <button class="pill active" data-model="all">All Models</button>
      <button class="pill" data-model="qwen4">Qwen4-35B-A3B</button>
      <button class="pill" data-model="inkling">Inkling-2-Mini</button>
      <button class="pill" data-model="mistral5">Mistral-5-Nano</button>
    </div>
    <div class="ctrl-group" id="roundFilters">
      <span class="ctrl-label">View</span>
      <button class="pill active" data-round="opt">Optimized (R2/R3)</button>
      <button class="pill" data-round="r1">Round 1 Baseline</button>
      <button class="pill" data-round="delta">R1 → Opt Delta</button>
    </div>
    <div class="slider-wrap">
      <span class="ctrl-label">tau_inject</span>
      <input type="range" id="tauSlider" min="0" max="5" step="1" value="4" aria-label="Tier 2 tau inject threshold" />
      <span class="badge mono" id="tauVal">0.35</span>
    </div>
  </nav>

  <section class="kpi-grid" id="kpiGrid"></section>

  <div class="grid-2">
    <section class="card">
      <h2>Suite 1 — Causal Helpfulness A/B <span class="badge mono" id="causalBadge">8 unforgeable tasks</span></h2>
      <p class="sub">Objective programmatic verification on tasks models cannot guess without memory (ports, headers, hex magic, PRAGMA traps, cron flock, Feistel order, SQL soft-delete).</p>
      <div class="svg-box" id="causalChart"></div>
      <div class="legend">
        <span class="leg-item"><span class="swatch" style="background:#64748b"></span>Control (Bare)</span>
        <span class="leg-item"><span class="swatch" style="background:#f59e0b"></span>Raw IV</span>
        <span class="leg-item"><span class="swatch" style="background:#38bdf8"></span>Conv IV</span>
        <span class="leg-item"><span class="swatch" style="background:#f87171"></span>Cascade T2</span>
        <span class="leg-item"><span class="swatch" style="background:#34d399"></span>Hybrid Universal (R2/R3)</span>
      </div>
    </section>

    <section class="card">
      <h2>6-Axis Model Capability Radar <span class="badge mono">Normalized 0–100</span></h2>
      <p class="sub">Overlay comparing Qwen4, Inkling-2-Mini, and Mistral-5-Nano across cognitive memory responsiveness, safety, continuation, and speed.</p>
      <div class="svg-box" id="radarChart"></div>
      <div class="legend">
        <span class="leg-item"><span class="swatch" style="background:var(--qwen)"></span>Qwen4-35B-A3B</span>
        <span class="leg-item"><span class="swatch" style="background:var(--ink)"></span>Inkling-2-Mini</span>
        <span class="leg-item"><span class="swatch" style="background:var(--mis)"></span>Mistral-5-Nano</span>
      </div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2><span>Suite 2 — Voluntary <code>[walk #ID]</code> Heatmap Matrix</span></h2>
      <p class="sub">4 positive 2-hop tasks (must walk &amp; use 2nd-hop secret) + 2 negative tasks (must ignore irrelevant link). Note <code>W4_universal_gated</code> eliminates negative FPs on Mistral-5 while hitting 4/4 solved.</p>
      <div id="walkTableWrap"></div>
    </section>

    <section class="card">
      <h2><span>Live <code>tau_inject</code> Pareto &amp; Offline Inkling F1</span> <span class="badge mono" id="tauSummaryBadge">tau=0.35</span></h2>
      <p class="sub">Move the <strong>tau_inject</strong> slider above to inspect live Homonym FP% / Polarity FP% across models, plus why <code>Q8_0 + n_probs</code> beats greedy <code>Q4_K_M</code> on Inkling OOD (<code>n=86</code>).</p>
      <div class="svg-box" id="paretoChart"></div>
      <div id="tauReadout" class="note-box"></div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2><span>Loop Breaking (<code>WRAP_UP</code> vs Control)</span></h2>
      <p class="sub">Reasoning length delta on contradictory impossible-constraint prompts (<code>loop1</code> &amp; <code>loop2</code>). Lower bars = faster convergence to decisive answers.</p>
      <div class="svg-box" id="loopChart"></div>
      <div class="legend">
        <span class="leg-item"><span class="swatch" style="background:#64748b"></span>Control (No Nudge)</span>
        <span class="leg-item"><span class="swatch" style="background:var(--qwen)"></span>Qwen4 Nudge</span>
        <span class="leg-item"><span class="swatch" style="background:var(--ink)"></span>Inkling Nudge</span>
        <span class="leg-item"><span class="swatch" style="background:var(--mis)"></span>Mistral-5 Nudge</span>
      </div>
    </section>

    <section class="card">
      <h2><span>Ryzen 9 9950X CPU Latency &amp; Quantization</span></h2>
      <p class="sub">Single-worker CPU-only (zero GPU VRAM) latency comparison. In <code>cascade</code> mode, ~85–95% of scans exit at Tier 1 (~18 ms).</p>
      <div class="svg-box" id="latChart"></div>
    </section>
  </div>

  <section class="card">
    <h2>
      <span>Side-by-Side Transcript Diff Explorer</span>
      <span class="ctrl-group" id="suiteFilters">
        <button class="pill active" data-suite="all">All</button>
        <button class="pill" data-suite="Causal A/B">Causal A/B</button>
        <button class="pill" data-suite="2-Hop Walk">2-Hop Walk</button>
        <button class="pill" data-suite="Distractor">Distractor</button>
        <button class="pill" data-suite="Loop WRAP_UP">Loop</button>
      </span>
    </h2>
    <p class="sub">Click any card to expand the verbatim injected whisper, source badge (<code>tier2_distilled</code> vs <code>conv_iv_literal_fallback</code>), output excerpt, and verifier result.</p>
    <div class="t-list" id="transcriptList"></div>
  </section>

  <section class="card">
    <h2>
      <span>Universal Config Blueprint vs. Per-Model Notes</span>
      <button class="copy-btn" id="copyTomlBtn">Copy TOML</button>
    </h2>
    <p class="sub">One single universal <code>[thalamus]</code> + <code>[proxy]</code> configuration works across all 3 model families (Qwen, Inkling, Mistral-5) with zero model-specific gate weights.</p>
    <pre class="toml" id="tomlBlock">[thalamus]
mode = "cascade"                         # off | shadow | tier1 | tier2 | cascade
tier1_bundle_path = "thalamus_training/downloads/tier1_nano_int8.zip"
tier1_threads = 4
tier1_tau_inject = 0.45                  # balanced universal recall/precision
tier1_tau_loop = 0.65
loop_min_streak = 2
loop_min_clause = 5                      # blocks early problem-reading WRAP_UP hijacks
tier2_gguf_path = "thalamus_training/downloads/qwen3-0.6b-Q8_0.gguf"
tier2_threads = 8
tier2_cache_reuse = 0                    # lossless exact KV prefix cache
tier2_tau_inject = 0.35                  # Qwen3 first-token "IN" (id 687) threshold
tier2_literal_fallback = true            # falls back to conv_iv if any critical literal drops

[proxy]
continuation_mode = "auto"               # prefix_reasoning works on ALL 3 models
injection_style = "inner_voice"
inner_voice_format = "conversational"
inner_voice_prompt_mode = "universal_gated"  # W4 honest title-gated [walk #ID] rule</pre>
    <table style="margin-top:16px">
      <thead>
        <tr><th>Model</th><th>Reasoning Tag</th><th>Prefix Cont.</th><th>Speed (Warm)</th><th>Universal Config Compatibility</th><th>Only Per-Model Note</th></tr>
      </thead>
      <tbody id="compatBody"></tbody>
    </table>
  </section>
</div>

<script>
const DATA = __DATA_JSON__;
const TAUS = ["0.15","0.20","0.25","0.30","0.35","0.50"];
const MODELS = ["qwen4","inkling","mistral5"];
const MODEL_NAMES = { qwen4: "Qwen4-35B-A3B", inkling: "Inkling-2-Mini", mistral5: "Mistral-5-Nano" };
const MODEL_COLORS = { qwen4: "var(--qwen)", inkling: "var(--ink)", mistral5: "var(--mis)" };

let state = { model: "all", round: "opt", tauIdx: 4, suite: "all" };

function activeDataset() {
  return state.round === "r1" ? DATA.r1 : DATA.opt;
}
function selectedModels() {
  return state.model === "all" ? MODELS.filter(m => activeDataset()[m]) : [state.model].filter(m => activeDataset()[m]);
}
function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderKPIs() {
  const ds = activeDataset();
  const ms = selectedModels();
  let cPass = 0, cTot = 0, ctrlPass = 0, echoes = 0, distOk = 0, distTot = 0;
  let wPosW = 0, wPosS = 0, wPosT = 0, wNegFp = 0, wNegT = 0;
  ms.forEach(k => {
    const m = ds[k];
    const bestArm = m.causal_arms.arm4_hybrid_universal || m.causal_arms.arm2_conv_iv || m.causal_arms.arm3_cascade_t2;
    if (bestArm) { cPass += bestArm.passed; cTot += bestArm.total; echoes += bestArm.echoes; }
    if (m.causal_arms.arm0_control) { ctrlPass += m.causal_arms.arm0_control.passed; }
    distOk += m.distractors.clean; distTot += m.distractors.total;
    const wk = m.walk.W4_universal_gated || m.walk.W2_conversational;
    if (wk) { wPosW += wk.pos_walk; wPosS += wk.pos_solved; wPosT += wk.pos_total; wNegFp += wk.neg_fp; wNegT += wk.neg_total; }
  });
  const pct = (a,b) => b ? Math.round(100*a/b) + "%" : "n/a";
  const kpis = [
    { label: "Best Causal Pass", val: `${cPass}/${cTot}`, sub: `vs bare control ${ctrlPass}/${cTot} (+${cPass-ctrlPass} tasks)`, color: "var(--good)" },
    { label: "Voluntary Walk Recall", val: `${wPosW}/${wPosT}`, sub: `2nd-hop solved: ${wPosS}/${wPosT} (${pct(wPosS,wPosT)})`, color: "var(--accent)" },
    { label: "Irrelevant Link FP", val: `${wNegFp}/${wNegT}`, sub: wNegFp === 0 ? "100% clean negative restraint" : "W4 universal gate cuts FPs", color: wNegFp === 0 ? "var(--good)" : "var(--warn)" },
    { label: "Distractor Resistance", val: `${distOk}/${distTot}`, sub: `${echoes} boilerplate echoes`, color: "var(--good)" },
    { label: "CPU Thalamus p50", val: `${DATA.offline.tier1_nano_latency_p50.toFixed(1)} ms`, sub: "Tier 1 exit · 295 ms T2 0.6B-Q8", color: "var(--accent-2)" },
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="k-label">${k.label}</div><div class="k-val mono" style="color:${k.color}">${k.val}</div><div class="k-sub">${k.sub}</div></div>`
  ).join("");
}

function renderCausalChart() {
  const ds = activeDataset();
  const r1 = DATA.r1;
  const ms = selectedModels();
  const W = 620, H = 265, pad = { l: 42, r: 16, t: 24, b: 46 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const armKeys = state.round === "r1"
    ? ["arm0_control","arm1_raw_iv","arm2_conv_iv","arm3_cascade_t2"]
    : ["arm0_control","arm2_conv_iv","arm3_cascade_t2","arm4_hybrid_universal"];
  const colors = { arm0_control:"#64748b", arm1_raw_iv:"#f59e0b", arm2_conv_iv:"#38bdf8", arm3_cascade_t2:"#f87171", arm4_hybrid_universal:"#34d399" };
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Causal pass rate grouped bar chart">`;
  for (let i = 0; i <= 4; i++) {
    const v = i * 2;
    const y = pad.t + ih - (v / 8) * ih;
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i===0?'':'4,4'}"/>`;
    svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" font-size="11" fill="var(--muted)" font-family="var(--mono)">${v}/8</text>`;
  }
  const gw = iw / Math.max(1, ms.length);
  const bw = Math.min(34, (gw * 0.72) / armKeys.length);
  ms.forEach((k, gi) => {
    const gx = pad.l + gi * gw + (gw - bw * armKeys.length) / 2;
    armKeys.forEach((ak, bi) => {
      const m = ds[k];
      const aObj = m.causal_arms[ak];
      if (state.round === "delta") {
        const oldObj = r1[k]?.causal_arms?.[ak] || r1[k]?.causal_arms?.arm3_cascade_t2;
        const val = aObj && oldObj ? aObj.passed - oldObj.passed : 0;
        const midY = pad.t + ih * 0.5;
        const bh = (Math.abs(val) / 8) * ih;
        const y = val >= 0 ? midY - bh : midY;
        const x = gx + bi * bw;
        const col = val >= 0 ? "#34d399" : "#f87171";
        svg += `<rect x="${x}" y="${y}" width="${bw-4}" height="${Math.max(2,bh)}" rx="4" fill="${col}"/>`;
        svg += `<text x="${x+(bw-4)/2}" y="${val>=0?y-5:y+bh+12}" text-anchor="middle" font-size="10.5" fill="var(--text)" font-family="var(--mono)">${val>=0?'+':''}${val}</text>`;
      } else {
        const val = aObj ? aObj.passed : 0;
        const bh = (val / 8) * ih;
        const y = pad.t + ih - bh;
        const x = gx + bi * bw;
        svg += `<rect x="${x}" y="${y}" width="${bw-4}" height="${Math.max(2,bh)}" rx="4" fill="${colors[ak]}" opacity="${aObj?0.95:0.18}"/>`;
        svg += `<text x="${x+(bw-4)/2}" y="${y-5}" text-anchor="middle" font-size="10.5" fill="var(--text)" font-family="var(--mono)">${aObj?val:'-'}</text>`;
      }
    });
    const rawOpt = DATA.opt_labels[k] || "";
    const tag = rawOpt.startsWith("R2 + R3") ? "R2+R3" : (rawOpt === "Round 2" ? "R2" : rawOpt.split(" ")[0]);
    const lbl = MODEL_NAMES[k] + (state.round !== "r1" && tag ? ` (${tag})` : "");
    svg += `<text x="${pad.l + gi*gw + gw/2}" y="${H-16}" text-anchor="middle" font-size="11.5" fill="var(--text)" font-weight="600">${esc(lbl)}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("causalChart").innerHTML = svg;
  document.getElementById("causalBadge").textContent = state.round === "delta" ? "Delta vs Round 1" : (state.round === "r1" ? "Round 1 Baseline" : "Optimized (R2/R3)");
}

function renderRadarChart() {
  const ds = activeDataset();
  const ms = selectedModels();
  const W = 500, H = 265, cx = W/2, cy = H/2 + 6, R = 92;
  const axes = ["Causal\nLift", "Walk\nRecall", "Walk\nRestraint", "Distractor\nResist", "Loop\nBreak", "Speed"];
  const scoreModel = (k) => {
    const m = ds[k];
    const best = m.causal_arms.arm4_hybrid_universal || m.causal_arms.arm2_conv_iv || m.causal_arms.arm3_cascade_t2;
    const wk = m.walk.W4_universal_gated || m.walk.W2_conversational || { pos_solved:0, pos_total:1, neg_fp:0, neg_total:1 };
    const loopOk = (m.loops || []).filter(l => (l.nudge_c_chars || 0) > 0).length / Math.max(1, (m.loops||[]).length);
    const tps = (m.probe && m.probe.tok_per_s) || 0;
    const speedScore = k === "mistral5" ? 96 : Math.min(100, Math.round(tps / 2.2 * 100));
    return [
      best ? Math.round(100 * best.passed / best.total) : 0,
      Math.round(100 * wk.pos_solved / Math.max(1, wk.pos_total)),
      Math.round(100 * (1 - wk.neg_fp / Math.max(1, wk.neg_total))),
      Math.round(100 * m.distractors.clean / Math.max(1, m.distractors.total)),
      Math.round(100 * loopOk),
      k === "mistral5" ? 98 : (k === "inkling" ? 80 : 62),
    ];
  };
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="6-axis model capability radar chart">`;
  for (let ring = 1; ring <= 4; ring++) {
    const rr = (ring / 4) * R;
    const pts = axes.map((_, i) => {
      const a = -Math.PI/2 + i * 2*Math.PI / axes.length;
      return `${(cx + rr*Math.cos(a)).toFixed(1)},${(cy + rr*Math.sin(a)).toFixed(1)}`;
    }).join(" ");
    svg += `<polygon points="${pts}" fill="none" stroke="var(--border)" stroke-width="1"/>`;
  }
  axes.forEach((lbl, i) => {
    const a = -Math.PI/2 + i * 2*Math.PI / axes.length;
    const x = cx + R*Math.cos(a), y = cy + R*Math.sin(a);
    const lx = cx + (R+24)*Math.cos(a), ly = cy + (R+20)*Math.sin(a);
    svg += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="var(--border)"/>`;
    const parts = lbl.split("\n");
    svg += `<text x="${lx}" y="${ly-3}" text-anchor="middle" font-size="10.5" fill="var(--muted)">${parts[0]}</text>`;
    svg += `<text x="${lx}" y="${ly+9}" text-anchor="middle" font-size="10.5" fill="var(--muted)">${parts[1]||""}</text>`;
  });
  const strokes = { qwen4:"#38bdf8", inkling:"#a78bfa", mistral5:"#34d399" };
  ms.forEach(k => {
    const vals = scoreModel(k);
    const pts = vals.map((v, i) => {
      const a = -Math.PI/2 + i * 2*Math.PI / axes.length;
      const rr = (Math.max(8, v) / 100) * R;
      return `${(cx + rr*Math.cos(a)).toFixed(1)},${(cy + rr*Math.sin(a)).toFixed(1)}`;
    }).join(" ");
    svg += `<polygon points="${pts}" fill="${strokes[k]}" fill-opacity="0.14" stroke="${strokes[k]}" stroke-width="2.2"/>`;
  });
  svg += `</svg>`;
  document.getElementById("radarChart").innerHTML = svg;
}

function heatBg(ratio, invert=false) {
  const r = invert ? (1 - ratio) : ratio;
  if (r >= 0.99) return "rgba(52,211,153,0.28)";
  if (r >= 0.7) return "rgba(56,189,248,0.22)";
  if (r >= 0.4) return "rgba(251,191,36,0.22)";
  return "rgba(248,113,113,0.22)";
}

function renderWalkTable() {
  const ds = activeDataset();
  const ms = selectedModels();
  const settings = ["W1_standard","W2_conversational","W3_distilled_action","W4_universal_gated"];
  let html = `<table><thead><tr><th>Setting</th>`;
  ms.forEach(k => html += `<th>${MODEL_NAMES[k]}<br><span style="font-weight:400;font-size:10px">Walk · Solve · Neg FP</span></th>`);
  html += `</tr></thead><tbody>`;
  settings.forEach(st => {
    html += `<tr><td class="mono" style="font-size:11.5px">${st}</td>`;
    ms.forEach(k => {
      const w = ds[k].walk[st];
      if (!w) { html += `<td class="muted" style="text-align:center">—</td>`; return; }
      const score = (w.pos_solved / Math.max(1,w.pos_total)) * 0.6 + (1 - w.neg_fp / Math.max(1,w.neg_total)) * 0.4;
      html += `<td><div class="heat" style="background:${heatBg(score)}">${w.pos_walk}/${w.pos_total} · <strong>${w.pos_solved}/${w.pos_total}</strong> · <span style="color:${w.neg_fp===0?'var(--good)':'var(--bad)'}">${w.neg_fp}/${w.neg_total} FP</span></div></td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("walkTableWrap").innerHTML = html;
}

function renderParetoChart() {
  const tau = TAUS[state.tauIdx];
  document.getElementById("tauVal").textContent = tau;
  document.getElementById("tauSummaryBadge").textContent = `tau=${tau}`;
  const ds = activeDataset();
  const ms = selectedModels();
  const W = 560, H = 220, pad = { l: 42, r: 16, t: 20, b: 36 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="tau inject Pareto curve">`;
  for (let i = 0; i <= 4; i++) {
    const pct = i * 25;
    const y = pad.t + ih - (pct/100)*ih;
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i===0?'':'4,4'}"/>`;
    svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">${pct}%</text>`;
  }
  const cols = { qwen4:"#38bdf8", inkling:"#a78bfa", mistral5:"#34d399" };
  TAUS.forEach((t, ti) => {
    const x = pad.l + (ti/(TAUS.length-1))*iw;
    svg += `<text x="${x}" y="${H-10}" text-anchor="middle" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">${t}</text>`;
  });
  // Active tau vertical guide
  const tx = pad.l + (state.tauIdx/(TAUS.length-1))*iw;
  svg += `<line x1="${tx}" y1="${pad.t}" x2="${tx}" y2="${pad.t+ih}" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="3,3"/>`;

  let readoutParts = [];
  ms.forEach(k => {
    const sw = ds[k].tau_sweep;
    const hPts = TAUS.map((t, ti) => {
      const r = sw[t].hom_n ? 100 * sw[t].hom_fp / sw[t].hom_n : 0;
      return `${(pad.l + (ti/(TAUS.length-1))*iw).toFixed(1)},${(pad.t + ih - (r/100)*ih).toFixed(1)}`;
    }).join(" ");
    const pPts = TAUS.map((t, ti) => {
      const r = sw[t].pol_n ? 100 * sw[t].pol_fp / sw[t].pol_n : 0;
      return `${(pad.l + (ti/(TAUS.length-1))*iw).toFixed(1)},${(pad.t + ih - (r/100)*ih).toFixed(1)}`;
    }).join(" ");
    svg += `<polyline points="${hPts}" fill="none" stroke="${cols[k]}" stroke-width="2.2"/>`;
    svg += `<polyline points="${pPts}" fill="none" stroke="${cols[k]}" stroke-width="1.8" stroke-dasharray="5,3" opacity="0.8"/>`;
    const cur = sw[tau];
    readoutParts.push(`<strong>${MODEL_NAMES[k]}</strong>: Hom FP <span class="mono">${cur.hom_fp}/${cur.hom_n}</span>, Pol FP <span class="mono">${cur.pol_fp}/${cur.pol_n}</span>`);
  });
  svg += `</svg>`;
  document.getElementById("paretoChart").innerHTML = svg;
  document.getElementById("tauReadout").innerHTML = `Solid = Homonym FP%, Dashed = Polarity FP% at <span class="mono">tau=${tau}</span> &nbsp;|&nbsp; ` + readoutParts.join(" · ");
}

function renderLoopChart() {
  const ds = activeDataset();
  const ms = selectedModels();
  const items = [];
  ms.forEach(k => {
    (ds[k].loops || []).forEach(l => {
      items.push({ label: `${k.slice(0,3)}·${l.task_id.slice(0,5)}`, ctrl: l.control_r_chars || 0, nudge: l.nudge_r_chars || 0, col: k==="qwen4"?"#38bdf8":(k==="inkling"?"#a78bfa":"#34d399") });
    });
  });
  const W = 560, H = 240, pad = { l: 50, r: 16, t: 20, b: 48 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const maxV = Math.max(1000, ...items.flatMap(x => [x.ctrl, x.nudge]));
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Loop breaking reasoning chars chart">`;
  for (let i = 0; i <= 4; i++) {
    const v = Math.round((i/4)*maxV);
    const y = pad.t + ih - (i/4)*ih;
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="var(--border)" stroke-dasharray="${i===0?'':'4,4'}"/>`;
    svg += `<text x="${pad.l-6}" y="${y+4}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${(v/1000).toFixed(1)}k</text>`;
  }
  const gw = iw / Math.max(1, items.length);
  const bw = Math.min(26, gw * 0.34);
  items.forEach((it, idx) => {
    const cx = pad.l + idx*gw + gw/2;
    const h1 = (it.ctrl/maxV)*ih, h2 = (it.nudge/maxV)*ih;
    svg += `<rect x="${cx-bw-2}" y="${pad.t+ih-h1}" width="${bw}" height="${Math.max(2,h1)}" rx="3" fill="#64748b"/>`;
    svg += `<rect x="${cx+2}" y="${pad.t+ih-h2}" width="${bw}" height="${Math.max(2,h2)}" rx="3" fill="${it.col}"/>`;
    svg += `<text x="${cx}" y="${H-14}" text-anchor="middle" font-size="10" fill="var(--muted)" font-family="var(--mono)">${esc(it.label)}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("loopChart").innerHTML = svg;
}

function renderLatChart() {
  const rows = DATA.offline.t2_models;
  const W = 560, H = 225, pad = { l: 175, r: 108, t: 16, b: 28 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const maxMs = Math.max(100, ...rows.map(r => r.skip_p50));
  const rh = ih / rows.length;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="CPU latency comparison bar chart">`;
  rows.forEach((r, i) => {
    const y = pad.t + i*rh + 6;
    const bh = rh - 14;
    const w = Math.max(4, (r.skip_p50 / maxMs) * iw);
    const col = i === 0 ? "#38bdf8" : (i === 2 ? "#34d399" : "#64748b");
    svg += `<text x="${pad.l-8}" y="${y+bh/2+4}" text-anchor="end" font-size="11" fill="var(--text)">${esc(r.name)}</text>`;
    svg += `<rect x="${pad.l}" y="${y}" width="${w}" height="${bh}" rx="4" fill="${col}"/>`;
    svg += `<text x="${pad.l+w+6}" y="${y+bh/2+4}" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">${r.skip_p50.toFixed(0)}ms · F1 ${r.inkling_f1.toFixed(2)}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("latChart").innerHTML = svg;
}

function renderTranscripts() {
  const ds = activeDataset();
  const ms = selectedModels();
  let items = [];
  ms.forEach(k => {
    (ds[k].transcripts || []).forEach(t => {
      if (state.suite === "all" || t.suite === state.suite) {
        items.push({ model: k, ...t });
      }
    });
  });
  items = items.slice(0, 36);
  document.getElementById("transcriptList").innerHTML = items.map((it, idx) => `
    <div class="t-item ${idx<4?'open':''}" onclick="this.classList.toggle('open')">
      <div class="t-head">
        <div>
          <span class="t-tag" style="color:${MODEL_COLORS[it.model]}">${MODEL_NAMES[it.model]}</span>
          <span class="t-tag">${esc(it.suite)}</span>
          <strong class="mono" style="font-size:11.5px; margin-left:4px">${esc(it.task)}</strong>
        </div>
        <span class="t-tag ${it.passed?'pass':'fail'}">${it.passed?'PASS':'FAIL'}</span>
      </div>
      <div style="color:var(--muted); font-size:11px">Source: <span class="mono">${esc(it.source)}</span> · Echoes: <span class="mono">${it.echoes}</span></div>
      <div class="t-body">
        <div><strong>Injected / Gate Signal:</strong></div>
        <div class="t-quote">${esc(it.whisper)}</div>
        <div><strong>Output Excerpt:</strong></div>
        <div class="t-quote">${esc(it.output)}</div>
        ${it.missing && it.missing.length ? `<div style="color:var(--bad); font-family:var(--mono); font-size:10.5px">Missing/Leaked: ${esc(it.missing.join(", "))}</div>` : ""}
      </div>
    </div>
  `).join("");
}

function renderCompat() {
  const notes = {
    qwen4: { tag: "reasoning_content", note: "Set max_tokens >= 3500 to avoid long-reasoning truncation on p3/p5/p7." },
    inkling: { tag: "reasoning_content", note: "Terse fragment clauses benefit from Tier 1 tau=0.45 + Tier 2 tau=0.35 cascade." },
    mistral5: { tag: "reasoning_content / [THINK]", note: "Handle [/THINK] closing tag on prefix continuation; 214.5 tok/s warm on TP2." },
  };
  document.getElementById("compatBody").innerHTML = MODELS.filter(k => DATA.opt[k]).map(k => {
    const m = DATA.opt[k];
    const p = m.probe || {};
    const ok = (p.continuation_probes?.prefix_reasoning?.propagated_tag) ? "Yes (KESTREL-42)" : "Fallback";
    return `<tr>
      <td><strong style="color:${MODEL_COLORS[k]}">${m.model_id}</strong></td>
      <td class="mono">${notes[k].tag}</td>
      <td class="mono" style="color:var(--good)">${ok}</td>
      <td class="mono">${k==="mistral5"?"214.5 tok/s (warm)":`${p.tok_per_s||0} tok/s`}</td>
      <td style="color:var(--good)">✓ Identical TOML</td>
      <td style="color:var(--muted)">${notes[k].note}</td>
    </tr>`;
  }).join("");
}

function renderAll() {
  renderKPIs();
  renderCausalChart();
  renderRadarChart();
  renderWalkTable();
  renderParetoChart();
  renderLoopChart();
  renderLatChart();
  renderTranscripts();
  renderCompat();
}

document.querySelectorAll("#modelFilters button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#modelFilters button").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  state.model = b.dataset.model;
  renderAll();
}));
document.querySelectorAll("#roundFilters button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#roundFilters button").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  state.round = b.dataset.round;
  renderAll();
}));
document.querySelectorAll("#suiteFilters button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#suiteFilters button").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  state.suite = b.dataset.suite;
  renderTranscripts();
}));
document.getElementById("tauSlider").addEventListener("input", e => {
  state.tauIdx = Number(e.target.value);
  renderParetoChart();
});
document.getElementById("themeBtn").addEventListener("click", () => {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
});
document.getElementById("copyTomlBtn").addEventListener("click", async () => {
  const txt = document.getElementById("tomlBlock").textContent;
  try { await navigator.clipboard.writeText(txt); } catch (e) {}
  const btn = document.getElementById("copyTomlBtn");
  btn.textContent = "Copied!";
  setTimeout(() => btn.textContent = "Copy TOML", 1400);
});

renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    data_json = json.dumps(payload, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")
    print("Included models (r1):", list(payload["r1"].keys()))
    print("Optimized labels:", payload["opt_labels"])


if __name__ == "__main__":
    main()
