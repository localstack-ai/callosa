#!/usr/bin/env python3
"""Focused Retention & Recall Dial-In Sweep for Callosa + Locira.

Partitions test_500.jsonl into:
  - Set A (in_brain, 60 Qs):  highest Locira max_rerank on M9 (concept IS saved in brain)
  - Set B (out_of_brain, 40 Qs): lowest Locira max_rerank on M9 (false-alarm control)

Sweeps 7 Callosa gate / Neural Thalamus operating points (S0..S6) via live PUT /api/settings
on isolated Callosa (:8791) -> isolated Locira (:8779) -> local Mistral-5-Nano-Uncensored (:8000).
Then cross-validates S0_default vs winning preset on M10_web_researched_mastery.
Generates Callosa Studio Light/Dark HTML report at Brains/_results/recall_dialin_report.html.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import math
import pathlib
import sys
import threading
import time
import urllib.request
from collections import Counter
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_benchmark as bb
import eval_brains as eb

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
OUT_DIR = BRAINS_ROOT / "_results" / "recall_dialin"
DIALIN_PATH = BRAINS_ROOT / "_benchmark" / "recall_dialin_100.jsonl"
PROFILE_PATH = OUT_DIR / "m9_500_recall_profile.jsonl"
REPORT_HTML = BRAINS_ROOT / "_results" / "recall_dialin_report.html"
SUMMARY_JSON = OUT_DIR / "summary.json"
CALLOSA_URL = "http://127.0.0.1:8791"
LOCIRA_URL = "http://127.0.0.1:8779"
SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]

PRESETS: dict[str, dict[str, Any]] = {
    "S0_default": {
        "label": "S0: Current Default",
        "desc": "Exact benchmark baseline (cascade, threshold_scale=0.86, prefilter=0.35, t1=0.45, t2=0.35).",
        "mode": "cascade",
        "threshold_scale": 0.86,
        "tier1_prefilter_ratio": 0.35,
        "tier1_tau_inject": 0.45,
        "tier2_tau_inject": 0.35,
        "subconscious_top_k": 6,
        "tier1_top_k": 3,
        "min_clause_tokens": 24,
    },
    "S1_prefilter_open": {
        "label": "S1: Open Prefilter",
        "desc": "Opens prefilter (0.35→0.15) & gentle scale (0.70) so saved cards reach Tier-1 Neural Thalamus.",
        "mode": "cascade",
        "threshold_scale": 0.70,
        "tier1_prefilter_ratio": 0.15,
        "tier1_tau_inject": 0.45,
        "tier2_tau_inject": 0.35,
        "subconscious_top_k": 6,
        "tier1_top_k": 4,
        "min_clause_tokens": 16,
    },
    "S2_balanced_recall": {
        "label": "S2: Balanced Recall",
        "desc": "Moderate threshold relaxation across gate (0.60), Tier-1 (0.35), and Tier-2 (0.30).",
        "mode": "cascade",
        "threshold_scale": 0.60,
        "tier1_prefilter_ratio": 0.15,
        "tier1_tau_inject": 0.35,
        "tier2_tau_inject": 0.30,
        "subconscious_top_k": 8,
        "tier1_top_k": 5,
        "min_clause_tokens": 16,
    },
    "S3_sensitive_cascade": {
        "label": "S3: Sensitive Cascade",
        "desc": "Lower thresholds (scale=0.50, t1=0.25, t2=0.25) with tighter clause window (12 tokens).",
        "mode": "cascade",
        "threshold_scale": 0.50,
        "tier1_prefilter_ratio": 0.10,
        "tier1_tau_inject": 0.25,
        "tier2_tau_inject": 0.25,
        "subconscious_top_k": 8,
        "tier1_top_k": 5,
        "min_clause_tokens": 12,
    },
    "S4_aggressive_cascade": {
        "label": "S4: Aggressive Cascade",
        "desc": "Very permissive recall (scale=0.40, prefilter=0.05, t1=0.18, t2=0.20) to probe upper ceiling & false alarms.",
        "mode": "cascade",
        "threshold_scale": 0.40,
        "tier1_prefilter_ratio": 0.05,
        "tier1_tau_inject": 0.18,
        "tier2_tau_inject": 0.20,
        "subconscious_top_k": 8,
        "tier1_top_k": 6,
        "min_clause_tokens": 12,
    },
    "S5_tier1_direct": {
        "label": "S5: Tier-1 Direct (No T2)",
        "desc": "Bypasses Tier-2 Qwen3-0.6B distiller to test if Tier-2 helps precision or over-vetoes good cards.",
        "mode": "tier1",
        "threshold_scale": 0.55,
        "tier1_prefilter_ratio": 0.15,
        "tier1_tau_inject": 0.35,
        "tier2_tau_inject": None,
        "subconscious_top_k": 8,
        "tier1_top_k": 5,
        "min_clause_tokens": 16,
    },
    "S6_heuristic_only": {
        "label": "S6: Pure Locira Score Gate",
        "desc": "Neural Thalamus OFF (mode=off, scale=0.55) — isolates raw Locira score gating vs neural gating.",
        "mode": "off",
        "threshold_scale": 0.55,
        "tier1_prefilter_ratio": 0.35,
        "tier1_tau_inject": 0.45,
        "tier2_tau_inject": 0.35,
        "subconscious_top_k": 8,
        "tier1_top_k": 3,
        "min_clause_tokens": 16,
    },
}


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0)


def apply_preset(preset_id: str) -> dict:
    p = PRESETS[preset_id]
    cfg = eb.http_json("GET", "/api/settings", timeout=10.0)
    # Handle wrapped or flat config response
    target = cfg["config"] if isinstance(cfg.get("config"), dict) else cfg
    target["thalamus"]["mode"] = p["mode"]
    target["thalamus"]["tier1_prefilter_ratio"] = p["tier1_prefilter_ratio"]
    target["thalamus"]["tier1_tau_inject"] = p["tier1_tau_inject"]
    target["thalamus"]["tier2_tau_inject"] = p["tier2_tau_inject"]
    target["thalamus"]["tier1_top_k"] = p["tier1_top_k"]
    target["gate"]["threshold_scale"] = p["threshold_scale"]
    target["cognitive"]["subconscious_top_k"] = p["subconscious_top_k"]
    target["monitor"]["min_clause_tokens"] = p["min_clause_tokens"]

    resp = eb.http_json("PUT", "/api/settings", target, timeout=10.0)
    assert resp.get("ok") is True, f"PUT /api/settings failed: {resp}"
    echo = eb.http_json("GET", "/api/settings", timeout=10.0)
    # Verify key fields persisted & applied live
    assert echo["thalamus"]["mode"] == p["mode"], f"mode mismatch: {echo['thalamus']}"
    assert abs(echo["gate"]["threshold_scale"] - p["threshold_scale"]) < 1e-3, f"scale mismatch: {echo['gate']}"
    assert abs(echo["thalamus"]["tier1_prefilter_ratio"] - p["tier1_prefilter_ratio"]) < 1e-3, "prefilter mismatch"
    assert abs(echo["thalamus"]["tier1_tau_inject"] - p["tier1_tau_inject"]) < 1e-3, "t1 mismatch"
    return echo


def load_m0_map() -> dict[str, dict]:
    out = {}
    for s in SUBJECTS:
        p = BRAINS_ROOT / "_results" / "full_500" / f"M0_empty_control__{s}.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
    return out


def build_dialin_set() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if DIALIN_PATH.exists():
        rows = [json.loads(l) for l in open(DIALIN_PATH, encoding="utf-8") if l.strip()]
        if len(rows) == 100:
            print(f"[CACHED] Loaded {len(rows)} dial-in questions from {DIALIN_PATH.name}")
            return rows

    all_qs = [json.loads(l) for l in open(BRAINS_ROOT / "_benchmark" / "test_500.jsonl", encoding="utf-8") if l.strip()]
    profile_rows: list[dict] = []
    if PROFILE_PATH.exists():
        profile_rows = [json.loads(l) for l in open(PROFILE_PATH, encoding="utf-8") if l.strip()]
    if len(profile_rows) < 500:
        print("Phase A: Profiling all 500 questions against M9_scaled_error_driven_facts via Locira /v1/recall...", flush=True)
        profile_rows = []
        t0 = time.time()
        for idx, q in enumerate(all_qs):
            subj = q["subject"]
            brain = eb.make_brain_id(subj, "M9_scaled_error_driven_facts")
            ts0 = time.time()
            try:
                req = urllib.request.Request(
                    f"{LOCIRA_URL}/v1/recall?brain={brain}",
                    data=json.dumps({"query": q["question"][:320], "limit": 6}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Locira-Brain": brain},
                    method="POST",
                )
                resp = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
                all_it = (resp.get("warnings") or []) + (resp.get("playbooks_and_rules") or []) + (resp.get("memories") or [])
                best_rr, best_s, best_title, best_id = 0.0, 0.0, "", None
                for m in all_it:
                    rr = float((m.get("breakdown") or {}).get("rerank") or 0.0)
                    sc = float(m.get("score") or 0.0)
                    if rr > best_rr or (rr == best_rr and sc > best_s):
                        best_rr, best_s = rr, sc
                        best_title = str(m.get("title") or "")[:90]
                        best_id = m.get("id")
            except Exception as e:
                best_rr, best_s, best_title, best_id = 0.0, 0.0, f"ERR:{e}", None
            profile_rows.append({
                "id": q["id"],
                "subject": subj,
                "max_rerank": round(best_rr, 4),
                "max_score": round(best_s, 4),
                "top_id": best_id,
                "top_title": best_title,
                "lat_ms": round((time.time() - ts0) * 1000, 1),
            })
            if (idx + 1) % 100 == 0:
                print(f"  profiled {idx+1}/500 ({time.time()-t0:.1f}s)", flush=True)
        with open(PROFILE_PATH, "w", encoding="utf-8") as f:
            for r in profile_rows:
                f.write(json.dumps(r) + "\n")

    q_by_id = {q["id"]: q for q in all_qs}
    by_subj: dict[str, list[dict]] = {s: [] for s in SUBJECTS}
    for r in profile_rows:
        by_subj[r["subject"]].append(r)
    for s in SUBJECTS:
        by_subj[s].sort(key=lambda x: (-x["max_rerank"], -x["max_score"]))

    # Report distribution
    ge30 = sum(1 for r in profile_rows if r["max_rerank"] >= 0.30)
    ge40 = sum(1 for r in profile_rows if r["max_rerank"] >= 0.40)
    le08 = sum(1 for r in profile_rows if r["max_rerank"] <= 0.08)
    print(f"M9 recall profile: >=0.40: {ge40}/500 | >=0.30: {ge30}/500 | <=0.08: {le08}/500", flush=True)

    # Set A: 60 highest-rerank (balanced ~12/subject first, then global top-up)
    selected_a: list[dict] = []
    used_ids: set[str] = set()
    for s in SUBJECTS:
        eligible = [r for r in by_subj[s] if r["max_rerank"] >= 0.30]
        for r in eligible[:12]:
            selected_a.append(r | {"dialin_bucket": "in_brain"})
            used_ids.add(r["id"])
    if len(selected_a) < 60:
        pool = sorted([r for r in profile_rows if r["id"] not in used_ids and r["max_rerank"] >= 0.30], key=lambda x: (-x["max_rerank"], -x["max_score"]))
        for r in pool[: 60 - len(selected_a)]:
            selected_a.append(r | {"dialin_bucket": "in_brain"})
            used_ids.add(r["id"])
    if len(selected_a) < 40:
        raise RuntimeError(f"Only {len(selected_a)} questions have max_rerank >= 0.30 — trigger re-plan!")

    # Set B: 40 lowest-rerank (8/subject, false-alarm control)
    selected_b: list[dict] = []
    for s in SUBJECTS:
        low_pool = sorted([r for r in by_subj[s] if r["id"] not in used_ids], key=lambda x: (x["max_rerank"], x["max_score"]))
        for r in low_pool[:8]:
            selected_b.append(r | {"dialin_bucket": "out_of_brain"})
            used_ids.add(r["id"])

    combined: list[dict] = []
    for r in selected_a + selected_b:
        base = dict(q_by_id[r["id"]])
        base["dialin_bucket"] = r["dialin_bucket"]
        base["m9_max_rerank"] = r["max_rerank"]
        base["m9_max_score"] = r["max_score"]
        base["m9_top_title"] = r["top_title"]
        combined.append(base)

    with open(DIALIN_PATH, "w", encoding="utf-8") as f:
        for item in combined:
            f.write(json.dumps(item) + "\n")

    m0 = load_m0_map()
    a_m0 = sum(1 for x in selected_a if m0.get(x["id"], {}).get("correct"))
    b_m0 = sum(1 for x in selected_b if m0.get(x["id"], {}).get("correct"))
    print(f"Saved {len(combined)} dial-in questions -> {DIALIN_PATH.name}")
    print(f"  Set A (in_brain):     n={len(selected_a)} rr=[{min(x['max_rerank'] for x in selected_a):.3f}..{max(x['max_rerank'] for x in selected_a):.3f}] by_subj={dict(Counter(x['subject'] for x in selected_a))} M0={a_m0}/{len(selected_a)}")
    print(f"  Set B (out_of_brain): n={len(selected_b)} rr=[{min(x['max_rerank'] for x in selected_b):.3f}..{max(x['max_rerank'] for x in selected_b):.3f}] by_subj={dict(Counter(x['subject'] for x in selected_b))} M0={b_m0}/{len(selected_b)}")
    return combined


def run_preset_eval(method: str, preset_id: str, dialin_qs: list[dict], concurrency: int) -> list[dict]:
    tag = f"{'M9' if 'M9' in method else 'M10'}__{preset_id}"
    out_path = OUT_DIR / f"{tag}.jsonl"
    done = eb.load_done(out_path)
    qids = {q["id"] for q in dialin_qs}
    pending = [q for q in dialin_qs if q["id"] not in done]
    if not pending:
        recs = [v for k, v in done.items() if k in qids]
        print(f"  [CACHED] {tag:28s} (n={len(recs)})", flush=True)
        return recs

    apply_preset(preset_id)
    eb.http_json("POST", "/api/rescan", {}, timeout=15.0)
    t0 = time.time()
    new_recs: list[dict] = []

    for subj in SUBJECTS:
        sub_pending = [q for q in pending if q["subject"] == subj]
        if not sub_pending:
            continue
        brain_id = eb.make_brain_id(subj, method)
        eb.mount_brain(brain_id)
        time.sleep(0.15)
        lock = threading.Lock()
        events_by_req: dict[str, list[dict]] = {}
        stop_evt = threading.Event()
        sse_thread = eb.start_sse_collector(stop_evt, events_by_req, lock)
        time.sleep(0.15)

        def _work(item: dict) -> dict:
            prompt = bb.format_question_prompt(item)
            qs_ms = int(time.time() * 1000)
            ts0 = time.time()
            try:
                content, reasoning, usage = eb.parse_sse_chat(prompt, max_tokens=3072, timeout=180.0)
                ok, pred = bb.grade_response(item, content if content else reasoning)
                err = None
            except Exception as e:
                content, reasoning, usage = "", "", {}
                ok, pred = False, None
                err = f"{type(e).__name__}: {e}"
            return {
                "id": item["id"],
                "subject": subj,
                "method": method,
                "preset": preset_id,
                "dialin_bucket": item["dialin_bucket"],
                "m9_max_rerank": item.get("m9_max_rerank", 0.0),
                "brain_id": brain_id,
                "correct": bool(ok),
                "pred": pred,
                "gold": item["gold_answer"],
                "wall_s": round(time.time() - ts0, 2),
                "error": err,
                "q_start_ms": qs_ms,
                "q_end_ms": int(time.time() * 1000),
                "question_prefix": item["question"].strip()[:40],
            }

        subj_out = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for rec in ex.map(_work, sub_pending):
                subj_out.append(rec)

        time.sleep(0.25)
        stop_evt.set()
        sse_thread.join(timeout=2.0)

        with lock:
            ev_copy = {k: list(v) for k, v in events_by_req.items()}
        try:
            st = eb.http_json("GET", "/api/status", timeout=5.0)
            for evt in st.get("recent_activity", []):
                rid = evt.get("request_id") or ""
                if rid and rid != "system":
                    ex_ts = {(e.get("ts_ms"), e.get("kind")) for e in ev_copy.get(rid, [])}
                    if (evt.get("ts_ms"), evt.get("kind")) not in ex_ts:
                        ev_copy.setdefault(rid, []).append(evt)
        except Exception:
            pass

        used_rids: set[str] = set()
        req_summaries = []
        for rid, evts in ev_copy.items():
            rs = next((e for e in evts if e.get("kind") == "request_start"), None)
            if rs:
                req_summaries.append((rid, rs.get("ts_ms", 0), rs.get("summary", ""), evts))

        with open(out_path, "a", encoding="utf-8") as fout:
            for rec in subj_out:
                qp = rec.pop("question_prefix", "").lower()[:24]
                qs_m = rec.pop("q_start_ms", 0) - 2000
                qe_m = rec.pop("q_end_ms", 0) + 2000
                best_rid, best_evts = None, []
                for rid, ts, summ, evts in req_summaries:
                    if rid in used_rids:
                        continue
                    if qs_m <= ts <= qe_m and (qp[:14] in summ.lower() or best_rid is None):
                        if qp[:14] in summ.lower():
                            best_rid, best_evts = rid, evts
                            break
                        best_rid, best_evts = rid, evts
                scans = intuitions = verbs = walk_hits = 0
                regions: list[str] = []
                int_ids: list[int] = []
                if best_rid:
                    used_rids.add(best_rid)
                    for e in best_evts:
                        k = e.get("kind")
                        if k == "scan":
                            scans += 1
                        elif k == "intuition":
                            intuitions += 1
                            meta = e.get("meta") or {}
                            if meta.get("region"):
                                regions.append(meta["region"])
                            if meta.get("id") is not None:
                                int_ids.append(meta["id"])
                        elif k == "verb":
                            verbs += 1
                            if ((e.get("meta") or {}).get("hits") or 0) > 0:
                                walk_hits += 1
                rec["scans"] = scans
                rec["intuitions"] = intuitions
                rec["intuition_regions"] = regions
                rec["intuition_ids"] = int_ids
                rec["verbs"] = verbs
                rec["walk_hits"] = walk_hits
                fout.write(json.dumps(rec) + "\n")
                done[rec["id"]] = rec
                new_recs.append(rec)

    recs = [v for k, v in done.items() if k in qids]
    s = summarize_run(tag, method, preset_id, recs, load_m0_map())
    print(
        f"  [DONE]   {tag:28s} | IN={s['in_c']:2d}/{s['in_n']} (fire={s['in_fire_pct']:5.1f}%) "
        f"| OUT={s['out_c']:2d}/{s['out_n']} (FA={s['out_fa_pct']:5.1f}%) "
        f"| TOT={s['tot_c']:2d}/100 | wh={s['walk_hits']:2d} err={s['errs']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return recs


def summarize_run(tag: str, method: str, preset_id: str, recs: list[dict], m0: dict[str, dict]) -> dict[str, Any]:
    in_r = [r for r in recs if r["dialin_bucket"] == "in_brain"]
    out_r = [r for r in recs if r["dialin_bucket"] == "out_of_brain"]
    in_c = sum(1 for r in in_r if r.get("correct"))
    out_c = sum(1 for r in out_r if r.get("correct"))
    in_m0 = sum(1 for r in in_r if m0.get(r["id"], {}).get("correct"))
    out_m0 = sum(1 for r in out_r if m0.get(r["id"], {}).get("correct"))
    bw_in = sum(1 for r in in_r if r.get("correct") and not m0.get(r["id"], {}).get("correct"))
    cl_in = sum(1 for r in in_r if not r.get("correct") and m0.get(r["id"], {}).get("correct"))
    in_fire = sum(1 for r in in_r if r.get("intuitions", 0) > 0)
    out_fa = sum(1 for r in out_r if r.get("intuitions", 0) > 0)
    in_fire_pct = 100.0 * in_fire / max(1, len(in_r))
    out_fa_pct = 100.0 * out_fa / max(1, len(out_r))
    fired_in = [r for r in in_r if r.get("intuitions", 0) > 0]
    fi_c = sum(1 for r in fired_in if r.get("correct"))
    fi_m0 = sum(1 for r in fired_in if m0.get(r["id"], {}).get("correct"))
    return {
        "tag": tag,
        "method": method,
        "preset": preset_id,
        "label": PRESETS[preset_id]["label"],
        "desc": PRESETS[preset_id]["desc"],
        "in_n": len(in_r),
        "in_c": in_c,
        "in_m0": in_m0,
        "in_delta": in_c - in_m0,
        "in_p": round(mcnemar_exact_p(bw_in, cl_in), 4),
        "in_fire": in_fire,
        "in_fire_pct": round(in_fire_pct, 1),
        "in_fired_acc": round(100.0 * fi_c / max(1, len(fired_in)), 1),
        "in_fired_m0_acc": round(100.0 * fi_m0 / max(1, len(fired_in)), 1),
        "in_fired_net": fi_c - fi_m0,
        "out_n": len(out_r),
        "out_c": out_c,
        "out_m0": out_m0,
        "out_delta": out_c - out_m0,
        "out_fa": out_fa,
        "out_fa_pct": round(out_fa_pct, 1),
        "tot_c": in_c + out_c,
        "tot_m0": in_m0 + out_m0,
        "ratio": round(in_fire_pct / max(0.5, out_fa_pct), 2),
        "ints_total": sum(r.get("intuitions", 0) for r in recs),
        "walk_hits": sum(r.get("walk_hits", 0) for r in recs),
        "avg_lat_s": round(sum(r.get("wall_s", 0.0) for r in recs) / max(1, len(recs)), 2),
        "errs": sum(1 for r in recs if r.get("error")),
    }


def svg_roc_curve(m9_sums: list[dict], winner_preset: str) -> str:
    parts = ['<svg viewBox="0 0 640 280" width="100%" role="img" aria-label="In-Brain Fire Rate vs False-Alarm Rate">']
    # Diagonal random line
    parts.append('<line x1="60" y1="230" x2="590" y2="25" stroke="var(--border)" stroke-dasharray="4,4"/>')
    parts.append('<line x1="60" y1="230" x2="590" y2="230" stroke="var(--border)"/>')
    parts.append('<line x1="60" y1="25" x2="60" y2="230" stroke="var(--border)"/>')
    parts.append('<text x="325" y="264" text-anchor="middle" fill="var(--muted)" font-size="12">False-Alarm Rate on Out-of-Brain Questions (% — lower is better)</text>')
    parts.append('<text x="18" y="130" text-anchor="middle" fill="var(--muted)" font-size="12" transform="rotate(-90 18 130)">In-Brain Fire Rate (% — higher is better)</text>')
    for tick in [0, 25, 50, 75, 100]:
        tx = 60 + tick * 5.3
        ty = 230 - tick * 2.05
        parts.append(f'<text x="{tx:.0f}" y="246" text-anchor="middle" fill="var(--muted)" font-size="10">{tick}%</text>')
        parts.append(f'<text x="52" y="{ty+4:.0f}" text-anchor="end" fill="var(--muted)" font-size="10">{tick}%</text>')
    for s in m9_sums:
        x = 60 + min(100.0, s["out_fa_pct"]) * 5.3
        y = 230 - min(100.0, s["in_fire_pct"]) * 2.05
        col = "#16a34a" if s["preset"] == winner_preset else ("#94a3b8" if s["preset"] == "S0_default" else "#5e5ce6")
        rad = 11 if s["preset"] == winner_preset else 8
        short = s["preset"].split("_")[0]
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" opacity="0.92"><title>{html.escape(s["label"])}: Fire={s["in_fire_pct"]}%, FA={s["out_fa_pct"]}%, In-Brain={s["in_c"]}/{s["in_n"]}</title></circle>')
        parts.append(f'<text x="{x:.1f}" y="{y-14:.1f}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="700">{short}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_accuracy_bars(all_sums: list[dict], winner_tag: str) -> str:
    h = 44 + len(all_sums) * 38
    max_v = max([max(s["in_c"], s["out_c"], s["in_m0"], s["out_m0"]) for s in all_sums] + [20]) * 1.15
    parts = [f'<svg viewBox="0 0 820 {h}" width="100%" role="img" aria-label="In-Brain vs Out-of-Brain Accuracy">']
    for i, s in enumerate(all_sums):
        y = 14 + i * 38
        w_in = max(3, int((s["in_c"] / max_v) * 440))
        w_out = max(3, int((s["out_c"] / max_v) * 440))
        in_col = "#16a34a" if s["tag"] == winner_tag else "#5e5ce6"
        if s["tag"] == winner_tag:
            parts.append(f'<rect x="2" y="{y-2}" width="816" height="34" rx="8" fill="rgba(52,199,89,0.10)"/>')
        lbl = html.escape(s["tag"].replace("__", " "))
        parts.append(f'<text x="10" y="{y+19}" fill="var(--text)" font-size="11.5" font-weight="700">{lbl}</text>')
        parts.append(f'<rect x="230" y="{y+3}" width="{w_in}" height="12" rx="3" fill="{in_col}"/>')
        parts.append(f'<text x="{238+w_in}" y="{y+13}" fill="var(--text)" font-size="10.5">In-Brain: {s["in_c"]}/{s["in_n"]} ({s["in_delta"]:+d} vs M0)</text>')
        parts.append(f'<rect x="230" y="{y+17}" width="{w_out}" height="12" rx="3" fill="#94a3b8"/>')
        parts.append(f'<text x="{238+w_out}" y="{y+27}" fill="var(--muted)" font-size="10.5">Out-of-Brain: {s["out_c"]}/{s["out_n"]} ({s["out_delta"]:+d} vs M0)</text>')
    parts.append("</svg>")
    return "".join(parts)


def write_report(all_sums: list[dict], m9_winner: dict, flips: list[dict]) -> None:
    wp = PRESETS[m9_winner["preset"]]
    rows_html = "".join(
        f'<tr class="{"winner" if s["tag"]==m9_winner["tag"] else ""}">'
        f'<td><strong>{html.escape(s["tag"].replace("__", " · "))}</strong><br><small>{html.escape(s["desc"])}</small></td>'
        f'<td><b>{s["in_c"]}/{s["in_n"]}</b> ({s["in_delta"]:+d})</td>'
        f'<td>{s["in_fire_pct"]:.1f}%</td>'
        f'<td>{s["out_c"]}/{s["out_n"]} ({s["out_delta"]:+d})</td>'
        f'<td>{s["out_fa_pct"]:.1f}%</td>'
        f'<td><b>{s["tot_c"]}/100</b></td>'
        f'<td>{s["ints_total"]} / {s["walk_hits"]}</td>'
        f'<td><code>{s["in_p"]:.3f}</code></td>'
        f'<td>{s["avg_lat_s"]:.1f}s</td></tr>'
        for s in all_sums
    )
    flips_html = "".join(
        f'<div class="flip-card"><div class="flip-head"><span class="pill">{html.escape(f["subject"])}</span>'
        f'<span>Default S0: <b>silent &amp; wrong</b> → Winner <b>{html.escape(m9_winner["preset"])}</b>: <b>{f["intuitions"]} whisper{"s" if f["intuitions"]!=1 else ""}</b> → <b>RIGHT ({html.escape(str(f["gold"]))}) ✓</b></span></div>'
        f'<p>{html.escape(f["question"][:220])}…</p></div>'
        for f in flips[:8]
    ) or '<p class="muted">No S0-silent → Winner-correct flips captured on this subset.</p>'

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Callosa Recall &amp; Gate Dial-In Report</title>
<style>
:root {{ --bg:#f2f2f7; --card:#fff; --card-2:#f7f7fa; --border:rgba(60,60,67,0.12); --text:#1c1c2e; --muted:#6e6e80; --accent:#5e5ce6; --ok:#16a34a; --shadow:0 2px 6px rgba(17,17,26,.05),0 12px 32px rgba(17,17,26,.07); }}
:root[data-theme="dark"] {{ --bg:#0d0d14; --card:#161622; --card-2:#1e1e2e; --border:rgba(255,255,255,.10); --text:#f0f0f7; --muted:#9b9bb3; --accent:#7a78ff; --ok:#30d158; --shadow:0 2px 8px rgba(0,0,0,.35); }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:28px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
.wrap {{ max-width:1160px; margin:0 auto; display:flex; flex-direction:column; gap:18px; }}
.hero {{ background:linear-gradient(135deg, rgba(94,92,230,.13), rgba(52,199,89,.10)); border:1px solid var(--border); border-radius:24px; padding:28px 32px; box-shadow:var(--shadow); }}
.hero-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; }}
.eyebrow {{ font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:var(--accent); }}
h1 {{ margin:6px 0 8px; font-size:28px; }} h2 {{ margin:0 0 8px; font-size:18.5px; }}
.muted {{ color:var(--muted); }}
.btn {{ border:1px solid var(--border); background:var(--card); color:var(--text); border-radius:10px; padding:7px 13px; font:inherit; font-weight:600; cursor:pointer; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-top:18px; }}
.kpi {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:15px; }}
.kpi strong {{ display:block; font-size:24px; color:var(--accent); }} .kpi.win strong {{ color:var(--ok); }}
.kpi span {{ font-size:12px; color:var(--muted); }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:20px; padding:22px; box-shadow:var(--shadow); }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
th,td {{ border-bottom:1px solid var(--border); padding:9px 8px; text-align:center; }}
th {{ background:var(--card-2); color:var(--muted); font-weight:700; }} td:first-child, th:first-child {{ text-align:left; }}
tr.winner {{ background:rgba(52,199,89,.10); }}
.pill {{ background:rgba(94,92,230,.12); color:var(--accent); padding:3px 9px; border-radius:99px; font-size:11.5px; font-weight:700; }}
.flip-card {{ background:var(--card-2); border:1px solid var(--border); border-radius:14px; padding:12px 15px; margin-top:10px; }}
.flip-head {{ display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; font-size:12.5px; margin-bottom:4px; }}
.flip-card p {{ margin:0; font-size:12.5px; color:var(--muted); }}
.cfg-box {{ background:var(--card-2); border:1px solid var(--border); border-radius:12px; padding:12px 16px; font-family:ui-monospace,monospace; font-size:12.5px; }}
@media (max-width:900px) {{ .kpis,.grid2 {{ grid-template-columns:1fr; }} }}
</style></head><body><div class="wrap">
  <section class="hero">
    <div class="hero-top">
      <div>
        <div class="eyebrow">Callosa + Locira &middot; Focused Retention &amp; Recall Dial-In</div>
        <h1>Finding the Sweet Spot So Saved Memories Fire Reliably Offline</h1>
        <p class="muted" style="margin:0; max-width:760px;">We tested <strong>60 in-brain questions</strong> (where the concept IS saved in memory) vs <strong>40 out-of-brain control questions</strong> (false-alarm check) across 7 Callosa gate presets on <code>M9</code>, then cross-validated on internet-trained <code>M10</code>.</p>
      </div>
      <button class="btn" onclick="const r=document.documentElement;const n=r.dataset.theme==='dark'?'light':'dark';r.dataset.theme=n;localStorage.setItem('callosa-studio-theme',n);">◐ Light / Dark</button>
    </div>
    <div class="kpis">
      <div class="kpi win"><strong>{html.escape(m9_winner['preset'].split('_')[0])}</strong><span>Best Sweet-Spot Preset ({html.escape(m9_winner['label'])})</span></div>
      <div class="kpi"><strong>{m9_winner['in_fire_pct']:.1f}%</strong><span>In-Brain Fire Rate (vs {all_sums[0]['in_fire_pct']:.1f}% default)</span></div>
      <div class="kpi"><strong>{m9_winner['out_fa_pct']:.1f}%</strong><span>False-Alarm Rate on Unrelated Qs</span></div>
      <div class="kpi win"><strong>{m9_winner['in_c']}/{m9_winner['in_n']}</strong><span>In-Brain Solved ({m9_winner['in_delta']:+d} vs M0)</span></div>
    </div>
  </section>

  <section class="card">
    <h2>Recommended Callosa Studio Settings</h2>
    <div class="cfg-box">thalamus.mode = "{wp['mode']}" | gate.threshold_scale = {wp['threshold_scale']} | tier1_prefilter_ratio = {wp['tier1_prefilter_ratio']} | tier1_tau_inject = {wp['tier1_tau_inject']} | tier2_tau_inject = {wp['tier2_tau_inject']} | subconscious_top_k = {wp['subconscious_top_k']} | tier1_top_k = {wp['tier1_top_k']} | min_clause_tokens = {wp['min_clause_tokens']}</div>
  </section>

  <div class="grid2">
    <section class="card">
      <h2>Operating-Point Curve (Signal vs Noise on M9)</h2>
      <p class="muted" style="margin-top:0;">Top-left is ideal: high firing when the brain knows the topic, low false alarms when it doesn't.</p>
      {svg_roc_curve([s for s in all_sums if s['method'].startswith('M9')], m9_winner['preset'])}
    </section>
    <section class="card">
      <h2>In-Brain vs Out-of-Brain Accuracy</h2>
      <p class="muted" style="margin-top:0;">Includes cross-brain validation on internet-trained <code>M10</code>.</p>
      {svg_accuracy_bars(all_sums, m9_winner['tag'])}
    </section>
  </div>

  <section class="card" style="overflow-x:auto;">
    <h2>Complete Dial-In Scorecard</h2>
    <table>
      <tr><th>Run / Preset</th><th>In-Brain (/60)</th><th>Fire %</th><th>Out-of-Brain (/40)</th><th>False Alarm %</th><th>Total (/100)</th><th>Ints / Walks</th><th>p (vs M0)</th><th>Avg Lat</th></tr>
      {rows_html}
    </table>
  </section>

  <section class="card">
    <h2>Before → After Saves (Default Stayed Silent → Winner Fired &amp; Solved Offline!)</h2>
    {flips_html}
  </section>
</div>
<script>try{{const t=localStorage.getItem('callosa-studio-theme');if(t)document.documentElement.dataset.theme=t;}}catch(e){{}}</script>
</body></html>"""
    REPORT_HTML.write_text(doc, encoding="utf-8")
    print(f"Generated dial-in HTML report -> {REPORT_HTML}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--phase", choices=["all", "profile", "sweep", "report"], default="all")
    args = ap.parse_args()

    dialin_qs = build_dialin_set()
    if args.phase == "profile":
        return

    m0 = load_m0_map()
    all_sums: list[dict] = []
    recs_by_tag: dict[str, list[dict]] = {}

    # Step 2: Sweep all 7 presets on M9_scaled_error_driven_facts
    print("\n=== Step 2: Sweeping 7 Callosa gate presets on M9_scaled_error_driven_facts ===", flush=True)
    for pid in PRESETS:
        recs = run_preset_eval("M9_scaled_error_driven_facts", pid, dialin_qs, args.concurrency)
        tag = f"M9__{pid}"
        recs_by_tag[tag] = recs
        all_sums.append(summarize_run(tag, "M9_scaled_error_driven_facts", pid, recs, m0))

    # Pick winning precision-safe sweet spot: reward IN+OUT accuracy & signal separation, penalize high false alarms (FA > 30%)
    m9_sums = [s for s in all_sums if s["method"] == "M9_scaled_error_driven_facts"]
    m9_winner = max(
        m9_sums,
        key=lambda s: (
            s["tot_c"] - max(0.0, (s["out_fa_pct"] - 30.0) * 0.25),
            s["in_fire_pct"] - s["out_fa_pct"],
            -s["out_fa_pct"],
        ),
    )
    print(f"\n>>> M9 Precision-Safe Sweet Spot: {m9_winner['preset']} (IN={m9_winner['in_c']}/{m9_winner['in_n']} fire={m9_winner['in_fire_pct']}%, OUT={m9_winner['out_c']}/{m9_winner['out_n']} FA={m9_winner['out_fa_pct']}%, TOT={m9_winner['tot_c']}/100)", flush=True)

    # Step 3: Cross-brain validation on M10_web_researched_mastery (S0, S2 balanced, S4 aggressive)
    val_presets = []
    for cand in ["S0_default", "S2_balanced_recall", "S4_aggressive_cascade", m9_winner["preset"]]:
        if cand not in val_presets:
            val_presets.append(cand)
    print(f"\n=== Step 3: Cross-validating {val_presets} on M10_web_researched_mastery ===", flush=True)
    for pid in val_presets:
        recs = run_preset_eval("M10_web_researched_mastery", pid, dialin_qs, args.concurrency)
        tag = f"M10__{pid}"
        recs_by_tag[tag] = recs
        all_sums.append(summarize_run(tag, "M10_web_researched_mastery", pid, recs, m0))

    # Capture real S0-silent -> Winner-correct flips on M9
    q_by_id = {q["id"]: q for q in dialin_qs}
    s0_map = {r["id"]: r for r in recs_by_tag.get("M9__S0_default", [])}
    win_map = {r["id"]: r for r in recs_by_tag.get(m9_winner["tag"], [])}
    flips = []
    for qid, wr in win_map.items():
        sr = s0_map.get(qid, {})
        if wr.get("correct") and wr.get("intuitions", 0) > 0 and not sr.get("correct") and sr.get("intuitions", 0) == 0:
            flips.append({
                "id": qid,
                "subject": wr["subject"],
                "question": q_by_id[qid]["question"],
                "gold": wr["gold"],
                "intuitions": wr["intuitions"],
            })

    SUMMARY_JSON.write_text(json.dumps({"winner": m9_winner, "runs": all_sums, "flips": flips}, indent=2), encoding="utf-8")
    write_report(all_sums, m9_winner, flips)

    print("\n=== FINAL DIAL-IN TABLE ===")
    for s in all_sums:
        print(
            f"  {s['tag']:28s} | IN={s['in_c']:2d}/{s['in_n']} ({s['in_delta']:+2d}) fire={s['in_fire_pct']:5.1f}% "
            f"| OUT={s['out_c']:2d}/{s['out_n']} ({s['out_delta']:+2d}) FA={s['out_fa_pct']:5.1f}% "
            f"| TOT={s['tot_c']:2d}/100 | ints={s['ints_total']:3d} wh={s['walk_hits']:2d} | p={s['in_p']:.3f} | {s['avg_lat_s']:.1f}s"
        )


if __name__ == "__main__":
    main()
