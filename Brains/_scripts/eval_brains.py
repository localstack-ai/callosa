#!/usr/bin/env python3
"""Offline evaluation runner across M0_empty_control + M1..M7 via isolated Callosa (:8791).

Uses Mistral-5-Nano-Uncensored through Callosa's live Neural Thalamus cascade proxy.
Captures per-question Callosa activity telemetry (scans, intuitions, regions, [walk #ID] verbs, latency).
Supports JSONL checkpoint resume and smoke_25 -> full_500 reuse.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_benchmark as bb

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
CALLOSA_URL = "http://127.0.0.1:8791"
MODEL_ID = "Mistral-5-Nano-Uncensored"

SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]
CONDITIONS = [
    "M0_empty_control",
    "M1_raw_chunks",
    "M2_atomic_facts",
    "M3_trap_playbook",
    "M4_error_driven",
    "M5_graph_sleep",
    "M6_callosa_native_hybrid",
    "M7_curiosity_dream",
    "M8_comprehensive_offline_mastery",
    "M9_scaled_error_driven_facts",
    "M10_web_researched_mastery",
]


def http_json(method: str, path: str, payload: dict | None = None, timeout: float = 15.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{CALLOSA_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def mount_brain(brain_id: str) -> None:
    resp = http_json("POST", "/api/brains", {"brains": [brain_id]}, timeout=10.0)
    mounted = resp.get("effective_mounted_brains") or []
    if mounted != [brain_id]:
        raise RuntimeError(f"Failed mounting ONLY [{brain_id}]; Callosa reports mounted={mounted}")


def parse_sse_chat(prompt: str, max_tokens: int = 3072, timeout: float = 180.0) -> tuple[str, str, dict]:
    """Stream chat completion through Callosa proxy so full cognitive monitoring runs reliably."""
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
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{CALLOSA_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                elif delta.get("reasoning"):
                    reasoning_parts.append(delta["reasoning"])
    return "".join(content_parts).strip(), "".join(reasoning_parts).strip(), usage


def start_sse_collector(stop_evt: threading.Event, events_by_req: dict[str, list[dict]], lock: threading.Lock) -> threading.Thread:
    def _listen() -> None:
        while not stop_evt.is_set():
            try:
                req = urllib.request.Request(f"{CALLOSA_URL}/api/events", headers={"Accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    for raw in r:
                        if stop_evt.is_set():
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            evt = json.loads(line[5:].strip())
                        except Exception:
                            continue
                        rid = evt.get("request_id") or ""
                        if rid and rid != "system":
                            with lock:
                                events_by_req.setdefault(rid, []).append(evt)
            except Exception:
                if not stop_evt.is_set():
                    time.sleep(0.5)

    t = threading.Thread(target=_listen, daemon=True)
    t.start()
    return t


def load_done(path: pathlib.Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not rec.get("error"):
                    done[rec["id"]] = rec
            except Exception:
                pass
    return done


def seed_from_smoke(smoke_path: pathlib.Path, full_path: pathlib.Path) -> int:
    if not smoke_path.exists():
        return 0
    existing = load_done(full_path)
    added = 0
    with open(full_path, "a", encoding="utf-8") as fout:
        for line in open(smoke_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec["id"] not in existing and not rec.get("error"):
                    fout.write(json.dumps(rec) + "\n")
                    existing[rec["id"]] = rec
                    added += 1
            except Exception:
                pass
    return added


def make_brain_id(subject: str, condition: str) -> str:
    if condition == "M0_empty_control":
        return "empty_control"
    bid = f"{subject}_{condition}".lower()
    if len(bid) <= 40:
        return bid
    short_c = condition.lower().replace("_comprehensive_offline_mastery", "_offline_mastery")
    return f"{subject}_{short_c}".lower()[:40]


def eval_pair(
    condition: str,
    subject: str,
    questions: list[dict],
    out_dir: pathlib.Path,
    concurrency: int,
    reuse_smoke_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    brain_id = make_brain_id(subject, condition)
    out_path = out_dir / f"{condition}__{subject}.jsonl"
    if reuse_smoke_dir is not None:
        seed_from_smoke(reuse_smoke_dir / f"{condition}__{subject}.jsonl", out_path)

    done = load_done(out_path)
    pending = [q for q in questions if q["id"] not in done]
    if not pending:
        correct = sum(1 for v in done.values() if v.get("correct") and v["id"] in {q["id"] for q in questions})
        total = len(questions)
        print(f"  [CACHED] {condition:26s} {subject:10s}: {correct:3d}/{total} ({100*correct/max(1,total):.1f}%)")
        return {"condition": condition, "subject": subject, "correct": correct, "total": total}

    mount_brain(brain_id)
    # Give Callosa brief settle time before opening SSE
    time.sleep(0.15)
    t0 = time.time()
    lock = threading.Lock()
    events_by_req: dict[str, list[dict]] = {}
    stop_evt = threading.Event()
    sse_thread = start_sse_collector(stop_evt, events_by_req, lock)
    time.sleep(0.2)

    def _run_one(item: dict) -> dict:
        prompt = bb.format_question_prompt(item)
        q_start_ms = int(time.time() * 1000)
        ts0 = time.time()
        try:
            content, reasoning, usage = parse_sse_chat(prompt, max_tokens=3072, timeout=180.0)
            ok, pred = bb.grade_response(item, content if content else reasoning)
            err = None
        except Exception as e:
            content, reasoning, usage = "", "", {}
            ok, pred = False, None
            err = f"{type(e).__name__}: {e}"
        wall_s = round(time.time() - ts0, 2)
        q_end_ms = int(time.time() * 1000)
        return {
            "id": item["id"],
            "subject": subject,
            "condition": condition,
            "brain_id": brain_id,
            "correct": bool(ok),
            "pred": pred,
            "gold": item["gold_answer"],
            "content_tail": content[-500:],
            "reasoning_len": len(reasoning),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "wall_s": wall_s,
            "error": err,
            "q_start_ms": q_start_ms,
            "q_end_ms": q_end_ms,
            "question_prefix": item["question"].strip()[:40],
        }

    # Sequential-per-request-id telemetry attribution via Callosa request_start summary matching
    new_results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for rec in ex.map(_run_one, pending):
            new_results.append(rec)

    time.sleep(0.3)
    stop_evt.set()
    sse_thread.join(timeout=2.0)

    # Also pull recent_activity snapshot for backup telemetry if SSE missed any
    with lock:
        ev_copy = {k: list(v) for k, v in events_by_req.items()}
    try:
        st = http_json("GET", "/api/status", timeout=5.0)
        for evt in st.get("recent_activity", []):
            rid = evt.get("request_id") or ""
            if rid and rid != "system":
                existing_ts = {(e.get("ts_ms"), e.get("kind")) for e in ev_copy.get(rid, [])}
                if (evt.get("ts_ms"), evt.get("kind")) not in existing_ts:
                    ev_copy.setdefault(rid, []).append(evt)
    except Exception:
        pass

    # Match each question to its Callosa request_id by question prefix & timestamp
    used_rids: set[str] = set()
    req_summaries = []
    for rid, evts in ev_copy.items():
        rs = next((e for e in evts if e.get("kind") == "request_start"), None)
        if rs:
            req_summaries.append((rid, rs.get("ts_ms", 0), rs.get("summary", ""), evts))

    with open(out_path, "a", encoding="utf-8") as fout:
        for rec in new_results:
            qp = rec.pop("question_prefix", "").lower()[:24]
            qs = rec.pop("q_start_ms", 0) - 2000
            qe = rec.pop("q_end_ms", 0) + 2000
            best_rid = None
            best_evts: list[dict] = []
            for rid, ts, summ, evts in req_summaries:
                if rid in used_rids:
                    continue
                if qs <= ts <= qe and (qp[:14] in summ.lower() or best_rid is None):
                    if qp[:14] in summ.lower():
                        best_rid = rid
                        best_evts = evts
                        break
                    best_rid = rid
                    best_evts = evts
            scans = 0
            intuitions = 0
            verbs = 0
            walk_hits = 0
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

    qids = {q["id"] for q in questions}
    subset_recs = [v for k, v in done.items() if k in qids]
    correct = sum(1 for v in subset_recs if v.get("correct"))
    errs = sum(1 for v in subset_recs if v.get("error"))
    avg_int = sum(v.get("intuitions", 0) for v in subset_recs) / max(1, len(subset_recs))
    avg_verbs = sum(v.get("verbs", 0) for v in subset_recs) / max(1, len(subset_recs))
    whits = sum(v.get("walk_hits", 0) for v in subset_recs)
    dt = time.time() - t0
    print(
        f"  [DONE]   {condition:26s} {subject:10s}: {correct:3d}/{len(questions)} ({100*correct/max(1,len(questions)):5.1f}%) "
        f"| err={errs} avg_int={avg_int:.2f} verbs={avg_verbs:.2f} walk_hits={whits} ({dt:.1f}s)",
        flush=True,
    )
    return {"condition": condition, "subject": subject, "correct": correct, "total": len(questions), "errors": errs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["smoke_25", "full_500"], required=True)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--subjects", default=",".join(SUBJECTS))
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    q_path = BRAINS_ROOT / "_benchmark" / ("test_25_smoke.jsonl" if args.subset == "smoke_25" else "test_500.jsonl")
    out_dir = BRAINS_ROOT / "_results" / args.subset
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = (BRAINS_ROOT / "_results" / "smoke_25") if args.subset == "full_500" else None

    all_qs = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    subjs = [s.strip() for s in args.subjects.split(",") if s.strip()]

    # Ensure Callosa sees all latest brains
    http_json("POST", "/api/rescan", {}, timeout=20.0)

    print(f"=== Running {args.subset}: {len(conds)} conditions x {len(subjs)} subjects (concurrency={args.concurrency}) ===", flush=True)
    summary = []
    for cond in conds:
        for subj in subjs:
            qs = [q for q in all_qs if q["subject"] == subj]
            summary.append(eval_pair(cond, subj, qs, out_dir, args.concurrency, reuse_smoke_dir=reuse_dir))

    print("\n=== SUMMARY ===")
    for cond in conds:
        rows = [s for s in summary if s["condition"] == cond]
        tot_c = sum(r["correct"] for r in rows)
        tot_n = sum(r["total"] for r in rows)
        per_s = "  ".join(f"{r['subject'][:4]}={r['correct']}/{r['total']}" for r in rows)
        print(f"  {cond:26s} TOTAL={tot_c:3d}/{tot_n:<3d} ({100*tot_c/max(1,tot_n):5.1f}%) | {per_s}")


if __name__ == "__main__":
    main()
