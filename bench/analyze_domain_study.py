#!/usr/bin/env python3
"""Read-only forensic analyzer for the 20-task blind-domain Callosa vs Locira vs Cold study."""
from __future__ import annotations

import json
import math
import pathlib
import re
import sqlite3
import subprocess
import sys
from typing import Any

IN_DOMAIN_TASKS = frozenset({
    "sparql-university",
    "mcmc-sampling-stan",
    "extract-moves-from-video",
    "llm-inference-batching-scheduler",
    "feal-differential-cryptanalysis",
    "train-fasttext",
    "bn-fit-modify",
    "fix-code-vulnerability",
    "cancel-async-tasks",
    "configure-git-webserver",
    "video-processing",
    "build-cython-ext",
    "feal-linear-cryptanalysis",
    "model-extraction-relu-logits",
})

CONTROL_TASKS = frozenset({
    "log-summary-date-ranges",
    "chess-best-move",
    "portfolio-optimization",
    "constraints-scheduling",
    "dna-assembly",
    "protein-assembly",
})


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _extract_run2_prefetch_ids(run2_dir: pathlib.Path) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    tasks_dir = run2_dir / "tasks"
    if not tasks_dir.is_dir():
        return out
    for tdir in sorted(tasks_dir.iterdir()):
        db = tdir / "hermes_home" / "state.db"
        ids: set[int] = set()
        if db.is_file():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                for (content,) in con.execute("SELECT content FROM messages WHERE role IN ('system', 'user')"):
                    txt = content or ""
                    if "locira" in txt.lower() or "memory" in txt.lower() or "warning" in txt.lower():
                        for m in re.finditer(r"(?:#|id=[\"']?)(\d{2,6})\b", txt):
                            ids.add(int(m.group(1)))
            finally:
                con.close()
        out[tdir.name] = ids
    return out


def _audit_run_state(run_dir: pathlib.Path) -> tuple[int, int, dict[str, int]]:
    rep_aborts = 0
    xml_leaks = 0
    mem_tools: dict[str, int] = {}
    tasks_dir = run_dir / "tasks"
    if not tasks_dir.is_dir():
        return 0, 0, {}
    for tdir in sorted(tasks_dir.iterdir()):
        stdout_p = tdir / "hermes_stdout.log"
        if stdout_p.is_file():
            st = stdout_p.read_text(errors="replace")
            if "Repetition Detected" in st or "runaway repetition loop" in st:
                rep_aborts += 1
        db = tdir / "hermes_home" / "state.db"
        if db.is_file():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                for content, reasoning, tc_json in con.execute("SELECT content, reasoning, tool_calls FROM messages"):
                    for col in (content or "", reasoning or ""):
                        if re.search(r"<(?:intuition|mem|brain)\b", col, re.I):
                            xml_leaks += 1
                    if tc_json:
                        try:
                            for tc in json.loads(tc_json):
                                fn = (tc.get("function") or {}).get("name") or tc.get("name") or ""
                                if "memory" in fn or "locira" in fn:
                                    mem_tools[fn] = mem_tools.get(fn, 0) + 1
                        except Exception:
                            pass
            finally:
                con.close()
    return rep_aborts, xml_leaks, mem_tools


def _subset_stats(tasks: list[dict[str, Any]], subset: frozenset[str]) -> dict[str, Any]:
    sel = [t for t in tasks if t["task_id"] in subset]
    n = len(sel)
    passed = sum(1 for t in sel if t["passed"])
    tok = sum(int(t["total_tokens"]) for t in sel)
    comp = sum(int(t["completion_tokens"]) for t in sel)
    prompt = sum(int(t["prompt_tokens"]) for t in sel)
    cached = sum(int(t["cached_tokens"]) for t in sel)
    sec = sum(float(t["elapsed_s"]) for t in sel)
    return {
        "n": n,
        "passed": passed,
        "pct": (passed / n * 100.0) if n else 0.0,
        "total_tokens": tok,
        "completion_tokens": comp,
        "cache_pct": (cached / prompt * 100.0) if prompt else 0.0,
        "elapsed_s": sec,
        "intuitions": sum(int(t.get("callosa_intuitions", 0)) for t in sel),
        "verbs": sum(int(t.get("callosa_verbs", 0)) for t in sel),
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: analyze_domain_study.py <bench_results_dir>")
    base = pathlib.Path(sys.argv[1]).resolve()
    res = json.loads((base / "results.json").read_text(encoding="utf-8"))
    manifest_p = base / "domain_brain_manifest.json"
    blind_ids: set[int] = set()
    if manifest_p.is_file():
        blind_ids = {int(x) for x in json.loads(manifest_p.read_text(encoding="utf-8")).get("new_item_ids") or []}

    runs = {r["run_name"]: r for r in res["runs"]}
    print(f"=== DOMAIN STUDY FORENSIC REPORT: {base.name} ===")
    for rn in ("run1_cold_locira", "run2_warm_locira", "run3_callosa_locira"):
        r = runs.get(rn)
        if not r:
            continue
        rep, xml_l, mem_t = _audit_run_state(base / rn)
        print(
            f"  {rn:22s}: {r['passed_count']:2d}/{r['n_tasks']} ({r['pass_rate_pct']:5.1f}%) | "
            f"tok={r['total_tokens']:10,d} (comp={r['completion_tokens']:7,d}) | cache={r['cache_rate_pct']:5.1f}% | "
            f"time={r['total_elapsed_s']:7.1f}s | rep={rep}/{r['n_tasks']} xml={xml_l} mem_tools={mem_t}"
        )

    # Paired McNemar across all 20 tasks + stratified In-Domain (14) vs Control (6)
    print("\n=== STRATIFIED: IN-DOMAIN (14) vs OUT-OF-DOMAIN CONTROLS (6) ===")
    for label, subset in (("IN-DOMAIN (14)", IN_DOMAIN_TASKS), ("CONTROLS (6)", CONTROL_TASKS)):
        print(f"\n[{label}]")
        for rn in ("run1_cold_locira", "run2_warm_locira", "run3_callosa_locira"):
            r = runs.get(rn)
            if not r:
                continue
            s = _subset_stats(r["tasks"], subset)
            print(
                f"  {rn:22s}: {s['passed']:2d}/{s['n']} ({s['pct']:5.1f}%) | "
                f"tok={s['total_tokens']:9,d} (comp={s['completion_tokens']:7,d}) | "
                f"cache={s['cache_pct']:5.1f}% | time={s['elapsed_s']:7.1f}s | I={s['intuitions']} V={s['verbs']}"
            )
        if "run2_warm_locira" in runs and "run3_callosa_locira" in runs:
            r2m = {t["task_id"]: t["passed"] for t in runs["run2_warm_locira"]["tasks"] if t["task_id"] in subset}
            r3m = {t["task_id"]: t["passed"] for t in runs["run3_callosa_locira"]["tasks"] if t["task_id"] in subset}
            b = sum(1 for k in r2m if r3m.get(k) and not r2m[k])
            c = sum(1 for k in r2m if r2m[k] and not r3m.get(k))
            print(f"  McNemar R3 vs R2: R3_only_pass={b}, R2_only_pass={c}, p={_mcnemar_exact_p(b, c):.4f}")

    # Run 3 trace audit & Mid-Thought Delta Recall
    r3_dir = base / "run3_callosa_locira"
    r2_prefetch = _extract_run2_prefetch_ids(base / "run2_warm_locira")
    fired_events: list[dict[str, Any]] = []
    verb_events: list[dict[str, Any]] = []
    decisions: dict[str, int] = {}
    lats: list[float] = []
    if (r3_dir / "traces").is_dir():
        for tf in sorted((r3_dir / "traces").glob("*.jsonl")):
            for ln in tf.read_text(errors="replace").splitlines():
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                if ev.get("event") == "subconscious_scan":
                    dec = str(ev.get("decision") or "unknown")
                    decisions[dec] = decisions.get(dec, 0) + 1
                    lats.append(float(ev.get("latency_ms") or 0.0))
                    if dec == "fired":
                        fired_events.append(ev)
                elif ev.get("event") == "conscious_verb":
                    verb_events.append(ev)

    print("\n=== RUN 3 CALLOSA TELEMETRY ===")
    print(f"Decisions: {decisions}")
    if lats:
        sl = sorted(lats)
        print(f"Scan latency (n={len(sl)}): p50={sl[len(sl)//2]:.1f}ms p95={sl[int(len(sl)*0.95)]:.1f}ms total={sum(sl)/1000:.1f}s")
    blind_hits = sum(1 for ev in fired_events if int(ev.get("top_id") or -1) in blind_ids)
    all_r2_ids = set().union(*r2_prefetch.values()) if r2_prefetch else set()
    delta_hits = sum(1 for ev in fired_events if int(ev.get("top_id") or -1) not in all_r2_ids)
    print(f"Fired intuitions: {len(fired_events)} | Newly blind-trained domain items: {blind_hits} | Not in Run 2 Turn-0 prefetch (global): {delta_hits}")
    for ev in fired_events:
        tid = int(ev.get("top_id") or -1)
        src = "BLIND_DOMAIN" if tid in blind_ids else "CODING_CORE/R1"
        print(f"  INT #{tid:5d} [{ev.get('top_region'):9s}] {src:14s} ratio={ev.get('top_ratio')} | {ev.get('top_title')}")
    print(f"\nConscious verbs emitted: {len(verb_events)}")
    for ev in verb_events:
        print(f"  VERB op={ev.get('op')} attrs={ev.get('attrs')} returned_ids={ev.get('returned_ids')}")

    # Container leak check
    c_out = subprocess.check_output(
        ["docker", "ps", "-a", "--filter", "label=callosa-bench-session", "--format", "{{.ID}} {{.Image}} {{.Status}}"],
        text=True,
    ).strip()
    print("\n=== LEFTOVER CONTAINERS ===")
    print(c_out or "(NONE - 0 leaked!)")


if __name__ == "__main__":
    main()
