"""Offline evaluation of Tier 1 Neural Thalamus ONNX bundles on real Inkling-2-Mini traces.

Strictly read-only against `bench_results/` (SQLite opened with `?mode=ro`).
Outputs JSON summary to `thalamus_training/downloads/eval_inkling_offline.json`.
"""
from __future__ import annotations

import collections
import glob
import gzip
import json
import pathlib
import sqlite3
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from integration.neural_thalamus import ThalamusCandidateInput, Tier1OnnxScorer

DOWNLOADS = REPO_ROOT / "thalamus_training" / "downloads"
SEEDS_PATH = REPO_ROOT / "thalamus_training" / "seeds.jsonl.gz"
OOD_PARQUET = DOWNLOADS / "thalamus_gate_ood_test.parquet"
OUT_JSON = DOWNLOADS / "eval_inkling_offline.json"

INKLING_RUNS = ("inkling_injection_test", "inkling_prose_walk_test")
OOD_TASKS = frozenset({"configure-git-webserver", "mcmc-sampling-stan"})
TAUS = (0.25, 0.35, 0.45, 0.50)
LOOP_TAU = 0.65
LOOP_MIN_STREAK = 2


def prf_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def open_sqlite_ro(db_path: pathlib.Path) -> sqlite3.Connection | None:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    uri = f"file:{db_path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    return con


def load_items_ro(db_path: pathlib.Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    con = open_sqlite_ro(db_path)
    if con is None:
        return out
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "items" not in tables:
            return out
        for row in con.execute("SELECT id, title, content, brain_region FROM items"):
            out[int(row["id"])] = {
                "title": str(row["title"] or ""),
                "content": str(row["content"] or ""),
                "region": str(row["brain_region"] or "neocortex").lower(),
            }
    finally:
        con.close()
    return out


def eval_part_a(scorers: dict[str, Tier1OnnxScorer]) -> dict[str, Any]:
    df = pd.read_parquet(OOD_PARQUET)
    inkling_clauses: set[tuple[str, str]] = set()
    with gzip.open(SEEDS_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rn = str(r.get("run_name") or r.get("source_run") or "")
            if "inkling" in rn.lower() and r.get("split") == "ood_test":
                inkling_clauses.add((str(r.get("task_id") or ""), str(r.get("clause") or "")))

    mask = df.apply(lambda row: (str(row["task_id"]), str(row["clause"])) in inkling_clauses, axis=1)
    sub = df[mask].copy().reset_index(drop=True)
    y_true = sub["action_label"].to_numpy()
    y_inj = (y_true == 2).astype(int)
    real_mask = (sub["example_type"] == "real_trace").to_numpy()
    hom_mask = (sub["example_type"] == "homonym_hard_neg").to_numpy()

    h_pred = (sub.loc[real_mask, "heuristic_decision"] == "fired").astype(int).to_numpy()
    heur_stats = prf_binary(y_inj[real_mask], h_pred)

    models_out: dict[str, Any] = {}
    for name, scorer in scorers.items():
        probs = []
        lats = []
        for i, row in sub.iterrows():
            cand = ThalamusCandidateInput(
                memory_id=int(row.get("mem_id", i) or i),
                brain=str(row.get("source_brain", "")),
                region=str(row["mem_region"]),
                title=str(row["mem_title"]),
                content=str(row["mem_content"]),
                normalized_ratio=float(row.get("heuristic_ratio", 0.0) or 0.0),
            )
            sc = scorer.score_one(str(row["task_goal"]), str(row["clause"]), cand)
            probs.append([sc.action_probs[0], sc.action_probs[1], sc.action_probs[2], sc.loop_prob])
            lats.append(sc.latency_ms)

        P = np.asarray(probs, dtype=np.float64)
        tau_results: dict[str, Any] = {}
        for tau in TAUS:
            pred = (P[:, 2] >= tau).astype(int)
            hom_fp = float(pred[hom_mask].mean() * 100.0) if hom_mask.any() else 0.0
            tau_results[f"{tau:.2f}"] = {
                "all": prf_binary(y_inj, pred),
                "real_trace": prf_binary(y_inj[real_mask], pred[real_mask]),
                "homonym_fp_pct": round(hom_fp, 2),
                "homonym_fp_count": int(pred[hom_mask].sum()),
                "homonym_total": int(hom_mask.sum()),
            }
        models_out[name] = {
            "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "by_tau": tau_results,
        }

    return {
        "n_total": int(len(sub)),
        "n_real_trace": int(real_mask.sum()),
        "n_homonym_hard_neg": int(hom_mask.sum()),
        "tasks": {str(k): int(v) for k, v in sub["task_id"].value_counts().to_dict().items()},
        "action_label_counts": {str(k): int(v) for k, v in sub["action_label"].value_counts().to_dict().items()},
        "heuristic_real_trace": heur_stats,
        "models": models_out,
    }


def eval_part_b(scorer: Tier1OnnxScorer) -> dict[str, Any]:
    runs_out: dict[str, Any] = {}
    all_fired: list[dict[str, Any]] = []
    all_ood_promoted_35: list[dict[str, Any]] = []
    all_ood_promoted_45: list[dict[str, Any]] = []

    for run in INKLING_RUNS:
        run_dir = REPO_ROOT / "bench_results" / run
        r3_dir = run_dir / "run3_callosa_locira"
        res_data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        task_prompts = {str(t["task_id"]): str(t.get("prompt") or "") for t in res_data.get("tasks", [])}

        req_to_task: dict[str, str] = {}
        pm_path = r3_dir / "proxy_metrics.jsonl"
        if pm_path.exists():
            for ln in pm_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if d.get("request_id") and d.get("task_id"):
                    req_to_task[str(d["request_id"])] = str(d["task_id"])

        perm_items = load_items_ro(r3_dir / "locira_home" / "permanent" / "brain.db")
        proj_items = load_items_ro(r3_dir / "project" / ".locira" / "memory.db")

        # Group events by request_id sorted by clause_index for loop hysteresis
        reqs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        total_scans = 0
        for fp in sorted(glob.glob(str(r3_dir / "traces" / "*.jsonl"))):
            with open(fp, "r", encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    ev = json.loads(ln)
                    if ev.get("event") == "subconscious_scan":
                        total_scans += 1
                        rid = str(ev.get("request_id") or pathlib.Path(fp).stem)
                        reqs[rid].append(ev)

        fired_records: list[dict[str, Any]] = []
        ood_below_tau_total = 0
        ood_below_tau_prom_35 = 0
        ood_below_tau_prom_45 = 0
        ood_below_tau_comp = 0
        ood_below_tau_irr = 0
        loop_stats_by_task: dict[str, dict[str, Any]] = collections.defaultdict(
            lambda: {"scans_scored": 0, "loop_hits": 0, "loop_streaks_ge2": 0, "max_loop_prob": 0.0, "max_streak": 0}
        )
        decision_counts: collections.Counter[str] = collections.Counter()

        for rid, evs in reqs.items():
            evs.sort(key=lambda e: int(e.get("clause_index") or 0))
            tid = req_to_task.get(rid, "unknown")
            tgoal = task_prompts.get(tid, tid)[:240]
            streak = 0
            streak_triggered = False

            for ev in evs:
                dec = str(ev.get("decision") or "unknown")
                decision_counts[dec] += 1
                top_id = ev.get("top_id")
                if dec == "no_candidates" or top_id is None:
                    streak = 0
                    continue
                top_brain = str(ev.get("top_brain") or "permanent").lower()
                item = proj_items.get(int(top_id)) if top_brain == "project" else perm_items.get(int(top_id))
                if item is None:
                    item = perm_items.get(int(top_id)) or proj_items.get(int(top_id))
                if item is None:
                    continue

                is_fired = dec == "fired"
                is_ood_below = (tid in OOD_TASKS) and (dec == "below_tau")

                # Score ALL fired events, ALL OOD below_tau events, plus all events for loop audit
                # (skipping non-OOD below_tau only if huge — here total Inkling scans are only ~3k!)
                cand = ThalamusCandidateInput(
                    memory_id=int(top_id),
                    brain=top_brain,
                    region=item["region"] or str(ev.get("top_region") or "neocortex"),
                    title=item["title"],
                    content=item["content"],
                    normalized_ratio=float(ev.get("top_ratio") or 0.0),
                )
                clause = str(ev.get("clause") or "")
                sc = scorer.score_one(tgoal, clause, cand)
                p_irr, p_comp, p_inj = sc.action_probs

                ts = loop_stats_by_task[tid]
                ts["scans_scored"] += 1
                if sc.loop_prob > ts["max_loop_prob"]:
                    ts["max_loop_prob"] = round(sc.loop_prob, 4)
                if sc.loop_prob >= LOOP_TAU:
                    ts["loop_hits"] += 1
                    streak += 1
                    if streak > ts["max_streak"]:
                        ts["max_streak"] = streak
                    if streak >= LOOP_MIN_STREAK and not streak_triggered:
                        ts["loop_streaks_ge2"] += 1
                        streak_triggered = True
                else:
                    streak = 0
                    streak_triggered = False

                if is_fired:
                    rec = {
                        "run": run,
                        "task_id": tid,
                        "is_ood_task": tid in OOD_TASKS,
                        "request_id": rid,
                        "clause_index": int(ev.get("clause_index") or 0),
                        "heur_ratio": round(float(ev.get("top_ratio") or 0.0), 3),
                        "mem_id": int(top_id),
                        "brain": top_brain,
                        "region": cand.region,
                        "title": cand.title[:110],
                        "clause": clause[:180].replace("\n", " "),
                        "p_irrel": round(p_irr, 4),
                        "p_compliant": round(p_comp, 4),
                        "p_inject": round(p_inj, 4),
                        "loop_prob": round(sc.loop_prob, 4),
                        "keep_35": p_inj >= 0.35,
                        "keep_45": p_inj >= 0.45,
                    }
                    fired_records.append(rec)
                    all_fired.append(rec)

                if is_ood_below:
                    ood_below_tau_total += 1
                    if p_inj >= 0.35:
                        ood_below_tau_prom_35 += 1
                        all_ood_promoted_35.append(
                            {
                                "run": run,
                                "task_id": tid,
                                "heur_ratio": round(float(ev.get("top_ratio") or 0.0), 3),
                                "mem_id": int(top_id),
                                "region": cand.region,
                                "title": cand.title[:110],
                                "clause": clause[:180].replace("\n", " "),
                                "p_inject": round(p_inj, 4),
                                "p_compliant": round(p_comp, 4),
                                "p_irrel": round(p_irr, 4),
                            }
                        )
                    elif p_comp >= p_irr:
                        ood_below_tau_comp += 1
                    else:
                        ood_below_tau_irr += 1
                    if p_inj >= 0.45:
                        ood_below_tau_prom_45 += 1
                        all_ood_promoted_45.append(
                            {
                                "run": run,
                                "task_id": tid,
                                "heur_ratio": round(float(ev.get("top_ratio") or 0.0), 3),
                                "mem_id": int(top_id),
                                "region": cand.region,
                                "title": cand.title[:110],
                                "clause": clause[:180].replace("\n", " "),
                                "p_inject": round(p_inj, 4),
                            }
                        )

        n_fired = len(fired_records)
        ood_fired = [r for r in fired_records if r["is_ood_task"]]
        runs_out[run] = {
            "total_scans": total_scans,
            "decision_counts": dict(decision_counts),
            "perm_db_items": len(perm_items),
            "proj_db_items": len(proj_items),
            "fired_total": n_fired,
            "fired_keep_35": sum(1 for r in fired_records if r["keep_35"]),
            "fired_block_35": sum(1 for r in fired_records if not r["keep_35"]),
            "fired_keep_45": sum(1 for r in fired_records if r["keep_45"]),
            "fired_block_45": sum(1 for r in fired_records if not r["keep_45"]),
            "ood_fired_total": len(ood_fired),
            "ood_fired_keep_35": sum(1 for r in ood_fired if r["keep_35"]),
            "ood_fired_keep_45": sum(1 for r in ood_fired if r["keep_45"]),
            "ood_below_tau_resolved": ood_below_tau_total,
            "ood_below_tau_promoted_35": ood_below_tau_prom_35,
            "ood_below_tau_promoted_45": ood_below_tau_prom_45,
            "ood_below_tau_skip_compliant": ood_below_tau_comp,
            "ood_below_tau_skip_irrel": ood_below_tau_irr,
            "loop_by_task": dict(loop_stats_by_task),
            "fired_records": fired_records,
        }

    # Summarize combined
    ood_fired_all = [r for r in all_fired if r["is_ood_task"]]
    blocked_35_sorted = sorted([r for r in all_fired if not r["keep_35"]], key=lambda x: x["p_inject"])
    kept_35_sorted = sorted([r for r in all_fired if r["keep_35"]], key=lambda x: x["p_inject"], reverse=True)
    promoted_45_sorted = sorted(all_ood_promoted_45, key=lambda x: x["p_inject"], reverse=True)
    promoted_35_sorted = sorted(all_ood_promoted_35, key=lambda x: x["p_inject"], reverse=True)

    return {
        "combined_fired_total": len(all_fired),
        "combined_fired_keep_35": sum(1 for r in all_fired if r["keep_35"]),
        "combined_fired_block_35": sum(1 for r in all_fired if not r["keep_35"]),
        "combined_fired_keep_45": sum(1 for r in all_fired if r["keep_45"]),
        "combined_fired_block_45": sum(1 for r in all_fired if not r["keep_45"]),
        "combined_ood_fired_total": len(ood_fired_all),
        "combined_ood_fired_keep_35": sum(1 for r in ood_fired_all if r["keep_35"]),
        "combined_ood_fired_keep_45": sum(1 for r in ood_fired_all if r["keep_45"]),
        "combined_ood_below_tau_resolved": sum(r["ood_below_tau_resolved"] for r in runs_out.values()),
        "combined_ood_below_tau_promoted_35": len(all_ood_promoted_35),
        "combined_ood_below_tau_promoted_45": len(all_ood_promoted_45),
        "top_blocked_fires": blocked_35_sorted[:10],
        "top_kept_fires": kept_35_sorted[:10],
        "top_ood_promoted": (promoted_45_sorted if len(promoted_45_sorted) >= 8 else promoted_35_sorted)[:10],
        "runs": runs_out,
    }


def main() -> None:
    nano = Tier1OnnxScorer(DOWNLOADS / "tier1_nano_int8.zip", threads=4)
    nano_en = Tier1OnnxScorer(DOWNLOADS / "tier1_nano_en_int8.zip", threads=4)
    nano.load()
    nano_en.load()

    print("=== Part A: Labeled Inkling OOD Subset ===")
    part_a = eval_part_a({"tier1_nano_int8": nano, "tier1_nano_en_int8": nano_en})
    print(
        f"n={part_a['n_total']} (real_trace={part_a['n_real_trace']}, "
        f"homonym_hard_neg={part_a['n_homonym_hard_neg']}), tasks={part_a['tasks']}"
    )
    h = part_a["heuristic_real_trace"]
    print(f"Heuristic (real_trace): P={h['precision']:.3f} R={h['recall']:.3f} F1={h['f1']:.3f} (TP={h['tp']} FP={h['fp']} FN={h['fn']})")
    for mname, md in part_a["models"].items():
        print(f"Model: {mname} (p50={md['latency_p50_ms']}ms, p95={md['latency_p95_ms']}ms)")
        for tau, st in md["by_tau"].items():
            a = st["all"]
            rt = st["real_trace"]
            print(
                f"  tau={tau}: ALL P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f} "
                f"| real P={rt['precision']:.3f} R={rt['recall']:.3f} F1={rt['f1']:.3f} "
                f"| hom_fp={st['homonym_fp_pct']:.1f}% ({st['homonym_fp_count']}/{st['homonym_total']})"
            )

    print("\n=== Part B: Full Forensic Replay of Real Inkling Runs ===")
    part_b = eval_part_b(nano)
    print(
        f"Heuristic fired: {part_b['combined_fired_total']} total "
        f"| Tier1 keep@0.35={part_b['combined_fired_keep_35']} (blocked {part_b['combined_fired_block_35']}) "
        f"| keep@0.45={part_b['combined_fired_keep_45']} (blocked {part_b['combined_fired_block_45']})"
    )
    print(
        f"Strictly OOD-task fired: {part_b['combined_ood_fired_total']} "
        f"| keep@0.35={part_b['combined_ood_fired_keep_35']} "
        f"| keep@0.45={part_b['combined_ood_fired_keep_45']}"
    )
    print(
        f"Strictly OOD-task below_tau: {part_b['combined_ood_below_tau_resolved']} resolved "
        f"| Tier1 promoted@0.35={part_b['combined_ood_below_tau_promoted_35']} "
        f"| promoted@0.45={part_b['combined_ood_below_tau_promoted_45']}"
    )
    for run, rd in part_b["runs"].items():
        print(f"\n  [{run}] scans={rd['total_scans']} fired={rd['fired_total']} keep@0.35={rd['fired_keep_35']} keep@0.45={rd['fired_keep_45']}")
        for tid, ls in rd["loop_by_task"].items():
            print(
                f"    loop[{tid}]: scored={ls['scans_scored']} hits>={LOOP_TAU}={ls['loop_hits']} "
                f"streaks>={LOOP_MIN_STREAK}={ls['loop_streaks_ge2']} max_p={ls['max_loop_prob']:.3f} max_streak={ls['max_streak']}"
            )

    print("\n  Top Blocked Heuristic Fires (lowest p_inject):")
    for r in part_b["top_blocked_fires"][:6]:
        print(
            f"    [{r['run']} | {r['task_id']}] p_inj={r['p_inject']:.3f} (irr={r['p_irrel']:.2f}, comp={r['p_compliant']:.2f}) "
            f"title={r['title']!r} | clause={r['clause'][:95]!r}"
        )

    print("\n  Top Kept Heuristic Fires (highest p_inject):")
    for r in part_b["top_kept_fires"][:6]:
        print(
            f"    [{r['run']} | {r['task_id']}] p_inj={r['p_inject']:.3f} (irr={r['p_irrel']:.2f}, comp={r['p_compliant']:.2f}) "
            f"title={r['title']!r} | clause={r['clause'][:95]!r}"
        )

    print("\n  Top OOD below_tau Promoted by Tier 1:")
    for r in part_b["top_ood_promoted"][:6]:
        print(
            f"    [{r['run']} | {r['task_id']}] heur={r['heur_ratio']:.3f} p_inj={r['p_inject']:.3f} "
            f"title={r['title']!r} | clause={r['clause'][:95]!r}"
        )

    out = {"part_a_labeled_ood": part_a, "part_b_forensic_replay": part_b}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    nano.close()
    nano_en.close()


if __name__ == "__main__":
    main()
