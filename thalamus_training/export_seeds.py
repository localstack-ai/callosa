#!/usr/bin/env python3
"""Read-only seed extractor for the Callosa 3-track Neural Thalamus & Agent LoRA pipeline.

Reads ONLY:
  - bench_results/*/results.json
  - bench_results/*/run3_callosa_locira/proxy_metrics.jsonl
  - bench_results/*/run3_callosa_locira/traces/*.jsonl
  - bench_results/*/run3_callosa_locira/{locira_home/permanent/brain.db,project/.locira/memory.db} (mode=ro)
  - bench_results/tb2_20_domain_study/domain_warm_brain/permanent/brain.db (mode=ro)
  - bench_results/multi_brains/*/*_memories.jsonl

Never touches .bench_cache/terminal-bench-2/, ~/.hermes, ~/.locira, configs/default.toml,
or any running process/container. Uses Python stdlib only.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import pathlib
import random
import re
import sqlite3
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_RESULTS = ROOT / "bench_results"
OUT_DIR = pathlib.Path(__file__).resolve().parent
OUT_SEEDS = OUT_DIR / "seeds.jsonl.gz"
OUT_MANIFEST = OUT_DIR / "split_manifest.json"
FALLBACK_PERMANENT_DB = BENCH_RESULTS / "tb2_20_domain_study" / "domain_warm_brain" / "permanent" / "brain.db"

SEED = 20261220

# Strict deterministic anti-leakage split boundaries (disjoint task_id, repo, and domain families)
TRAIN_TASKS = frozenset({
    # 12 TB2 tasks
    "bn-fit-modify",
    "build-cython-ext",
    "chess-best-move",
    "dna-assembly",
    "extract-moves-from-video",
    "feal-differential-cryptanalysis",
    "feal-linear-cryptanalysis",
    "log-summary-date-ranges",
    "portfolio-optimization",
    "protein-assembly",
    "train-fasttext",
    "video-processing",
    # 5 SWE-bench django repo tasks
    "django__django-11885",
    "django__django-12155",
    "django__django-12325",
    "django__django-12406",
    "django__django-12713",
})

VAL_TASKS = frozenset({
    "cancel-async-tasks",
    "constraints-scheduling",
    "fix-code-vulnerability",
    "llm-inference-batching-scheduler",
})

OOD_TEST_TASKS = frozenset({
    # 4 TB2 tasks
    "configure-git-webserver",
    "mcmc-sampling-stan",
    "model-extraction-relu-logits",
    "sparql-university",
    # 5 SWE-bench sphinx repo tasks (unseen repo)
    "sphinx-doc__sphinx-7590",
    "sphinx-doc__sphinx-7748",
    "sphinx-doc__sphinx-8035",
    "sphinx-doc__sphinx-9461",
    "sphinx-doc__sphinx-10673",
})

TRAIN_DOMAINS = frozenset({
    "coding-core-v1",
    "electronics-diy-v1",
    "chemistry-core-v1",
    "frontend-ui-v1",
    "dfm-3dprint-v1",
})
VAL_DOMAINS = frozenset({"cad-cadquery-v1"})
OOD_TEST_DOMAINS = frozenset({"machining-toolmaker-v1", "ham-rf-antenna-v1"})

DOMAIN_MEMORY_CAPS = {
    "coding-core-v1": 1200,
    "electronics-diy-v1": 1200,
    "chemistry-core-v1": 1200,
    "frontend-ui-v1": 1200,
    "dfm-3dprint-v1": 490,
    "cad-cadquery-v1": 600,
    "machining-toolmaker-v1": 600,
    "ham-rf-antenna-v1": 600,
}

# Stratification caps for lower-priority below_tau trace scans (all fired/cooldown/budget/dedup
# and borderline below_tau >= 0.65 are kept 100%).
MAX_LOW_TAU_RATIO_BELOW_065_PER_SPLIT = {"train": 3500, "val": 1200, "ood_test": 1200}
MAX_LONG_REASONING_WINDOW_EXTRA_PER_SPLIT = {"train": 1000, "val": 350, "ood_test": 350}
MAX_GRAPH_PAIRS_PER_SPLIT = {"train": 1200, "val": 250, "ood_test": 250}

# Assert disjointness up front
assert not (TRAIN_TASKS & VAL_TASKS), f"Overlap train/val tasks: {TRAIN_TASKS & VAL_TASKS}"
assert not (TRAIN_TASKS & OOD_TEST_TASKS), f"Overlap train/ood tasks: {TRAIN_TASKS & OOD_TEST_TASKS}"
assert not (VAL_TASKS & OOD_TEST_TASKS), f"Overlap val/ood tasks: {VAL_TASKS & OOD_TEST_TASKS}"
assert not (TRAIN_DOMAINS & VAL_DOMAINS), "Overlap train/val domains"
assert not (TRAIN_DOMAINS & OOD_TEST_DOMAINS), "Overlap train/ood domains"
assert not (VAL_DOMAINS & OOD_TEST_DOMAINS), "Overlap val/ood domains"

_WS_RE = re.compile(r"\s+")
_NORM_TITLE_RE = re.compile(r"[^a-z0-9]+")


def clean_ws(text: str, max_chars: int | None = None) -> str:
    s = _WS_RE.sub(" ", (text or "").strip())
    if max_chars is not None and len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."
    return s


def norm_text_key(text: str) -> str:
    return _NORM_TITLE_RE.sub(" ", (text or "").lower()).strip()


def content_sha256(text: str) -> str:
    return hashlib.sha256(norm_text_key(text).encode("utf-8")).hexdigest()[:24]


def assign_task_split(task_id: str) -> str | None:
    if task_id in TRAIN_TASKS:
        return "train"
    if task_id in VAL_TASKS:
        return "val"
    if task_id in OOD_TEST_TASKS:
        return "ood_test"
    return None


def assign_domain_split(domain_name: str) -> str | None:
    if domain_name in TRAIN_DOMAINS:
        return "train"
    if domain_name in VAL_DOMAINS:
        return "val"
    if domain_name in OOD_TEST_DOMAINS:
        return "ood_test"
    return None


def infer_source_brain(warm_brain: str, top_brain: str, run_name: str) -> str:
    wb = (warm_brain or "").strip()
    if wb:
        base = os.path.basename(wb.rstrip("/"))
        if base in ("coding-core-v1", "domain_warm_brain"):
            return base
        return base
    rn = run_name.lower()
    if "coder" in rn or "swebench" in rn or "inner_voice" in rn:
        return "coding-core-v1"
    if "domain_study" in rn or "official_timeouts" in rn:
        return "domain_warm_brain"
    return top_brain or "run_local_brain"


def infer_task_domain_group(task_meta: dict[str, Any], suite: str, task_id: str) -> str:
    if suite == "swebench-verified-mini" or "__" in task_id:
        repo = task_id.split("__", 1)[0] if "__" in task_id else "swebench"
        return f"swebench:{repo}"
    cat = (task_meta.get("category") or "").strip().lower()
    if cat:
        return f"tb2:{cat}"
    return "tb2:general"


def open_sqlite_ro(db_path: pathlib.Path) -> sqlite3.Connection | None:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    try:
        uri = f"file:{db_path.resolve()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        con.row_factory = sqlite3.Row
        return con
    except sqlite3.Error as exc:
        print(f"  [warn] could not open DB read-only {db_path}: {exc}", file=sys.stderr)
        return None


def load_db_index(db_path: pathlib.Path) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Load items + lessons stage + top outgoing edges from a Locira SQLite DB (read-only)."""
    items: dict[int, dict[str, Any]] = {}
    edges_by_src: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    con = open_sqlite_ro(db_path)
    if con is None:
        return items, edges_by_src
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "items" not in tables:
            return items, edges_by_src
        has_lessons = "lessons" in tables
        item_cols = {r[1] for r in cur.execute("PRAGMA table_info(items)").fetchall()}
        select_cols = [
            "i.id",
            "i.kind" if "kind" in item_cols else "'' AS kind",
            "i.title" if "title" in item_cols else "'' AS title",
            "i.content" if "content" in item_cols else "'' AS content",
            "i.content_hash" if "content_hash" in item_cols else "'' AS content_hash",
            "i.brain_region" if "brain_region" in item_cols else "'neocortex' AS brain_region",
            "i.trust_score" if "trust_score" in item_cols else "0.85 AS trust_score",
            "i.quarantined" if "quarantined" in item_cols else "0 AS quarantined",
            "i.deleted_at" if "deleted_at" in item_cols else "NULL AS deleted_at",
        ]
        if has_lessons:
            query = f"SELECT {', '.join(select_cols)}, l.stage AS stage FROM items i LEFT JOIN lessons l ON l.item_id = i.id"
        else:
            query = f"SELECT {', '.join(select_cols)}, NULL AS stage FROM items i"
        for row in cur.execute(query):
            title = row["title"] or ""
            content = row["content"] or ""
            if not title and not content:
                continue
            chash = row["content_hash"] or content_sha256(f"{title} {content}")
            items[int(row["id"])] = {
                "id": int(row["id"]),
                "kind": row["kind"] or "",
                "title": clean_ws(title),
                "content": clean_ws(content, max_chars=1400),
                "content_hash": str(chash),
                "norm_title": norm_text_key(title),
                "region": (row["brain_region"] or "neocortex").lower(),
                "trust_score": float(row["trust_score"]) if row["trust_score"] is not None else 0.85,
                "stage": (row["stage"] or ("graduated" if (row["trust_score"] or 0.0) >= 0.8 else "candidate")),
                "quarantined": bool(row["quarantined"]),
                "deleted": row["deleted_at"] is not None,
            }

        if "edges" in tables:
            edge_cols = {r[1] for r in cur.execute("PRAGMA table_info(edges)").fetchall()}
            vu_filter = "WHERE valid_until IS NULL" if "valid_until" in edge_cols else ""
            raw_edges: dict[int, list[tuple[float, int, str]]] = collections.defaultdict(list)
            for row in cur.execute(f"SELECT src_id, dst_id, rel, weight FROM edges {vu_filter}"):
                src_id, dst_id = int(row["src_id"]), int(row["dst_id"])
                if src_id in items and dst_id in items and src_id != dst_id:
                    rel = (row["rel"] or "related_to").lower()
                    w = float(row["weight"]) if row["weight"] is not None else 0.5
                    # Prefer causal/fix/support links for [walk #ID] synthesis
                    rel_boost = 0.25 if rel in {"fixes", "fixed_by", "caused_by", "supports", "prevents", "supersedes", "depends_on"} else 0.0
                    raw_edges[src_id].append((w + rel_boost, dst_id, rel))
            for src_id, elist in raw_edges.items():
                elist.sort(key=lambda t: t[0], reverse=True)
                top = []
                seen_dst = set()
                for score, dst_id, rel in elist:
                    if dst_id in seen_dst:
                        continue
                    seen_dst.add(dst_id)
                    nb = items[dst_id]
                    if nb["deleted"] or nb["quarantined"]:
                        continue
                    top.append({
                        "id": dst_id,
                        "rel": rel,
                        "score": round(score, 4),
                        "title": nb["title"],
                        "region": nb["region"],
                        "content_preview": clean_ws(nb["content"], max_chars=260),
                        "content_hash": nb["content_hash"],
                    })
                    if len(top) >= 3:
                        break
                if top:
                    edges_by_src[src_id] = top
    except sqlite3.Error as exc:
        print(f"  [warn] SQLite query error on {db_path}: {exc}", file=sys.stderr)
    finally:
        con.close()
    return items, edges_by_src


def extract_trace_scans(rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fallback_items, fallback_edges = load_db_index(FALLBACK_PERMANENT_DB) if FALLBACK_PERMANENT_DB.exists() else ({}, {})
    run_dirs = sorted(BENCH_RESULTS.glob("*/run3_callosa_locira"))
    stats: dict[str, Any] = {
        "run_dirs_found": len(run_dirs),
        "trace_files_read": 0,
        "total_scan_events": 0,
        "candidate_scan_events": 0,
        "resolved_scan_events": 0,
        "unresolved_scan_events": 0,
        "skipped_unassigned_task": 0,
        "skipped_no_request_map": 0,
        "dedup_dropped": 0,
        "per_run": {},
        "raw_decisions": collections.Counter(),
    }

    priority_records: list[dict[str, Any]] = []  # fired, cooldown, budget, dedup, below_tau >= 0.65
    low_tau_pool: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood_test": []}
    long_window_pool: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood_test": []}
    seen_keys: set[tuple[str, str, str, str]] = set()

    for run3_dir in run_dirs:
        run_dir = run3_dir.parent
        run_name = run_dir.name
        results_json = run_dir / "results.json"
        pm_path = run3_dir / "proxy_metrics.jsonl"
        traces_dir = run3_dir / "traces"
        if not results_json.exists() or not pm_path.exists() or not traces_dir.is_dir():
            continue

        with results_json.open("r", encoding="utf-8") as fh:
            res = json.load(fh)
        meta = res.get("meta", {})
        suite = str(meta.get("suite") or "unknown")
        model = str(meta.get("model") or "unknown")
        warm_brain = str(meta.get("warm_brain") or "")

        task_info: dict[str, dict[str, Any]] = {}
        for t in res.get("tasks", []):
            if not isinstance(t, dict) or "task_id" not in t:
                continue
            tid = str(t["task_id"])
            task_info[tid] = {
                "short_goal": clean_ws(str(t.get("prompt") or ""), max_chars=320),
                "category": str(t.get("category") or ""),
                "tags": list(t.get("tags") or []),
                "domain_group": infer_task_domain_group(t, suite, tid),
            }

        req_to_task: dict[str, str] = {}
        with pm_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rid = rec.get("request_id")
                tid = rec.get("task_id")
                if rid and tid:
                    req_to_task[str(rid)] = str(tid)

        perm_db = run3_dir / "locira_home" / "permanent" / "brain.db"
        proj_db = run3_dir / "project" / ".locira" / "memory.db"
        perm_items, perm_edges = load_db_index(perm_db)
        proj_items, proj_edges = load_db_index(proj_db)

        run_scans = 0
        run_cands = 0
        run_resolved = 0
        run_files = 0

        for tf in sorted(traces_dir.glob("*.jsonl")):
            run_files += 1
            stats["trace_files_read"] += 1
            events: list[dict[str, Any]] = []
            with tf.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("event") == "subconscious_scan":
                        events.append(ev)

            if not events:
                continue
            events.sort(key=lambda e: int(e.get("clause_index") or 0))
            prev_clauses_by_req: dict[str, collections.deque[str]] = collections.defaultdict(
                lambda: collections.deque(maxlen=3)
            )

            for ev in events:
                stats["total_scan_events"] += 1
                run_scans += 1
                dec = str(ev.get("decision") or "unknown")
                stats["raw_decisions"][dec] += 1
                clause = clean_ws(str(ev.get("clause") or ""), max_chars=700)
                rid = str(ev.get("request_id") or tf.stem)
                prev_win = list(prev_clauses_by_req[rid])
                if clause:
                    prev_clauses_by_req[rid].append(clean_ws(clause, max_chars=260))

                top_id = ev.get("top_id")
                if dec == "no_candidates" or top_id is None:
                    continue
                stats["candidate_scan_events"] += 1
                run_cands += 1

                tid = req_to_task.get(rid)
                if not tid:
                    stats["skipped_no_request_map"] += 1
                    continue
                split = assign_task_split(tid)
                if split is None:
                    stats["skipped_unassigned_task"] += 1
                    continue

                try:
                    iid = int(top_id)
                except (TypeError, ValueError):
                    stats["unresolved_scan_events"] += 1
                    continue

                top_brain = str(ev.get("top_brain") or "permanent").lower()
                item = None
                neighbors: list[dict[str, Any]] = []
                if top_brain == "project":
                    item = proj_items.get(iid)
                    neighbors = proj_edges.get(iid, [])
                if item is None:
                    item = perm_items.get(iid)
                    neighbors = perm_edges.get(iid, [])
                if item is None:
                    item = fallback_items.get(iid)
                    neighbors = fallback_edges.get(iid, [])

                if item is None:
                    stats["unresolved_scan_events"] += 1
                    continue

                stats["resolved_scan_events"] += 1
                run_resolved += 1

                dedup_key = (split, tid, norm_text_key(clause)[:160], item["content_hash"])
                if dedup_key in seen_keys:
                    stats["dedup_dropped"] += 1
                    continue
                seen_keys.add(dedup_key)

                tmeta = task_info.get(tid, {"short_goal": "", "category": "", "tags": [], "domain_group": f"suite:{suite}"})
                top_ratio = float(ev.get("top_ratio") or 0.0)
                clause_idx = int(ev.get("clause_index") or 0)
                src_brain = infer_source_brain(warm_brain, top_brain, run_name)

                seed_rec = {
                    "record_type": "trace_scan",
                    "split": split,
                    "run_name": run_name,
                    "suite": suite,
                    "model": model,
                    "task_id": tid,
                    "domain_group": tmeta["domain_group"],
                    "source_brain": src_brain,
                    "top_brain": top_brain,
                    "task_goal": tmeta["short_goal"],
                    "task_category": tmeta["category"],
                    "request_id": rid,
                    "clause_index": clause_idx,
                    "clause": clause,
                    "prev_clauses": prev_win,
                    "grounded_query": clean_ws(str(ev.get("grounded_query") or ""), max_chars=700),
                    "heuristic_decision": dec,
                    "heuristic_ratio": round(top_ratio, 4),
                    "latency_ms": float(ev.get("latency_ms") or 0.0),
                    "memory": {
                        "id": item["id"],
                        "region": item["region"] or str(ev.get("top_region") or "neocortex").lower(),
                        "kind": item["kind"],
                        "title": item["title"] or clean_ws(str(ev.get("top_title") or "")),
                        "content": item["content"],
                        "content_hash": item["content_hash"],
                        "norm_title": item["norm_title"],
                        "trust_score": item["trust_score"],
                        "stage": item["stage"],
                    },
                    "graph_neighbors": neighbors,
                }

                if dec in {"fired", "cooldown", "budget", "dedup"} or top_ratio >= 0.65:
                    priority_records.append(seed_rec)
                elif clause_idx >= 8 and len(prev_win) >= 2:
                    long_window_pool[split].append(seed_rec)
                else:
                    low_tau_pool[split].append(seed_rec)

        stats["per_run"][run_name] = {
            "files": run_files,
            "scans": run_scans,
            "candidate_scans": run_cands,
            "resolved": run_resolved,
            "warm_brain": os.path.basename(warm_brain.rstrip("/")) if warm_brain else "",
        }

    # Deterministic stratified subsample of low_tau and long_window pools
    kept = list(priority_records)
    for split in ("train", "val", "ood_test"):
        lw = long_window_pool[split]
        rng.shuffle(lw)
        kept.extend(lw[: MAX_LONG_REASONING_WINDOW_EXTRA_PER_SPLIT[split]])

        lt = low_tau_pool[split]
        rng.shuffle(lt)
        kept.extend(lt[: MAX_LOW_TAU_RATIO_BELOW_065_PER_SPLIT[split]])

    stats["raw_decisions"] = dict(stats["raw_decisions"])
    stats["resolution_rate_pct"] = round(
        100.0 * stats["resolved_scan_events"] / max(1, stats["candidate_scan_events"]), 2
    )
    stats["priority_kept"] = len(priority_records)
    stats["final_trace_scans_before_leak_filter"] = len(kept)
    return kept, stats


def extract_multi_brain_pools(rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    mb_dir = BENCH_RESULTS / "multi_brains"
    if not mb_dir.is_dir():
        return records, counts

    for d in sorted(mb_dir.iterdir()):
        if not d.is_dir():
            continue
        domain = d.name
        mem_path = d / f"{domain}_memories.jsonl"
        if not mem_path.exists():
            continue
        split = assign_domain_split(domain)
        if split is None:
            continue
        cap = DOMAIN_MEMORY_CAPS.get(domain, 600)
        seen_hashes: set[str] = set()
        rows: list[dict[str, Any]] = []
        with mem_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                title = clean_ws(str(rec.get("title") or ""))
                content = clean_ws(str(rec.get("content") or ""), max_chars=1200)
                if not title or len(content) < 30:
                    continue
                chash = content_sha256(f"{title} {content}")
                if chash in seen_hashes:
                    continue
                seen_hashes.add(chash)
                rows.append({
                    "record_type": "brain_memory",
                    "split": split,
                    "task_id": "",
                    "domain_group": domain,
                    "source_brain": domain,
                    "memory": {
                        "id": abs(int(chash[:8], 16)),
                        "region": str(rec.get("brain_region") or "neocortex").lower(),
                        "kind": str(rec.get("kind") or "note").lower(),
                        "title": title,
                        "content": content,
                        "content_hash": chash,
                        "norm_title": norm_text_key(title),
                        "tags": list(rec.get("tags") or [])[:8],
                    },
                })
        rng.shuffle(rows)
        sampled = rows[:cap]
        records.extend(sampled)
        counts[domain] = len(sampled)
    return records, counts


def extract_graph_pairs(
    rng: random.Random,
    ood_hashes: set[str],
    ood_titles: set[str],
    val_hashes: set[str],
    train_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract linked (root_memory, rel, neighbor_memory) pairs for Track 3 [walk #ID] synthesis."""
    pairs_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "ood_test": []}
    if not FALLBACK_PERMANENT_DB.exists():
        return [], {}
    items, edges_by_src = load_db_index(FALLBACK_PERMANENT_DB)

    all_srcs = list(edges_by_src.keys())
    rng.shuffle(all_srcs)
    for src_id in all_srcs:
        src = items[src_id]
        if src["deleted"] or src["quarantined"] or len(src["content"]) < 40:
            continue
        shash = src["content_hash"]
        stitle = src["norm_title"]
        nb = edges_by_src[src_id][0]
        nhash = nb["content_hash"]
        src_split: str | None = None
        if shash in ood_hashes or stitle in ood_titles:
            src_split = "ood_test"
        elif shash in val_hashes:
            src_split = "val"
        elif shash in train_hashes:
            src_split = "train"

        nb_split: str | None = None
        if nhash in ood_hashes or norm_text_key(nb["title"]) in ood_titles:
            nb_split = "ood_test"
        elif nhash in val_hashes:
            nb_split = "val"
        elif nhash in train_hashes:
            nb_split = "train"

        # Drop any cross-split edge so neither root nor neighbor ever leaks across splits
        if src_split is not None and nb_split is not None and src_split != nb_split:
            continue
        if src_split is not None:
            target_split = src_split
        elif nb_split is not None:
            target_split = nb_split
        else:
            # Assign unseen background graph pairs deterministically by hash (75/12.5/12.5)
            bucket = int(shash[:4], 16) % 16
            if bucket < 12:
                target_split = "train"
            elif bucket < 14:
                target_split = "val"
            else:
                target_split = "ood_test"

        if len(pairs_by_split[target_split]) >= MAX_GRAPH_PAIRS_PER_SPLIT[target_split]:
            if all(len(pairs_by_split[s]) >= MAX_GRAPH_PAIRS_PER_SPLIT[s] for s in pairs_by_split):
                break
            continue

        pairs_by_split[target_split].append({
            "record_type": "graph_pair",
            "split": target_split,
            "task_id": "",
            "domain_group": "domain_warm_brain_graph",
            "source_brain": "domain_warm_brain",
            "root_memory": {
                "id": src["id"],
                "region": src["region"],
                "kind": src["kind"],
                "title": src["title"],
                "content": src["content"],
                "content_hash": src["content_hash"],
                "norm_title": src["norm_title"],
            },
            "rel": nb["rel"],
            "neighbor_memory": {
                "id": nb["id"],
                "region": nb["region"],
                "title": nb["title"],
                "content": nb["content_preview"],
                "content_hash": nb["content_hash"],
            },
        })

    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for sp, lst in pairs_by_split.items():
        out.extend(lst)
        counts[sp] = len(lst)
    return out, counts


def enforce_anti_leakage(
    trace_scans: list[dict[str, Any]],
    brain_mems: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    ood_hashes: set[str] = set()
    ood_titles: set[str] = set()
    for r in trace_scans:
        if r["split"] == "ood_test":
            ood_hashes.add(r["memory"]["content_hash"])
            if len(r["memory"]["norm_title"]) >= 12:
                ood_titles.add(r["memory"]["norm_title"])
    for r in brain_mems:
        if r["split"] == "ood_test":
            ood_hashes.add(r["memory"]["content_hash"])
            if len(r["memory"]["norm_title"]) >= 12:
                ood_titles.add(r["memory"]["norm_title"])

    dropped_trace = 0
    clean_trace: list[dict[str, Any]] = []
    for r in trace_scans:
        if r["split"] != "ood_test":
            if r["memory"]["content_hash"] in ood_hashes or (
                len(r["memory"]["norm_title"]) >= 12 and r["memory"]["norm_title"] in ood_titles
            ):
                dropped_trace += 1
                continue
        clean_trace.append(r)

    dropped_brain = 0
    clean_brain: list[dict[str, Any]] = []
    for r in brain_mems:
        if r["split"] != "ood_test":
            if r["memory"]["content_hash"] in ood_hashes or (
                len(r["memory"]["norm_title"]) >= 12 and r["memory"]["norm_title"] in ood_titles
            ):
                dropped_brain += 1
                continue
        clean_brain.append(r)

    # Also collect val hashes so graph pairs don't leak val <-> train
    val_hashes = {r["memory"]["content_hash"] for r in clean_trace + clean_brain if r["split"] == "val"}
    train_hashes = {r["memory"]["content_hash"] for r in clean_trace + clean_brain if r["split"] == "train"}

    leak_stats = {
        "ood_protected_hashes": len(ood_hashes),
        "ood_protected_titles": len(ood_titles),
        "dropped_train_val_trace_scans": dropped_trace,
        "dropped_train_val_brain_mems": dropped_brain,
        "val_hashes": val_hashes,
        "train_hashes": train_hashes,
        "ood_hashes": ood_hashes,
        "ood_titles": ood_titles,
    }
    return clean_trace, clean_brain, leak_stats


def main() -> None:
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Extracting real trace scans from bench_results/*/run3_callosa_locira/ (read-only)...")
    trace_scans, trace_stats = extract_trace_scans(rng)
    print(
        f"  scans={trace_stats['total_scan_events']}, cands={trace_stats['candidate_scan_events']}, "
        f"resolved={trace_stats['resolved_scan_events']} ({trace_stats['resolution_rate_pct']}%), "
        f"kept_before_leak={len(trace_scans)}"
    )

    print("Extracting multi-brain memory pools...")
    brain_mems, brain_counts = extract_multi_brain_pools(rng)
    print(f"  multi-brain memories sampled: {sum(brain_counts.values())} -> {brain_counts}")

    print("Enforcing strict anti-leakage filters against ood_test memories...")
    clean_trace, clean_brain, leak_stats = enforce_anti_leakage(trace_scans, brain_mems)
    print(
        f"  dropped_trace={leak_stats['dropped_train_val_trace_scans']}, "
        f"dropped_brain={leak_stats['dropped_train_val_brain_mems']}"
    )

    print("Extracting graph-linked pairs for Track 3 [walk #ID] synthesis...")
    graph_pairs, graph_counts = extract_graph_pairs(
        rng,
        ood_hashes=leak_stats["ood_hashes"],
        ood_titles=leak_stats["ood_titles"],
        val_hashes=leak_stats["val_hashes"],
        train_hashes=leak_stats["train_hashes"],
    )
    print(f"  graph pairs: {graph_counts}")

    all_records = clean_trace + clean_brain + graph_pairs

    # Strict final assertions
    tasks_by_split: dict[str, set[str]] = collections.defaultdict(set)
    domains_by_split: dict[str, set[str]] = collections.defaultdict(set)
    hashes_by_split: dict[str, set[str]] = collections.defaultdict(set)
    counts_by_split_type: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    ood_source_brain_counts: dict[str, int] = collections.Counter()
    trace_dec_by_split: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    for r in all_records:
        sp = r["split"]
        rt = r["record_type"]
        counts_by_split_type[sp][rt] += 1
        if r.get("task_id"):
            tasks_by_split[sp].add(r["task_id"])
        if rt == "brain_memory":
            domains_by_split[sp].add(r["domain_group"])
            hashes_by_split[sp].add(r["memory"]["content_hash"])
        elif rt == "trace_scan":
            hashes_by_split[sp].add(r["memory"]["content_hash"])
            trace_dec_by_split[sp][r["heuristic_decision"]] += 1
            if sp == "ood_test":
                ood_source_brain_counts[r["source_brain"]] += 1
        elif rt == "graph_pair":
            hashes_by_split[sp].add(r["root_memory"]["content_hash"])

    assert not (tasks_by_split["train"] & tasks_by_split["val"])
    assert not (tasks_by_split["train"] & tasks_by_split["ood_test"])
    assert not (tasks_by_split["val"] & tasks_by_split["ood_test"])
    assert not (domains_by_split["train"] & domains_by_split["val"])
    assert not (domains_by_split["train"] & domains_by_split["ood_test"])
    assert not (domains_by_split["val"] & domains_by_split["ood_test"])
    assert not (hashes_by_split["train"] & hashes_by_split["ood_test"]), "Hash leak train<->ood_test!"
    assert not (hashes_by_split["val"] & hashes_by_split["ood_test"]), "Hash leak val<->ood_test!"

    print(f"Writing {OUT_SEEDS}...")
    with gzip.open(OUT_SEEDS, "wt", encoding="utf-8", compresslevel=6) as gz:
        for r in all_records:
            gz.write(json.dumps(r, ensure_ascii=False) + "\n")

    seeds_sha = hashlib.sha256(OUT_SEEDS.read_bytes()).hexdigest()
    seeds_mb = round(OUT_SEEDS.stat().st_size / (1024 * 1024), 2)

    manifest = {
        "seed": SEED,
        "seeds_file": OUT_SEEDS.name,
        "seeds_size_mb": seeds_mb,
        "seeds_sha256": seeds_sha,
        "total_records": len(all_records),
        "split_boundaries": {
            "train_tasks": sorted(TRAIN_TASKS),
            "val_tasks": sorted(VAL_TASKS),
            "ood_test_tasks": sorted(OOD_TEST_TASKS),
            "train_domains": sorted(TRAIN_DOMAINS),
            "val_domains": sorted(VAL_DOMAINS),
            "ood_test_domains": sorted(OOD_TEST_DOMAINS),
        },
        "observed_tasks_by_split": {k: sorted(v) for k, v in sorted(tasks_by_split.items())},
        "counts_by_split_and_type": {k: dict(v) for k, v in sorted(counts_by_split_type.items())},
        "trace_decisions_by_split": {k: dict(v) for k, v in sorted(trace_dec_by_split.items())},
        "ood_test_source_brains": dict(ood_source_brain_counts),
        "multi_brain_counts": brain_counts,
        "graph_pair_counts": graph_counts,
        "anti_leakage": {
            "ood_protected_hashes": leak_stats["ood_protected_hashes"],
            "ood_protected_titles": leak_stats["ood_protected_titles"],
            "dropped_train_val_trace_scans": leak_stats["dropped_train_val_trace_scans"],
            "dropped_train_val_brain_mems": leak_stats["dropped_train_val_brain_mems"],
            "hash_overlap_train_ood": 0,
            "hash_overlap_val_ood": 0,
            "task_overlap": 0,
            "domain_overlap": 0,
        },
        "trace_extraction_stats": trace_stats,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! seeds.jsonl.gz = {seeds_mb} MB ({len(all_records)} records), sha256={seeds_sha[:16]}...")
    print(f"Manifest saved to {OUT_MANIFEST}")


if __name__ == "__main__":
    main()
