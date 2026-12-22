#!/usr/bin/env python3
"""Standalone zero-dependency auditor for Locira brains (SQLite brain.db or memories.jsonl).

Checks:
  1. Zero-leakage contamination against an optional holdout JSONL (exact stem & 6-gram >= 0.45)
  2. Anti-pointer rate (URLs, "check the docs", "refer to chart", etc.)
  3. Knowledge richness (item counts by region, avg words, quantitative/equation literal density)
  4. Graph link count (edges table when auditing SQLite)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sqlite3
import sys

POINTER_RE = re.compile(
    r"(check the (?:docs?|documentation|manual|chart|table|band plan|reference)|"
    r"refer to (?:the |a )?(?:docs?|documentation|manual|chart|table|band plan|fcc|part 97 chart|official)|"
    r"consult (?:the |a )?(?:docs?|manual|chart|band plan|official)|"
    r"look up (?:the |a )?|see (?:the )?(?:official )?(?:chart|band plan|documentation|wiki(?:pedia)?))",
    re.IGNORECASE,
)

# Standalone operational URLs / local LAN IPs are ALLOWED unless paired with a hollow pointer phrase above.

LITERAL_RE = re.compile(
    r"(\d+\.?\d*\s*(?:MHz|kHz|GHz|dB|dBi|dBm|mm|cm|m/s|kg|mg|mEq/L|mmHg|mol|J|K|eV|Pa|Hz|W|V|A|ohm|\u03a9|%)|"
    r"\\frac|=|\b0x[0-9a-fA-F]+|\bO\([^)]+\))"
)

WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_text(s: str) -> str:
    return " ".join(WORD_RE.findall((s or "").lower()))


def word_ngrams(s: str, n: int = 6) -> set[str]:
    toks = WORD_RE.findall((s or "").lower())
    if len(toks) < n:
        return {" ".join(toks)} if len(toks) >= 3 else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def containment(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def load_items_from_db(db_path: pathlib.Path) -> tuple[list[dict], int]:
    con = sqlite3.connect(str(db_path))
    try:
        rows = con.execute(
            "SELECT id, kind, brain_region, title, content FROM items "
            "WHERE deleted_at IS NULL AND (agent_id != 'locira_self' OR agent_id IS NULL)"
        ).fetchall()
        edges = con.execute("SELECT count(*) FROM edges").fetchone()[0]
    finally:
        con.close()
    items = [
        {"id": r[0], "kind": r[1], "brain_region": r[2] or "neocortex", "title": r[3] or "", "content": r[4] or ""}
        for r in rows
    ]
    return items, int(edges)


def load_items_from_jsonl(path: pathlib.Path) -> tuple[list[dict], int]:
    items = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        items.append({
            "id": obj.get("id"),
            "kind": obj.get("kind", "fact"),
            "brain_region": obj.get("brain_region", "neocortex"),
            "title": obj.get("title", ""),
            "content": obj.get("content", ""),
        })
    return items, 0


def audit(items: list[dict], edge_count: int, holdout_path: pathlib.Path | None = None, ngram_thresh: float = 0.45) -> dict:
    stems: set[str] = set()
    h_grams: list[tuple[str, set[str]]] = []
    if holdout_path and holdout_path.exists():
        for line in open(holdout_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = obj.get("question") or obj.get("prompt") or ""
            nq = normalize_text(q)
            if len(nq) >= 25:
                stems.add(nq)
            g = word_ngrams(q, 6)
            if len(g) >= 4:
                h_grams.append((str(obj.get("id", "?")), g))

    regions: dict[str, int] = {}
    ptr_hits = 0
    ptr_samples = []
    leaks = []
    total_words = 0
    total_literals = 0

    for it in items:
        reg = it["brain_region"]
        regions[reg] = regions.get(reg, 0) + 1
        content = it["content"]
        txt = f"{it['title']} {content}"
        total_words += len(content.split())
        total_literals += len(LITERAL_RE.findall(content))

        m_ptr = POINTER_RE.search(content)
        if m_ptr:
            ptr_hits += 1
            if len(ptr_samples) < 5:
                ptr_samples.append({"id": it["id"], "title": it["title"][:60], "match": m_ptr.group(0)})

        if stems or h_grams:
            nt = normalize_text(txt)
            if any(s in nt for s in stems):
                leaks.append({"id": it["id"], "reason": "exact_stem", "title": it["title"][:60]})
            else:
                ig = word_ngrams(txt, 6)
                for hid, hg in h_grams:
                    if containment(hg, ig) >= ngram_thresh:
                        leaks.append({"id": it["id"], "reason": f"6gram>={ngram_thresh}", "holdout_id": hid, "title": it["title"][:60]})
                        break

    n = len(items)
    return {
        "items": n,
        "edges": edge_count,
        "regions": regions,
        "total_words": total_words,
        "avg_words": round(total_words / max(1, n), 1),
        "avg_literals": round(total_literals / max(1, n), 2),
        "pointer_hits": ptr_hits,
        "pointer_rate": round(ptr_hits / max(1, n), 4),
        "pointer_samples": ptr_samples,
        "leak_count": len(leaks),
        "leaks": leaks[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit a Locira brain for offline readiness and zero leakage.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--db", type=pathlib.Path, help="Path to Locira brain.db")
    grp.add_argument("--jsonl", type=pathlib.Path, help="Path to memories.jsonl")
    ap.add_argument("--holdout", type=pathlib.Path, default=None, help="Optional holdout test JSONL for leakage check")
    ap.add_argument("--max-pointer-rate", type=float, default=0.05)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    items, edges = load_items_from_db(args.db) if args.db else load_items_from_jsonl(args.jsonl)
    rep = audit(items, edges, args.holdout)

    passed = rep["leak_count"] == 0 and rep["pointer_rate"] <= args.max_pointer_rate
    rep["passed"] = passed

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"Items: {rep['items']} | Edges: {rep['edges']} | Regions: {rep['regions']}")
        print(f"Avg words/item: {rep['avg_words']} | Avg literals/item: {rep['avg_literals']}")
        print(f"Pointer hits: {rep['pointer_hits']} ({rep['pointer_rate']*100:.1f}%) | Max allowed: {args.max_pointer_rate*100:.1f}%")
        print(f"Holdout leaks: {rep['leak_count']}")
        print("GATE:", "PASS" if passed else "FAIL")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
