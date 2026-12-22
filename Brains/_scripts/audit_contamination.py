#!/usr/bin/env python3
"""Automated 0-leakage contamination, anti-pointer, and knowledge-richness audit
across all 35 isolated brains in Brains/<subject>/<method>/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_benchmark as bb
import train_brains as tb

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
FP_PATH = BRAINS_ROOT / "_benchmark" / "contamination_fingerprints.json"
OUT_JSON = BRAINS_ROOT / "_results" / "contamination_audit.json"

LITERAL_RE = re.compile(r"(\d+\.?\d*\s*(?:MHz|kHz|GHz|dB|dBi|dBm|mm|cm|m/s|kg|mg|mol|J|K|eV|Pa|Hz|W|V|A|ohm|\u03a9|%)|\\frac|=|\b0x[0-9a-fA-F]+|\bO\([^)]+\))")


def audit_brain(subject: str, method: str, stems: set[str], test_ids: list[str], test_grams: list[set[str]], purge: bool = False) -> dict:
    brain_id = tb.make_brain_id(subject, method)
    bdir = BRAINS_ROOT / subject / method
    db_path = bdir / "brain_db" / "permanent" / "brain.db"
    pack_path = bdir / f"{brain_id}.ctxpack"
    if not db_path.exists():
        return {"brain_id": brain_id, "missing": True}

    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    rows = cur.execute("SELECT id, kind, brain_region, title, content FROM items WHERE deleted_at IS NULL AND (agent_id != 'locira_self' OR agent_id IS NULL)").fetchall()
    edge_cnt = cur.execute("SELECT count(*) FROM edges").fetchone()[0]

    leaks = []
    ptr_hits = 0
    total_words = 0
    literal_total = 0
    regions: dict[str, int] = {}

    for rid, kind, reg, title, content in rows:
        reg = reg or "neocortex"
        regions[reg] = regions.get(reg, 0) + 1
        txt = f"{title or ''} {content or ''}"
        total_words += len((content or "").split())
        literal_total += len(LITERAL_RE.findall(content or ""))
        if tb.POINTER_RE.search(content or ""):
            ptr_hits += 1

        # Contamination check: exact stem or 6-gram containment >= 0.45
        nt = bb.normalize_text(txt)
        hit = False
        if any(len(s) >= 25 and s in nt for s in stems):
            hit = True
            leaks.append({"id": rid, "reason": "exact_stem", "title": title})
        else:
            ig = bb.word_ngrams(txt, 6)
            for ti, tg in enumerate(test_grams):
                if len(tg) >= 4 and bb.containment(tg, ig) >= 0.45:
                    hit = True
                    leaks.append({"id": rid, "reason": "6gram>=0.45", "test_id": test_ids[ti], "title": title})
                    break

        if hit and purge:
            cur.execute("DELETE FROM items WHERE id=?", (rid,))
            cur.execute("DELETE FROM edges WHERE src_id=? OR dst_id=?", (rid, rid))

    if leaks and purge:
        con.commit()
    con.close()

    if leaks and purge:
        tb.export_ctxpack(brain_id, pack_path)

    n = len(rows)
    return {
        "brain_id": brain_id,
        "subject": subject,
        "method": method,
        "items": n,
        "regions": regions,
        "edges": edge_cnt,
        "total_words": total_words,
        "avg_words": round(total_words / max(1, n), 1),
        "avg_literals": round(literal_total / max(1, n), 2),
        "pointer_hits": ptr_hits,
        "pointer_rate": round(ptr_hits / max(1, n), 4),
        "ctxpack_kb": round(pack_path.stat().st_size / 1024, 1) if pack_path.exists() else 0.0,
        "leak_count": len(leaks),
        "leaks": leaks[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purge", action="store_true", help="Purge any leaking memories and re-export .ctxpack")
    args = ap.parse_args()

    fps = json.loads(FP_PATH.read_text(encoding="utf-8"))
    stems = set(fps["normalized_stems"])
    test_ids = fps["ids"]
    test_grams = [set(g) for g in fps["six_grams"]]

    reports = []
    total_leaks = 0
    for subj in tb.SUBJECTS:
        for meth in tb.METHODS:
            rep = audit_brain(subj, meth, stems, test_ids, test_grams, purge=args.purge)
            reports.append(rep)
            total_leaks += rep.get("leak_count", 0)
            status = "PASS" if rep.get("leak_count", 0) == 0 else f"LEAK({rep['leak_count']})"
            if rep.get("missing"):
                status = "MISSING"
            print(
                f"  {rep['brain_id']:38s} items={rep.get('items',0):4d} edges={rep.get('edges',0):5d} "
                f"avg_w={rep.get('avg_words',0):5.1f} lit={rep.get('avg_literals',0):4.2f} "
                f"ptr={rep.get('pointer_rate',0)*100:4.1f}% pack={rep.get('ctxpack_kb',0):6.1f}KB [{status}]"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"total_leaks": total_leaks, "brains": reports}, indent=2), encoding="utf-8")
    print(f"\nAudit complete -> {OUT_JSON} | TOTAL LEAKS = {total_leaks}")
    if total_leaks > 0 and not args.purge:
        sys.exit(1)


if __name__ == "__main__":
    main()
