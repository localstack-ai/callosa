#!/usr/bin/env python3
"""Diagnose remaining misses of a given method on Brains/_results/full_500/.

Strictly aggregates failure MECHANISMS (no test-question leakage into training!):
  - 0 intuitions fired (retrieval/Tier-1 recall gap)
  - intuition fired, 0 [walk] hits (compression lost detail or link wasn't walked)
  - intuition + [walk] fired, still wrong (content depth gap or reasoning error)
  - per-subject & per-difficulty error breakdown
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
RESULTS_DIR = BRAINS_ROOT / "_results" / "full_500"
TEST_500 = BRAINS_ROOT / "_benchmark" / "test_500.jsonl"
SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    args = ap.parse_args()

    q_meta = {json.loads(l)["id"]: json.loads(l) for l in open(TEST_500, encoding="utf-8") if l.strip()}
    total = correct = misses = 0
    no_int = int_no_walk = int_and_walk = parse_fail = 0
    subj_stats = {}

    for s in SUBJECTS:
        p = RESULTS_DIR / f"{args.method}__{s}.jsonl"
        if not p.exists():
            continue
        sc = sn = s_noint = s_nowalk = s_walk = s_pf = 0
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            sn += 1; total += 1
            if r.get("correct"):
                sc += 1; correct += 1
                continue
            misses += 1
            if r.get("pred") is None:
                parse_fail += 1; s_pf += 1
            if r.get("intuitions", 0) == 0:
                no_int += 1; s_noint += 1
            elif r.get("walk_hits", 0) == 0:
                int_no_walk += 1; s_nowalk += 1
            else:
                int_and_walk += 1; s_walk += 1
        subj_stats[s] = {"correct": sc, "total": sn, "no_int": s_noint, "int_no_walk": s_nowalk, "int_and_walk": s_walk, "parse_fail": s_pf}

    print(f"=== Failure Diagnosis: {args.method} ({correct}/{total}, {100*correct/max(1,total):.1f}%) ===")
    print(f"Total misses: {misses}")
    print(f"  - 0 intuitions fired (retrieval/threshold gap): {no_int} ({100*no_int/max(1,misses):.1f}%)")
    print(f"  - Intuition fired, 0 [walk] hits:               {int_no_walk} ({100*int_no_walk/max(1,misses):.1f}%)")
    print(f"  - Intuition + [walk] fired, still wrong:        {int_and_walk} ({100*int_and_walk/max(1,misses):.1f}%)")
    print(f"  - Answer format parse failure (pred=None):      {parse_fail} ({100*parse_fail/max(1,misses):.1f}%)")
    print("\nPer subject:")
    for s, st in subj_stats.items():
        print(f"  {s:10s}: {st['correct']:2d}/{st['total']:3d} | misses: no_int={st['no_int']:2d} no_walk={st['int_no_walk']:2d} walked={st['int_and_walk']:2d} parse_fail={st['parse_fail']:2d}")


if __name__ == "__main__":
    main()
