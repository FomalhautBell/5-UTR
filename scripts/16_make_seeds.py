#!/usr/bin/env python
"""Build a deduplicated seed set for the evolutionary optimiser.

Takes the top-scoring generated candidates and greedily keeps sequences whose pairwise
aligned identity (difflib ratio) stays below --max-self, so the population does not
collapse onto a single ancestor after many rounds.
"""
import argparse, difflib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/tangchuqi/261204huangsiyu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="candidates_scored_v2.csv")
    ap.add_argument("--source-file", default="gen_H.tsv")
    ap.add_argument("--pool", type=int, default=400, help="how many top candidates to consider")
    ap.add_argument("--want", type=int, default=96)
    ap.add_argument("--max-self", type=float, default=0.70)
    ap.add_argument("--out", default="seeds_dedup.tsv")
    args = ap.parse_args()

    d = pd.read_csv(ROOT / args.scored)
    d = d[d.source_file == args.source_file]
    d = d[d.sequence.str.fullmatch("[ACGT]+")]
    d = d.sort_values("raw_score", ascending=False).head(args.pool)
    print(f"pool: {len(d)} candidates, score range {d.raw_score.min():+.2f} .. {d.raw_score.max():+.2f}")

    kept, kept_seqs = [], []
    for _, row in d.iterrows():
        s = row.sequence
        if all(difflib.SequenceMatcher(None, s, t, autojunk=False).ratio() <= args.max_self for t in kept_seqs):
            kept.append(row)
            kept_seqs.append(s)
            if len(kept) >= args.want:
                break
    out = pd.DataFrame(kept)[["sequence", "raw_score", "gc"]]
    out.to_csv(ROOT / args.out, sep="\t", index=False)
    print(f"kept {len(out)} seeds (pairwise aligned identity <= {args.max_self}) -> {args.out}")
    print(out.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
