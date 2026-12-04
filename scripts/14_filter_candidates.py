#!/usr/bin/env python
"""Filter generated 5'UTR candidates: high Ridge score + low identity to the existing library.

Identity is Hamming identity on aligned sequences (all candidates are 108 nt, same as
the library), computed as one-hot dot products.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/tangchuqi/261204huangsiyu")


def onehot(seqs):
    lut = {c: i for i, c in enumerate("ACGT")}
    n, L = len(seqs), len(seqs[0])
    x = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            x[i, j, lut[c]] = 1.0
    return x.reshape(n, L * 4)


def max_identity(query, ref, chunk=512):
    Xq = onehot(query)
    Xr = onehot(ref)
    L = len(query[0])
    out = np.empty(len(query), dtype=np.float32)
    for s in range(0, len(query), chunk):
        e = min(len(query), s + chunk)
        out[s:e] = (Xq[s:e] @ Xr.T).max(1) / L
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="candidates_scored.csv")
    ap.add_argument("--min-score", type=float, default=0.78,
                    help="library p90 of the labelled set (~0.78)")
    ap.add_argument("--max-identity", type=float, default=0.50)
    ap.add_argument("--ref-labels", default="positive,negative",
                    help="library subset used as the LoRA training set for the novelty filter")
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--out", default="design_candidates.tsv")
    args = ap.parse_args()

    idx = pd.read_csv(ROOT / "embeddings/index.tsv", sep="\t")
    lib = idx.sequence.tolist()
    ref_labels = [x.strip() for x in args.ref_labels.split(",")]
    pos = idx[idx.RNA_label.isin(ref_labels) & (idx.source == "viral")].sequence.tolist()
    print(f"novelty reference: {len(pos)} training sequences ({args.ref_labels})")

    cand = pd.read_csv(ROOT / args.scored)
    n0 = len(cand)
    cand = cand[cand.sequence.str.fullmatch("[ACGT]+")]      # drop IUPAC leakage from sampling
    cand = cand.drop_duplicates("sequence").reset_index(drop=True)
    print(f"dropped {n0 - len(cand)} non-ACGT/duplicate rows")
    print(f"candidates {len(cand)} (deduped)")

    cand["max_id_library"] = max_identity(cand.sequence.tolist(), lib)
    cand["max_id_positive"] = max_identity(cand.sequence.tolist(), pos)
    print("identity: library median %.3f | positive median %.3f" % (
        cand.max_id_library.median(), cand.max_id_positive.median()))

    keep = cand[(cand.raw_score >= args.min_score) & (cand.max_id_library <= args.max_identity)]
    keep = keep.sort_values("raw_score", ascending=False).head(args.top)
    keep.to_csv(ROOT / args.out, sep="\t", index=False)
    print(f"kept {len(keep)} / {len(cand)}  (score >= {args.min_score}, identity <= {args.max_identity})")
    if len(keep):
        print(keep[["sequence", "raw_score", "prob", "gc", "max_id_library"]].head(10).to_string(index=False))
    per = cand.groupby("source_file").apply(
        lambda g: pd.Series({"n": len(g), "pass": int(((g.raw_score >= args.min_score) &
                                                     (g.max_id_library <= args.max_identity)).sum())}))
    print(per.to_string())


if __name__ == "__main__":
    main()
