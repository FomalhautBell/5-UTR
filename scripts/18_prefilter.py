#!/usr/bin/env python
"""Cheap pre-filter for a large pool of generated candidates.

Applies hard biological constraints BEFORE the expensive Evo2 embedding step, so that
only plausible 5'UTRs get scored. Typically keeps ~25% of raw samples.
"""
import argparse, re
from pathlib import Path

import pandas as pd

ROOT = Path("/data/tangchuqi/261204huangsiyu")


def max_homopolymer(seq):
    return max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", seq)), default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="gen_H_big.tsv")
    ap.add_argument("--min-score-col", default="", help="optional score column filter (not used here)")
    ap.add_argument("--max-uatg", type=int, default=0)
    ap.add_argument("--max-homopolymer", type=int, default=6)
    ap.add_argument("--gc-min", type=float, default=0.25)
    ap.add_argument("--gc-max", type=float, default=0.65)
    ap.add_argument("--out", default="prefiltered.tsv")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / args.inp, sep="\t")
    n0 = len(df)
    df = df[df.sequence.str.fullmatch("[ACGT]+")]
    df = df.drop_duplicates("sequence")
    n1 = len(df)
    df["gc"] = [(s.count("G") + s.count("C")) / len(s) for s in df.sequence]
    df["n_uatg"] = [s.count("ATG") for s in df.sequence]
    df["hp"] = [max_homopolymer(s) for s in df.sequence]
    keep = df[(df.n_uatg <= args.max_uatg) & (df.hp <= args.max_homopolymer)
              & (df.gc >= args.gc_min) & (df.gc <= args.gc_max)].reset_index(drop=True)
    keep[["sequence", "gc", "n_uatg", "hp"]].to_csv(ROOT / args.out, sep="\t", index=False)
    print(f"raw {n0} -> unique ACGT {n1} -> pass bio {len(keep)} ({100*len(keep)/max(n0,1):.1f}%) -> {args.out}")
    print("GC of kept: mean %.3f | ATG0 %.0f%%" % (keep.gc.mean(), 100*(keep.n_uatg == 0).mean()))


if __name__ == "__main__":
    main()
