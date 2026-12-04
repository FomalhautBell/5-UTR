#!/usr/bin/env python
"""Filter generated 5'UTR candidates with novelty, OOD, biological constraints, and diversity.

Improvements over round 1:
  - Shift/indel-aware novelty (`max_aligned_id_library`): uses 6-mer shortlist + exact
    sequence alignment ratio (`difflib.SequenceMatcher`) in addition to Hamming identity,
    catching 1-4 nt shifted copies that pure Hamming misses.
  - 5'UTR biological constraints: uATG count, max homopolymer run, GC bounds, and optional
    ViennaRNA MFE check (if `RNA` is installed).
  - OOD & naturalness filters (`ood_z_rms`, `evo2_nll`) when present in scored CSV.
  - Greedy intra-set diversity clustering (`--max-self-identity`) so top picks are non-redundant.
"""
import argparse
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/tangchuqi/261204huangsiyu")
BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


def onehot(seqs):
    n, L = len(seqs), len(seqs[0])
    x = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            x[i, j, BASE_MAP[c]] = 1.0
    return x.reshape(n, L * 4)


def max_hamming_identity(query, ref, chunk=512):
    Xq = onehot(query)
    Xr = onehot(ref)
    L = len(query[0])
    out = np.empty(len(query), dtype=np.float32)
    for s in range(0, len(query), chunk):
        e = min(len(query), s + chunk)
        out[s:e] = (Xq[s:e] @ Xr.T).max(1) / L
    return out


def kmer_matrix(seqs, k=6):
    """Binary k-mer presence matrix [N, 4^k] (float32) for fast shift-invariant neighbor search."""
    dim = 4 ** k
    M = np.zeros((len(seqs), dim), dtype=np.float32)
    mask = dim - 1
    for i, s in enumerate(seqs):
        code = 0
        for j, c in enumerate(s):
            code = ((code << 2) | BASE_MAP[c]) & mask
            if j >= k - 1:
                M[i, code] = 1.0
    return M


def max_aligned_identity(query, ref, k=6, top_k=20, chunk=512):
    """Shift/indel-aware max identity via k-mer shortlist + exact SequenceMatcher ratio."""
    Mq = kmer_matrix(query, k=k)
    Mr = kmer_matrix(ref, k=k)
    out = np.empty(len(query), dtype=np.float32)
    top_k = min(top_k, len(ref))
    for s in range(0, len(query), chunk):
        e = min(len(query), s + chunk)
        sim = Mq[s:e] @ Mr.T  # shared k-mer count
        cand_idx = np.argpartition(-sim, kth=top_k - 1, axis=1)[:, :top_k]
        for local_i, qi in enumerate(range(s, e)):
            qseq = query[qi]
            best = 0.0
            for ri in cand_idx[local_i]:
                r = difflib.SequenceMatcher(None, qseq, ref[ri], autojunk=False).ratio()
                if r > best:
                    best = r
            out[qi] = best
    return out


def max_homopolymer(seq):
    return max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", seq)), default=0)


def greedy_diverse_select(df, max_self_id=0.70, top=200):
    selected = []
    selected_seqs = []
    for _, row in df.iterrows():
        s = row["sequence"]
        if all(difflib.SequenceMatcher(None, s, t, autojunk=False).ratio() <= max_self_id for t in selected_seqs):
            selected.append(row)
            selected_seqs.append(s)
            if len(selected) >= top:
                break
    return pd.DataFrame(selected, columns=df.columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="candidates_scored.csv")
    ap.add_argument("--min-score", type=float, default=0.78, help="library p90 of labelled set (~0.78)")
    ap.add_argument("--max-hamming", type=float, default=0.50,
                    help="max Hamming identity to any library sequence (random 108-mers ~0.26)")
    ap.add_argument("--max-aligned", type=float, default=0.75,
                    help="max difflib aligned identity to any library sequence (random 108-mers ~0.60; "
                         "0.60 would reject half of all random sequences)")
    ap.add_argument("--max-self-identity", type=float, default=0.70,
                    help="max aligned identity between any two selected candidates")
    ap.add_argument("--max-uatg", type=int, default=0, help="max upstream ATG count (negative to disable)")
    ap.add_argument("--max-homopolymer", type=int, default=6, help="max homopolymer run length")
    ap.add_argument("--gc-min", type=float, default=0.25)
    ap.add_argument("--gc-max", type=float, default=0.65)
    ap.add_argument("--max-ood", type=float, default=2.5, help="max ood_z_rms if column exists (<=0 to disable)")
    ap.add_argument("--max-nll", type=float, default=1.6, help="max evo2_nll if column exists (<=0 to disable)")
    ap.add_argument("--min-mfe", type=float, default=-35.0,
                    help="min RNAfold MFE kcal/mol (used only if ViennaRNA `RNA` package is installed)")
    ap.add_argument("--ref-labels", default="positive,negative")
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--out", default="design_candidates.tsv")
    args = ap.parse_args()

    idx = pd.read_csv(ROOT / "embeddings/index.tsv", sep="\t")
    lib = idx.sequence.tolist()
    ref_labels = [x.strip() for x in args.ref_labels.split(",")]
    pos = idx[idx.RNA_label.isin(ref_labels) & (idx.source == "viral")].sequence.tolist()
    print(f"novelty reference: {len(lib)} full library | {len(pos)} labelled viral ({args.ref_labels})")

    scored_path = Path(args.scored) if Path(args.scored).is_absolute() else (ROOT / args.scored)
    cand = pd.read_csv(scored_path)
    n0 = len(cand)
    cand = cand[cand.sequence.str.fullmatch("[ACGT]+")].drop_duplicates("sequence").reset_index(drop=True)
    print(f"dropped {n0 - len(cand)} non-ACGT/duplicate rows -> {len(cand)} candidates")

    seqs = cand.sequence.tolist()
    cand["gc"] = [(s.count("G") + s.count("C")) / len(s) for s in seqs]
    cand["n_uatg"] = [s.count("ATG") for s in seqs]
    cand["max_homopoly"] = [max_homopolymer(s) for s in seqs]
    cand["max_id_library"] = max_hamming_identity(seqs, lib)
    cand["max_aligned_id_library"] = max_aligned_identity(seqs, lib)
    cand["max_aligned_id_positive"] = max_aligned_identity(seqs, pos)

    print("identity medians: hamming=%.3f | aligned_lib=%.3f | aligned_pos=%.3f" % (
        cand.max_id_library.median(), cand.max_aligned_id_library.median(), cand.max_aligned_id_positive.median()))

    mask = (
        (cand.raw_score >= args.min_score)
        & (cand.max_id_library <= args.max_hamming)
        & (cand.max_aligned_id_library <= args.max_aligned)
        & (cand.max_homopoly <= args.max_homopolymer)
        & (cand.gc >= args.gc_min)
        & (cand.gc <= args.gc_max)
    )
    if args.max_uatg >= 0:
        mask &= (cand.n_uatg <= args.max_uatg)
    if args.max_ood > 0 and "ood_z_rms" in cand.columns:
        mask &= (cand.ood_z_rms <= args.max_ood)
    if args.max_nll > 0 and "evo2_nll" in cand.columns:
        mask &= (cand.evo2_nll <= args.max_nll)

    passed = cand[mask].sort_values("raw_score", ascending=False).reset_index(drop=True)
    print(f"passed hard filters: {len(passed)} / {len(cand)}")

    # Optional ViennaRNA MFE check on passing candidates
    try:
        import RNA  # type: ignore
        mfes = [RNA.fold(s.replace("T", "U"))[1] for s in passed.sequence]
        passed["mfe"] = mfes
        before = len(passed)
        passed = passed[passed.mfe >= args.min_mfe].reset_index(drop=True)
        print(f"ViennaRNA MFE >= {args.min_mfe}: {len(passed)} / {before}")
    except ImportError:
        pass

    keep = greedy_diverse_select(passed, max_self_id=args.max_self_identity, top=args.top)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    keep.to_csv(out_path, sep="\t", index=False)
    print(f"final diverse set: {len(keep)} -> {out_path}")

    cols = [c for c in ["sequence", "raw_score", "prob", "ood_z_rms", "evo2_nll",
                        "gc", "n_uatg", "max_aligned_id_library", "mfe"] if c in keep.columns]
    if len(keep):
        print(keep[cols].head(10).to_string(index=False))
    if "source_file" in cand.columns:
        cand["_pass"] = mask.astype(int)
        per = cand.groupby("source_file").agg(n=("_pass", "size"), pass_hard=("_pass", "sum"))
        print(per.to_string())


if __name__ == "__main__":
    main()
