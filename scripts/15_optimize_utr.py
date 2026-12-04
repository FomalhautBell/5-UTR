#!/usr/bin/env python
"""Guided evolutionary optimization of 5'UTR sequences with frozen Evo2 + ensemble scorer.

Instead of blind sampling (~0.24% yield), starts from seed sequences (generated or library)
and runs multi-round mutation + selection under a regularised objective:
    fitness = raw_score
              - w_nll * max(0, evo2_nll - nll_target)
              - w_ood * max(0, ood_z_rms - ood_cap)
              - w_std * score_std
Hard biological constraints (uATG, homopolymer, GC) are enforced before GPU evaluation.

Output CSV is directly compatible with 14_filter_candidates.py.
"""
import argparse
import importlib.util
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evo2 import Evo2

ROOT = Path("/data/tangchuqi/261204huangsiyu")
EMB, FEAT = ROOT / "embeddings", ROOT / "features"
CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
LAYER = "blocks.26"
DEV = "cuda:0"
BASES = "ACGT"


def load_scorer_module():
    path = Path(__file__).parent / "13_score_candidates.py"
    spec = importlib.util.spec_from_file_location("score_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def max_homopolymer(seq):
    return max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", seq)), default=0)


def bio_ok(seq, max_uatg, max_homopoly, gc_min, gc_max):
    if max_uatg >= 0 and seq.count("ATG") > max_uatg:
        return False
    if max_homopolymer(seq) > max_homopoly:
        return False
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    return gc_min <= gc <= gc_max


def mutate_seq(seq, rng, mut_min=1, mut_max=3):
    arr = list(seq)
    k = rng.randint(mut_min, mut_max)
    for pos in rng.sample(range(len(arr)), k):
        cur = arr[pos]
        arr[pos] = rng.choice([b for b in BASES if b != cur])
    return "".join(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="", help="optional TSV with 'sequence' column; else sample viral library")
    ap.add_argument("--pop", type=int, default=64, help="population size kept per round")
    ap.add_argument("--children", type=int, default=4, help="mutants proposed per parent per round")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--mut-min", type=int, default=1)
    ap.add_argument("--mut-max", type=int, default=3)
    ap.add_argument("--w-nll", type=float, default=1.0, help="penalty weight for evo2_nll above nll_target")
    ap.add_argument("--nll-target", type=float, default=1.35)
    ap.add_argument("--w-ood", type=float, default=0.5, help="penalty weight for ood_z_rms above ood_cap")
    ap.add_argument("--ood-cap", type=float, default=2.0)
    ap.add_argument("--w-std", type=float, default=0.5, help="penalty weight for ensemble std")
    ap.add_argument("--max-uatg", type=int, default=0)
    ap.add_argument("--max-homopolymer", type=int, default=6)
    ap.add_argument("--gc-min", type=float, default=0.25)
    ap.add_argument("--gc-max", type=float, default=0.65)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="optimized_candidates.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    score_mod = load_scorer_module()
    idx = pd.read_csv(EMB / "index.tsv", sep="\t")
    grp = pd.read_csv(FEAT / "ani_groups.tsv", sep="\t")
    idx = idx.merge(grp[["Geneid", "ani_group"]], on="Geneid", how="left")

    viral_pos = np.where(idx.source == "viral")[0]
    lab_pos = np.where((idx.source == "viral") & idx.RNA_label.isin(["positive", "negative"]))[0]
    y = idx.iloc[lab_pos].RNA_label.map({"positive": 1, "negative": 0}).values
    groups = idx.iloc[lab_pos].ani_group.values

    M_all = np.load(FEAT / f"{LAYER.replace('.', '_')}_covpca_k64.npy", mmap_mode="r")
    tri = np.triu_indices(64)
    X_viral = np.asarray(M_all[viral_pos][:, tri[0], tri[1]], dtype=np.float32)
    X_lab = np.asarray(M_all[lab_pos][:, tri[0], tri[1]], dtype=np.float32)

    scorer = score_mod.EnsembleScorer(n_components=2, alpha=100.0, n_splits=5, seed=args.seed).fit(
        X_lab, y, groups, X_viral
    )

    if args.seeds:
        seed_df = pd.read_csv(args.seeds, sep="\t")
        pool = [s for s in seed_df.sequence.dropna().unique().tolist() if len(s) == 108 and set(s) <= set(BASES)]
    else:
        pool = idx.iloc[viral_pos].sequence.tolist()
    rng.shuffle(pool)
    compliant = [s for s in pool if bio_ok(s, args.max_uatg, args.max_homopolymer, args.gc_min, args.gc_max)]
    parents = compliant[: args.pop]
    if len(parents) < args.pop:
        print(f"only {len(parents)} seeds pass the biological filters (asked {args.pop}); "
              f"population starts smaller instead of admitting non-compliant seeds", flush=True)
    print(f"initial seeds: {len(parents)}", flush=True)

    basis = np.load(FEAT / "blocks_26_pca_basis.npy")
    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    ck.model = ck.model.to(DEV).eval()

    def evaluate(seqs, round_id):
        X, nll = score_mod.embed_and_nll(ck, seqs, basis, batch=args.batch)
        raw, std, prob, ood = scorer.predict(X)
        fit = (
            raw
            - args.w_nll * np.maximum(0.0, nll - args.nll_target)
            - args.w_ood * np.maximum(0.0, ood - args.ood_cap)
            - args.w_std * std
        )
        return pd.DataFrame({
            "sequence": seqs,
            "raw_score": raw,
            "score_std": std,
            "prob": prob,
            "ood_z_rms": ood,
            "evo2_nll": nll,
            "fitness": fit,
            "gc": [(s.count("G") + s.count("C")) / len(s) for s in seqs],
            "round": round_id,
            "source_file": "evo_opt",
        })

    pop_df = evaluate(parents, round_id=0).sort_values("fitness", ascending=False).reset_index(drop=True)
    seen = set(pop_df.sequence.tolist())
    archive = [pop_df]
    print(f"round 0: mean_score={pop_df.raw_score.mean():+.3f} top5={pop_df.raw_score.head(5).round(2).tolist()} "
          f"nll={pop_df.evo2_nll.mean():.3f} ood={pop_df.ood_z_rms.median():.2f}", flush=True)

    for r in range(1, args.rounds + 1):
        proposals = []
        for parent in pop_df.sequence.tolist():
            for _ in range(args.children):
                for _attempt in range(10):
                    child = mutate_seq(parent, rng, args.mut_min, args.mut_max)
                    if child not in seen and bio_ok(child, args.max_uatg, args.max_homopolymer, args.gc_min, args.gc_max):
                        seen.add(child)
                        proposals.append(child)
                        break
        if not proposals:
            print(f"round {r}: no valid proposals left, stopping early", flush=True)
            break
        child_df = evaluate(proposals, round_id=r)
        archive.append(child_df)
        combined = pd.concat([pop_df, child_df], ignore_index=True)
        pop_df = combined.sort_values("fitness", ascending=False).head(args.pop).reset_index(drop=True)
        print(f"round {r:2d}: eval={len(proposals):3d} | pop mean_score={pop_df.raw_score.mean():+.3f} "
              f"top5={pop_df.raw_score.head(5).round(2).tolist()} "
              f"nll={pop_df.evo2_nll.mean():.3f} ood={pop_df.ood_z_rms.median():.2f}", flush=True)

    all_df = pd.concat(archive, ignore_index=True).drop_duplicates("sequence", keep="last")
    all_df = all_df.sort_values("fitness", ascending=False).reset_index(drop=True)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    all_df.to_csv(out_path, index=False)
    print(f"saved {len(all_df)} evaluated sequences -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
