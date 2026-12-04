#!/usr/bin/env python
"""Island (lineage) evolution of 5'UTRs: K independent (1+lambda) hill-climbers.

Why islands: a single shared pool always collapses onto one ancestor. With K lineages
that only compete internally, K distinct starting sequences give K local optima by
construction. Fitness also stops the known reward-hacking routes:

    fitness = capped_score
              - w_nll  * |nll - nll_ref|            (two-sided: entropy collapse is penalised)
              - w_gc   * max(0, |gc - gc_ref| - gc_band)
              - w_ood  * max(0, ood - ood_cap)
              - w_std  * score_std

capped_score saturates above --score-sat, so once a lineage reaches the real-library
sweet spot the budget goes into naturalness instead of chasing 1.5+.
"""
import argparse, importlib.util, json, random, re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/tangchuqi/261204huangsiyu")
EMB, FEAT = ROOT / "embeddings", ROOT / "features"
CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
LAYER = "blocks.26"
DEV = "cuda:0"
BASES = "ACGT"


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def max_homopolymer(seq):
    return max((len(m.group(0)) for m in re.finditer(r"(A+|C+|G+|T+)", seq)), default=0)


def bio_ok(seq, max_uatg=0, hp=6, gc_min=0.25, gc_max=0.65):
    if seq.count("ATG") > max_uatg:
        return False
    if max_homopolymer(seq) > hp:
        return False
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    return gc_min <= gc <= gc_max


def mutate(seq, rng, k):
    arr = list(seq)
    for pos in rng.sample(range(len(arr)), k):
        arr[pos] = rng.choice([b for b in BASES if b != arr[pos]])
    return "".join(arr)


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default="candidates_scored_v2.csv")
    ap.add_argument("--source-file", default="gen_H.tsv")
    ap.add_argument("--lineages", type=int, default=80)
    ap.add_argument("--children", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--max-drift", type=int, default=16, help="max total mutations from the lineage start")
    ap.add_argument("--seed-max-self", type=float, default=0.70)
    ap.add_argument("--score-sat", type=float, default=0.95, help="score above this is discounted 10x")
    ap.add_argument("--w-nll", type=float, default=1.0)
    ap.add_argument("--w-gc", type=float, default=2.0)
    ap.add_argument("--gc-band", type=float, default=0.05)
    ap.add_argument("--w-ood", type=float, default=1.0)
    ap.add_argument("--w-std", type=float, default=0.5)
    ap.add_argument("--ood-cap", type=float, default=1.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="optimized_islands.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    s13 = load_mod("13_score_candidates.py", "s13")
    refs = json.loads((ROOT / "references.json").read_text())["positive"]
    nll_ref, gc_ref = refs["nll_median"], refs["gc_mean"]
    print(f"reference: nll={nll_ref:.3f} gc={gc_ref:.3f}", flush=True)

    idx = pd.read_csv(EMB / "index.tsv", sep="\t")
    grp = pd.read_csv(FEAT / "ani_groups.tsv", sep="\t")
    idx = idx.merge(grp[["Geneid", "ani_group"]], on="Geneid", how="left")
    viral_pos = np.where(idx.source == "viral")[0]
    lab_pos = np.where((idx.source == "viral") & idx.RNA_label.isin(["positive", "negative"]))[0]
    y = idx.iloc[lab_pos].RNA_label.map({"positive": 1, "negative": 0}).values
    tri = np.triu_indices(64)
    M_all = np.load(FEAT / f"{LAYER.replace('.', '_')}_covpca_k64.npy", mmap_mode="r")
    X_viral = np.asarray(M_all[viral_pos][:, tri[0], tri[1]], dtype=np.float32)
    X_lab = np.asarray(M_all[lab_pos][:, tri[0], tri[1]], dtype=np.float32)
    scorer = s13.EnsembleScorer(n_components=2, alpha=100.0, n_splits=5, seed=args.seed).fit(
        X_lab, y, idx.iloc[lab_pos].ani_group.values, X_viral)
    basis = np.load(FEAT / "blocks_26_pca_basis.npy")
    from evo2 import Evo2
    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    ck.model = ck.model.to(DEV).eval()

    def evaluate(seqs):
        X, nll = s13.embed_and_nll(ck, seqs, basis, batch=args.batch)
        raw, std, prob, ood = scorer.predict(X)
        gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs])
        capped = np.where(raw <= args.score_sat, raw, args.score_sat + 0.1 * (raw - args.score_sat))
        fit = (capped
               - args.w_nll * np.abs(nll - nll_ref)
               - args.w_gc * np.maximum(0.0, np.abs(gc - gc_ref) - args.gc_band)
               - args.w_ood * np.maximum(0.0, ood - args.ood_cap)
               - args.w_std * std)
        return pd.DataFrame({"sequence": seqs, "raw_score": raw, "capped_score": capped,
                             "fitness": fit, "score_std": std, "prob": prob, "ood_z_rms": ood,
                             "evo2_nll": nll, "gc": gc})

    # ---- seeds: filter first, dedupe, then take the top-scoring ones
    d = pd.read_csv(ROOT / args.scored)
    d = d[d.source_file == args.source_file]
    d = d[d.sequence.str.fullmatch("[ACGT]+")].drop_duplicates("sequence")
    d = d[d.sequence.map(lambda s: bio_ok(s))]
    print(f"candidates passing bio filters: {len(d)}", flush=True)
    d = d.sort_values("raw_score", ascending=False)
    keep, keep_seqs = [], []
    for _, row in d.iterrows():
        s = row.sequence
        ok = True
        for t in keep_seqs:
            if hamming(s, t) / len(s) <= 0.30:      # cheap prefilter
                import difflib
                if difflib.SequenceMatcher(None, s, t, autojunk=False).ratio() > args.seed_max_self:
                    ok = False
                    break
        if ok:
            keep.append(row)
            keep_seqs.append(s)
            if len(keep) >= args.lineages:
                break
    print(f"lineage seeds: {len(keep)} (score {keep[0].raw_score:.2f} .. {keep[-1].raw_score:.2f})", flush=True)

    lin = [{"start": r.sequence, "cur": r.sequence, "drift": 0} for r in keep]
    df0 = evaluate([l["cur"] for l in lin])
    for i, l in enumerate(lin):
        l["fit"] = float(df0.fitness[i])
        l["score"] = float(df0.raw_score[i])
    print(f"round 0: mean fitness {df0.fitness.mean():+.3f} | mean score {df0.raw_score.mean():+.2f} "
          f"| gc {df0.gc.mean():.3f} | nll {df0.evo2_nll.mean():.3f}", flush=True)

    history = [df0.assign(round=0, lineage=np.arange(len(df0)))]
    for r in range(1, args.rounds + 1):
        props, owner = [], []
        for i, l in enumerate(lin):
            for _ in range(args.children):
                k = rng.randint(1, 3)
                if l["drift"] + k > args.max_drift:
                    continue
                for _try in range(12):
                    child = mutate(l["cur"], rng, k)
                    if bio_ok(child):
                        props.append(child)
                        owner.append(i)
                        break
        if not props:
            break
        dfc = evaluate(props)
        dfc["lineage"] = owner
        dfc["round"] = r
        history.append(dfc)
        improved = 0
        for i in range(len(lin)):
            mine = dfc[dfc.lineage == i]
            if mine.empty:
                continue
            j = int(mine.fitness.idxmax())
            if float(dfc.fitness[j]) > lin[i]["fit"]:
                d_add = hamming(dfc.sequence[j], lin[i]["cur"])
                lin[i]["cur"] = dfc.sequence[j]
                lin[i]["fit"] = float(dfc.fitness[j])
                lin[i]["score"] = float(dfc.raw_score[j])
                lin[i]["drift"] += d_add
                improved += 1
        print(f"round {r}: eval={len(props)} improved={improved}/{len(lin)} | "
              f"mean score {np.mean([l['score'] for l in lin]):+.2f} | "
              f"gc {dfc.gc.mean():.3f} | nll {dfc.evo2_nll.mean():.3f} | ood {dfc.ood_z_rms.mean():.2f}", flush=True)

    best = pd.concat(history, ignore_index=True)
    best = best[best.sequence.isin([l["cur"] for l in lin])].drop_duplicates("sequence")
    best = best.sort_values("fitness", ascending=False).reset_index(drop=True)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    best.to_csv(out, index=False)
    print(f"saved {len(best)} lineage optima -> {out}", flush=True)
    print("score distribution: p50 %.2f p90 %.2f max %.2f | gc %.3f +- %.3f | nll %.3f" % (
        best.raw_score.median(), best.raw_score.quantile(.9), best.raw_score.max(),
        best.gc.mean(), best.gc.std(), best.evo2_nll.mean()), flush=True)


if __name__ == "__main__":
    main()
