#!/usr/bin/env python
"""Score generated candidates with a 5-fold ensemble of frozen-Evo2 + PCA(64) + PLS(2) + Ridge.

Improvements over round 1:
  - 5-fold StratifiedGroupKFold ensemble (mean raw_score + epistemic score_std).
  - Platt-calibrated probability fitted on out-of-fold decision scores (instead of raw sigmoid).
  - OOD distance (`ood_z_rms`: RMS standardized distance in 2080-d covpca space relative to the
    real viral library) to flag out-of-distribution / reward-hacked sequences.
  - Free Evo2 base NLL (`evo2_nll`) extracted from the same forward pass (logits were previously
    discarded) to measure sequence naturalness.
  - Optional `--check-library` diagnostic: scores all real viral sequences by RNA_label
    (positive / middle / negative / ineligible) and checks correlation with GC and DNA_mean_CPM.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
ROOT = Path("/data/tangchuqi/261204huangsiyu")
EMB, FEAT = ROOT / "embeddings", ROOT / "features"
LAYER = "blocks.26"
DEV = "cuda:0"


def embed_and_nll(ck, seqs, basis, batch=32):
    """Return (covpca_triu [N, 2080], mean_nll [N]) from one frozen Evo2 forward pass."""
    tri = np.triu_indices(basis.shape[1])
    out = np.empty((len(seqs), tri[0].shape[0]), dtype=np.float32)
    nlls = np.empty(len(seqs), dtype=np.float32)
    P = torch.tensor(basis, device=DEV)
    tok = ck.tokenizer
    for s in range(0, len(seqs), batch):
        chunk = seqs[s: s + batch]
        ids = torch.tensor([tok.tokenize(x) for x in chunk], dtype=torch.int64, device=DEV)
        with torch.inference_mode():
            logits_out, emb = ck(ids, return_embeddings=True, layer_names=[LAYER])
        logits = logits_out[0] if isinstance(logits_out, tuple) else logits_out
        # Per-sequence mean NLL on next-token prediction
        lp = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1),
            reduction="none",
        ).view(len(chunk), -1)
        nlls[s: s + len(chunk)] = lp.mean(dim=1).cpu().numpy()

        X = emb[LAYER]
        X = X[0] if isinstance(X, tuple) else X  # [B, T, 4096]
        X = X.float()
        A = torch.einsum("dk,btd->bkt", P, X)    # [B, 64, T]
        M = torch.einsum("bkt,blt->bkl", A, A) / X.shape[1]
        out[s: s + len(chunk)] = M[:, tri[0], tri[1]].cpu().numpy()
        del logits_out, logits, lp, emb, X, A, M
    return out, nlls


class EnsembleScorer:
    def __init__(self, n_components=2, alpha=100.0, n_splits=5, seed=0):
        self.n_components = n_components
        self.alpha = alpha
        self.n_splits = n_splits
        self.seed = seed
        self.models = []
        self.calibrator = None
        self.lib_scaler = None
        self.oof_scores = None

    def fit(self, X_lab, y_lab, groups, X_all_viral):
        # OOD reference fitted on the full viral library (not just extremes)
        self.lib_scaler = StandardScaler().fit(X_all_viral)

        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        oof = np.zeros(len(y_lab), dtype=np.float32)
        self.models = []
        for tr, te in sgkf.split(X_lab, y_lab, groups):
            sc = StandardScaler().fit(X_lab[tr])
            Xtr_s = sc.transform(X_lab[tr])
            pls = PLSRegression(n_components=self.n_components, scale=False).fit(Xtr_s, y_lab[tr])
            Ztr = pls.transform(Xtr_s).astype(np.float32)
            zsc = StandardScaler().fit(Ztr)
            clf = RidgeClassifier(alpha=self.alpha).fit(zsc.transform(Ztr), y_lab[tr])

            Zte = pls.transform(sc.transform(X_lab[te])).astype(np.float32)
            oof[te] = clf.decision_function(zsc.transform(Zte))
            self.models.append((sc, pls, zsc, clf))

        self.oof_scores = oof
        self.calibrator = LogisticRegression(C=1.0).fit(oof[:, None], y_lab)
        auc = roc_auc_score(y_lab, oof)
        ap = average_precision_score(y_lab, oof)
        p90 = float(np.quantile(oof, 0.90))
        print(f"5-fold OOF: AUC={auc:.4f} | AP={ap:.4f} | labelled p90={p90:.3f}", flush=True)
        return self

    def predict(self, X):
        preds = np.stack([
            clf.decision_function(zsc.transform(pls.transform(sc.transform(X)).astype(np.float32)))
            for sc, pls, zsc, clf in self.models
        ], axis=0)
        mean_score = preds.mean(axis=0)
        std_score = preds.std(axis=0)
        prob = self.calibrator.predict_proba(mean_score[:, None])[:, 1]
        z = self.lib_scaler.transform(X)
        ood_z_rms = np.sqrt(np.mean(z ** 2, axis=1))
        return mean_score, std_score, prob, ood_z_rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--out", default="candidates_scored.csv")
    ap.add_argument("--check-library", action="store_true",
                    help="print score/OOD/GC/DNA-CPM diagnostics across all viral RNA_label groups")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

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

    scorer = EnsembleScorer(n_components=2, alpha=100.0, n_splits=5, seed=0).fit(X_lab, y, groups, X_viral)
    _, _, _, lib_ood = scorer.predict(X_viral)
    print(f"real viral library OOD z_rms: p50={np.quantile(lib_ood, 0.50):.2f} "
          f"p95={np.quantile(lib_ood, 0.95):.2f} p99={np.quantile(lib_ood, 0.99):.2f}", flush=True)

    if args.check_library:
        v_score, v_std, v_prob, v_ood = scorer.predict(X_viral)
        vdf = idx.iloc[viral_pos].copy()
        vdf["raw_score"] = v_score
        vdf["ood_z_rms"] = v_ood
        vdf["gc"] = [(s.count("G") + s.count("C")) / len(s) for s in vdf.sequence]
        print("\n=== Real viral library diagnostics by RNA_label ===", flush=True)
        for lab, g in vdf.groupby("RNA_label", dropna=False):
            print(f"  {str(lab):12s} n={len(g):4d} | score mean={g.raw_score.mean():+.3f} "
                  f"p50={g.raw_score.median():+.3f} p90={g.raw_score.quantile(0.90):+.3f} "
                  f"| GC={g.gc.mean():.3f} | ood_p90={g.ood_z_rms.quantile(0.90):.2f}", flush=True)
        r_gc = stats.spearmanr(vdf.raw_score, vdf.gc).statistic
        dna = pd.to_numeric(vdf.DNA_mean_CPM, errors="coerce")
        valid_dna = dna.notna() & (dna > 0)
        r_dna = stats.spearmanr(vdf.loc[valid_dna, "raw_score"], dna[valid_dna]).statistic if valid_dna.sum() > 10 else np.nan
        print(f"  Spearman(score, GC) = {r_gc:+.3f} | Spearman(score, DNA_mean_CPM>0) = {r_dna:+.3f}\n", flush=True)

    if not args.candidates:
        return

    basis = np.load(FEAT / "blocks_26_pca_basis.npy")
    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    ck.model = ck.model.to(DEV).eval()

    results = []
    for path in args.candidates:
        df = pd.read_csv(path, sep="\t")
        seqs = df.sequence.tolist()
        X, nll = embed_and_nll(ck, seqs, basis, batch=args.batch)
        score, score_std, prob, ood_z = scorer.predict(X)
        df = df.assign(
            raw_score=score,
            score_std=score_std,
            prob=prob,
            ood_z_rms=ood_z,
            evo2_nll=nll,
            gc=[(s.count("G") + s.count("C")) / len(s) for s in seqs],
            source_file=Path(path).name,
        )
        results.append(df)
        print(f"{Path(path).name}: n={len(df)} | score mean={score.mean():+.3f} "
              f"top5={np.sort(score)[-5:].round(2)} | nll={nll.mean():.3f} | ood_p50={np.median(ood_z):.2f}", flush=True)

    allc = pd.concat(results, ignore_index=True)
    allc["rank"] = allc.groupby("source_file").raw_score.rank(ascending=False, method="first").astype(int)
    allc.sort_values(["source_file", "rank"]).to_csv(args.out, index=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
