#!/usr/bin/env python
"""QC + quick signal check for the extracted Evo2 5'UTR embeddings.

Writes qc_report.md and qc_metrics.json next to the arrays. This is not a model:
it only answers (1) are the arrays sane, (2) do the pooled vectors carry any
expression-efficiency signal at all.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def load_layer(emb_dir, layer):
    p = Path(emb_dir) / layer.replace(".", "_")
    return (np.load(p / "mean.npy"),
            np.load(p / "cov_basis.npy", mmap_mode="r"),
            np.load(p / "cov_eigval.npy"))


def cov_features(V, lam, P, tri, chunk=256):
    out = np.empty((V.shape[0], tri[0].shape[0]), dtype=np.float32)
    for s in range(0, V.shape[0], chunk):
        Vb = np.asarray(V[s:s + chunk], dtype=np.float32)
        lb = lam[s:s + chunk]
        A = np.einsum("dk,bdr->bkr", P, Vb)
        M = np.einsum("bkr,br,bjr->bkj", A, lb, A)
        out[s:s + chunk] = M[:, tri[0], tri[1]]
    return out


def cv_ridge(X, y, folds=5, seed=0):
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    best = None
    for alpha in (0.1, 1, 10, 100, 1000, 10000):
        rs, ns = [], []
        for tr, te in kf.split(X):
            sc = StandardScaler().fit(X[tr])
            m = Ridge(alpha=alpha).fit(sc.transform(X[tr]), y[tr])
            pred = m.predict(sc.transform(X[te]))
            rs.append(stats.pearsonr(pred, y[te]).statistic)
            ns.append(((pred - y[te]) ** 2).mean())
        score = float(np.mean(rs))
        if best is None or score > best[0]:
            best = (score, alpha, float(np.sqrt(np.mean(ns))))
    return {"pearson_r": round(best[0], 4), "alpha": best[1], "rmse": round(best[2], 4)}


def main():
    emb_dir = sys.argv[1] if len(sys.argv) > 1 else "embeddings"
    meta = json.loads((Path(emb_dir) / "extract_meta.json").read_text())
    idx = pd.read_csv(Path(emb_dir) / "index.tsv", sep="\t")
    layers, n, R, d = meta["layers"], meta["n"], meta["R"], meta["d_model"]

    rng = np.random.default_rng(0)
    k = 48
    P = (rng.standard_normal((d, k)) / np.sqrt(k)).astype(np.float32)
    tri = np.triu_indices(k)

    lines = ["# Evo2-7B-262k 5'UTR embedding QC", "",
             "- rows: %d (viral %d, tobacco %d)" % (n, (idx.source == "viral").sum(), (idx.source == "tobacco").sum()),
             "- layers: %s | hidden %d | covariance rank %d (exact: T=108 << d)" % (layers, d, R),
             "- mean pooling: mean.npy [N, 4096] float32",
             "- covariance pooling: cov_basis.npy [N, 4096, 108] float16 + cov_eigval.npy [N, 108] float32; C = (V*lam) @ V.T", ""]
    metrics = {}

    ys = idx["RNA_DNA_reference"].replace("", np.nan).astype(float)
    mask = ys.notna().values
    y = np.log10(ys[mask].values)
    lines += ["## Labels", "",
              "- RNA/DNA ratio available for %d rows" % int(mask.sum()),
              "- RNA_DNA_label: %s" % idx.RNA_DNA_label.value_counts().to_dict(),
              "- RNA_label: %s" % idx.RNA_label.value_counts().to_dict(), ""]

    is_viral = (idx.source.values == "viral").astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)

    for layer in layers:
        mean, V, lam = load_layer(emb_dir, layer)
        assert mean.shape == (n, d), mean.shape
        nrm = np.linalg.norm(mean, axis=1)
        lam_sum = lam.sum(1)
        top1 = lam[:, 0] / lam_sum
        cum8 = lam[:, :8].sum(1) / lam_sum
        nan_ct = int(np.isnan(mean).sum() + np.isnan(lam).sum())
        lines += ["## " + layer, "",
                  "- mean vector L2 norm: median %.2f (min %.2f, max %.2f)" % (np.median(nrm), nrm.min(), nrm.max()),
                  "- covariance trace: median %.3g | top-1 share %.3f | top-8 share %.3f" % (np.median(lam_sum), np.median(top1), np.median(cum8)),
                  "- NaN count: %d" % nan_ct, ""]

        aucs = []
        for tr, te in kf.split(mean):
            sc = StandardScaler().fit(mean[tr])
            m = Ridge(alpha=100.0).fit(sc.transform(mean[tr]), is_viral[tr])
            aucs.append(roc_auc_score(is_viral[te], m.predict(sc.transform(mean[te]))))
        auc = float(np.mean(aucs))
        r_mean = cv_ridge(mean[mask], y)
        Xc = cov_features(V, lam, P, tri)
        r_cov = cv_ridge(Xc[mask], y)
        lines += ["- viral vs tobacco AUC (mean pooling): %.3f" % auc,
                  "- log10(RNA/DNA) ridge probe, mean pooling: r=%.3f (alpha=%g)" % (r_mean["pearson_r"], r_mean["alpha"]),
                  "- log10(RNA/DNA) ridge probe, covariance pooling (48-d shared random projection, %d features): r=%.3f (alpha=%g)" % (tri[0].shape[0], r_cov["pearson_r"], r_cov["alpha"]),
                  ""]
        metrics[layer] = {"mean_norm_median": float(np.median(nrm)),
                          "cov_trace_median": float(np.median(lam_sum)),
                          "top1_share_median": float(np.median(top1)),
                          "nan": nan_ct, "viral_vs_tobacco_auc": round(auc, 4),
                          "probe_mean": r_mean, "probe_cov": r_cov}
        del mean, V, lam

    gc = np.array([(s.count("G") + s.count("C")) / len(s) for s in idx.sequence.values])[:, None]
    metrics["baseline_gc"] = cv_ridge(gc[mask].astype(np.float32), y)
    lines += ["## Baseline", "",
              "- GC content alone vs log10(RNA/DNA): r=%.3f" % metrics["baseline_gc"]["pearson_r"], ""]

    (Path(emb_dir) / "qc_report.md").write_text("\n".join(lines) + "\n")
    (Path(emb_dir) / "qc_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
