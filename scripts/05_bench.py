#!/usr/bin/env python
"""5'UTR benchmark: covariance pooling features x simple learners, 5-fold grouped CV.

Feature sets (per layer; the first three are label-free, covpls is fitted inside folds):
  mean      mean-pooled residual stream                      [4096]
  covpca    triu(P^T C P), P = top-64 eigenvectors of E[C]   [2080]   unsupervised
  covrp     triu(P^T C P), P = fixed random Gaussian         [2080]   unsupervised control
  covpls    PLS(20) applied to covpca, fitted per fold       [20]     supervised

Tasks per species (viral / tobacco):
  cls_rna    positive vs negative by RNA_label
  cls_ratio  positive vs negative by RNA_DNA_label
  reg_ratio  log10(RNA_DNA_reference)

Validation: 5-fold CV, groups = 90% nucleotide-identity connected components
(StratifiedGroupKFold for classification, GroupKFold for regression).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, time, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path("/data/tangchuqi/261204huangsiyu")
EMB, FEAT = ROOT / "embeddings", ROOT / "features"
TRI = np.triu_indices(64)
DF = None


def learner_pair(kind, seed=0):
    if kind == "cls":
        return {
            "ridge": lambda: RidgeClassifier(alpha=100.0),
            "knn": lambda: KNeighborsClassifier(n_neighbors=15, weights="distance", metric="cosine"),
            "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=300,
                                         early_stopping=True, n_iter_no_change=15, random_state=seed),
            "lgbm": lambda: __import__("lightgbm").LGBMClassifier(
                n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                subsample=0.9, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
                verbose=-1, n_jobs=1, random_state=seed),
            "xgb": lambda: __import__("xgboost").XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.3, reg_lambda=1.0, tree_method="hist", device="cpu",
                n_jobs=1, random_state=seed, eval_metric="logloss"),
            "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                 max_features="sqrt", n_jobs=1, random_state=seed),
        }
    return {
        "ridge": lambda: Ridge(alpha=100.0),
        "knn": lambda: KNeighborsRegressor(n_neighbors=15, weights="distance", metric="cosine"),
        "mlp": lambda: MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=300,
                                    early_stopping=True, n_iter_no_change=15, random_state=seed),
        "lgbm": lambda: __import__("lightgbm").LGBMRegressor(
            n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
            subsample=0.9, subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0,
            verbose=-1, n_jobs=1, random_state=seed),
        "xgb": lambda: __import__("xgboost").XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.3, reg_lambda=1.0, tree_method="hist", device="cpu",
            n_jobs=1, random_state=seed),
        "rf": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                            max_features="sqrt", n_jobs=1, random_state=seed),
    }


def load_features(layer, feature, rows):
    if feature == "mean":
        return np.asarray(np.load(EMB / layer / "mean.npy", mmap_mode="r")[rows], dtype=np.float32)
    f = "covpca" if feature in ("covpca", "covpls") else "covrp"
    M = np.load(FEAT / f"{layer}_{f}_k64.npy", mmap_mode="r")[rows]
    return np.asarray(M[:, TRI[0], TRI[1]], dtype=np.float32)


def make_task(df, task):
    if task == "cls_rna":
        y = df.RNA_label.map({"positive": 1, "negative": 0})
    elif task == "cls_ratio":
        y = df.RNA_DNA_label.map({"positive": 1, "negative": 0})
    else:
        v = df.RNA_DNA_reference.replace("", np.nan).astype(float)
        y = np.log10(v.where(v > 0))
    y = pd.to_numeric(y, errors="coerce")
    mask = y.notna().values
    return y.values[mask].astype(np.float32), mask


def run_cfg(cfg):
    layer, species, task, feature, lname, seed, pls_k = cfg
    sp_mask = (DF.source == species).values
    df = DF.loc[sp_mask].reset_index(drop=True)
    y, mask = make_task(df, task)
    if mask.sum() < 40:
        return None
    sub = df[mask]
    # global row indices into DF / embeddings / features (not species-local indices)
    rows = np.where(sp_mask)[0][mask]
    X = load_features(layer, feature, rows)
    groups = sub.ani_group.values
    cls = task.startswith("cls")
    ns = min(5, len(np.unique(groups)))
    if cls:
        splits = list(StratifiedGroupKFold(n_splits=ns, shuffle=True, random_state=seed)
                      .split(X, y, groups))
    else:
        splits = list(GroupKFold(n_splits=ns).split(X, y, groups))
    scores = []
    for tr, te in splits:
        Xtr, Xte = X[tr].astype(np.float32), X[te].astype(np.float32)
        ytr, yte = y[tr], y[te]
        if feature == "covpls":
            # standardise BEFORE PLS: raw covariance entries differ by orders of magnitude
            ncomp = int(min(pls_k, max(2, Xtr.shape[0] - 1), Xtr.shape[1]))
            sc0 = StandardScaler().fit(Xtr)
            Xs, Xs2 = sc0.transform(Xtr).astype(np.float32), sc0.transform(Xte).astype(np.float32)
            pls = PLSRegression(n_components=ncomp, scale=False).fit(Xs, ytr)
            Xtr = pls.transform(Xs).astype(np.float32)
            Xte = pls.transform(Xs2).astype(np.float32)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
        if not cls:
            Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
            Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
        model = learner_pair("cls" if cls else "reg", seed)[lname]()
        model.fit(Xtr, ytr.astype(int) if cls else ytr)
        if cls:
            if hasattr(model, "predict_proba"):
                score = model.predict_proba(Xte)[:, 1]
            else:
                score = model.decision_function(Xte)
            scores.append(roc_auc_score(yte, score))
        else:
            scores.append(stats.pearsonr(model.predict(Xte), yte).statistic)
    return {"layer": layer, "species": species, "task": task, "feature": feature,
            "learner": lname, "n": int(mask.sum()), "metric": "auc" if cls else "pearson_r",
            "mean": float(np.nanmean(scores)), "sd": float(np.nanstd(scores)),
            "folds": ";".join(f"{s:.4f}" for s in scores)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="blocks_24,blocks_26")
    ap.add_argument("--tasks", default="cls_rna,cls_ratio,reg_ratio")
    ap.add_argument("--features", default="mean,covpca,covrp,covpls")
    ap.add_argument("--learners", default="ridge,knn,mlp,lgbm,xgb,rf")
    ap.add_argument("--species", default="viral,tobacco")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="bench_results.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pls-k", type=int, default=20)
    args = ap.parse_args()

    global DF
    idx = pd.read_csv(EMB / "index.tsv", sep="\t")
    grp = pd.read_csv(FEAT / "ani_groups.tsv", sep="\t")
    DF = idx.merge(grp[["Geneid", "ani_group"]], on="Geneid", how="left")

    cfgs = [(l, s, t, f, m, args.seed, args.pls_k)
            for l in args.layers.split(",") for s in args.species.split(",")
            for t in args.tasks.split(",") for f in args.features.split(",")
            for m in args.learners.split(",")]
    if args.limit:
        cfgs = cfgs[: args.limit]
    print(f"{len(cfgs)} configs, {args.workers} workers", flush=True)
    out = Path(args.out)
    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_cfg, cfgs), 1):
            if r is None:
                continue
            rows.append(r)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"[{i}/{len(cfgs)}] {r['layer']} {r['species']:8s} {r['task']:9s} "
                  f"{r['feature']:7s} {r['learner']:6s} {r['metric']}={r['mean']:.4f}+-{r['sd']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()