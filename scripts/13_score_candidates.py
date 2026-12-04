#!/usr/bin/env python
"""Score generated candidates with the frozen-Evo2 + PCA(64) + PLS(2) + Ridge pipeline.

The scorer is trained exactly like the benchmark: layer blocks_26 covariance features,
standardised, PLS(2), Ridge(alpha=100), on the viral positive/negative labels.
Candidates are embedded by the BASE model (no LoRA), because that is the model the
scorer was fitted on.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
ROOT = Path("/data/tangchuqi/261204huangsiyu")
EMB, FEAT = ROOT / "embeddings", ROOT / "features"
LAYER = "blocks.26"
DEV = "cuda:0"


def embed(ck, seqs, basis, batch=32):
    tri = np.triu_indices(basis.shape[1])
    out = np.empty((len(seqs), tri[0].shape[0]), dtype=np.float32)
    P = torch.tensor(basis, device=DEV)
    tok = ck.tokenizer
    for s in range(0, len(seqs), batch):
        chunk = seqs[s:s + batch]
        ids = torch.tensor([tok.tokenize(x) for x in chunk], dtype=torch.int32, device=DEV)
        with torch.inference_mode():
            _, emb = ck(ids, return_embeddings=True, layer_names=[LAYER])
        X = emb[LAYER]
        X = X[0] if isinstance(X, tuple) else X      # [B, T, 4096]
        X = X.float()
        A = torch.einsum("dk,btd->bkt", P, X)        # [B, 64, T]
        M = torch.einsum("bkt,blt->bkl", A, A) / X.shape[1]
        out[s:s + len(chunk)] = M[:, tri[0], tri[1]].cpu().numpy()
        del emb, X, A, M
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--out", default="candidates_scored.csv")
    args = ap.parse_args()

    idx = pd.read_csv(EMB / "index.tsv", sep="\t")
    lib = idx[(idx.source == "viral") & idx.RNA_label.isin(["positive", "negative"])].reset_index(drop=True)
    y = lib.RNA_label.map({"positive": 1, "negative": 0}).values
    rows = lib.index.values  # library rows are contiguous inside the viral block; recompute below
    # index.tsv row order == embedding row order, so use absolute positions
    pos = np.where((idx.source == "viral") & idx.RNA_label.isin(["positive", "negative"]))[0]
    Mlib = np.load(FEAT / f"{LAYER.replace('.', '_')}_covpca_k64.npy", mmap_mode="r")[pos]
    tri = np.triu_indices(64)
    Xl = np.asarray(Mlib[:, tri[0], tri[1]], dtype=np.float32)

    sc = StandardScaler().fit(Xl)
    pls = PLSRegression(n_components=2, scale=False).fit(sc.transform(Xl), y)
    Zl = pls.transform(sc.transform(Xl)).astype(np.float32)
    zsc = StandardScaler().fit(Zl)
    clf = RidgeClassifier(alpha=100.0).fit(zsc.transform(Zl), y)
    print("scorer trained on", len(y), "labelled viral sequences", flush=True)

    basis = np.load(FEAT / "blocks_26_pca_basis.npy")
    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    ck.model = ck.model.to(DEV).eval()
    train_seqs = idx[idx.source == "viral"].sequence.tolist()

    results = []
    for path in args.candidates:
        df = pd.read_csv(path, sep="\t")
        seqs = df.sequence.tolist()
        X = embed(ck, seqs, basis)
        Z = pls.transform(sc.transform(X)).astype(np.float32)
        score = clf.decision_function(zsc.transform(Z))
        df = df.assign(raw_score=score, prob=1 / (1 + np.exp(-score)))
        df["gc"] = [(s.count("G") + s.count("C")) / len(s) for s in seqs]
        df["source_file"] = Path(path).name
        results.append(df)
        print(f"{Path(path).name}: n={len(df)} mean score {score.mean():.3f} "
              f"top {np.sort(score)[-5:].round(2)}", flush=True)

    allc = pd.concat(results, ignore_index=True)
    allc["rank"] = allc.groupby("source_file").prob.rank(ascending=False, method="first").astype(int)
    allc.sort_values(["source_file", "rank"]).to_csv(args.out, index=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
