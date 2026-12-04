#!/usr/bin/env python
"""Build covariance feature matrices for the 5'UTR benchmark.

For each layer (blocks.24, blocks.26) and a fixed compression basis P [d, k]:
    M_i = P^T C_i P,   C_i = V_i diag(lam_i) V_i^T   (exact, rank <= 108)
and we store the full k x k matrix per sequence (symmetric), so any k' <= k
variant is just a top-left block slice.

Two bases:
  pca : top-k eigenvectors of the ensemble mean second moment E[C] = mean_i C_i
        (unsupervised; no labels used)
  rp  : fixed random Gaussian projection (label-free, basis-free baseline)

Sequence grouping: 90% nucleotide identity (all sequences are exactly 108 nt, so
identity = matches / 108) -> connected components -> group id for grouped CV.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EMB = Path(sys.argv[1] if len(sys.argv) > 1 else "embeddings")
OUT = EMB.parent / "features"
OUT.mkdir(exist_ok=True)
LAYERS = ["blocks_24", "blocks_26"]
K = 64
ANI = 0.90
dev = "cuda:0"


def onehot(seqs):
    lut = {c: i for i, c in enumerate("ACGT")}
    n, L = len(seqs), len(seqs[0])
    x = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            x[i, j, lut.get(c, 0)] = 1.0
    return x.reshape(n, L * 4)


def ani_groups(seqs, thr=ANI, chunk=1024):
    n = len(seqs)
    X = torch.tensor(onehot(seqs), device=dev)
    L = len(seqs[0])
    adj = np.zeros((n, n), dtype=bool)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sim = (X[s:e] @ X.T) / L
        adj[s:e] = (sim >= thr).cpu().numpy()
    np.fill_diagonal(adj, False)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    ncomp, labels = connected_components(csr_matrix(adj), directed=False)
    return labels, ncomp, adj.sum(1)


def project_basis(V, lam, P, chunk=128):
    """M_i = (P^T V_i) diag(lam_i) (V_i^T P) for all i -> [N, k, k] float32."""
    n, d, r = V.shape
    P = np.asarray(P, dtype=np.float32)
    k = P.shape[1]
    out = np.empty((n, k, k), dtype=np.float32)
    Pt = torch.tensor(P, device=dev)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        Vb = torch.tensor(np.asarray(V[s:e], dtype=np.float32), device=dev)
        lb = torch.tensor(np.asarray(lam[s:e], dtype=np.float32), device=dev)
        A = torch.einsum("dk,bdr->bkr", Pt, Vb)
        M = torch.einsum("bkr,br,bjr->bkj", A, lb, A)
        out[s:e] = M.cpu().numpy()
        del Vb, lb, A, M
    return out


def ensemble_second_moment(V, lam, chunk=192):
    d = V.shape[1]
    acc = torch.zeros((d, d), dtype=torch.float32, device=dev)
    for s in range(0, V.shape[0], chunk):
        e = min(V.shape[0], s + chunk)
        Vb = torch.tensor(np.asarray(V[s:e], dtype=np.float32), device=dev)
        lb = torch.tensor(np.asarray(lam[s:e], dtype=np.float32), device=dev)
        acc += torch.einsum("bdr,br,bjr->dj", Vb, lb, Vb)
        del Vb, lb
    return (acc / V.shape[0]).cpu().numpy()


def main():
    idx = pd.read_csv(EMB / "index.tsv", sep="\t")
    seqs = idx.sequence.tolist()
    n = len(idx)
    print("rows", n, flush=True)

    groups, ncomp, deg = ani_groups(seqs)
    pd.DataFrame({"Geneid": idx.Geneid, "source": idx.source, "ani_group": groups}).to_csv(
        OUT / "ani_groups.tsv", sep="\t", index=False)
    sizes = pd.Series(groups).value_counts()
    print(f"ANI 90pct: {ncomp} groups | singleton {int((sizes == 1).sum())} | max group {int(sizes.max())} "
          f"| median pairs>=90pct per seq {int(np.median(deg))}", flush=True)

    meta = {"k": K, "ani_threshold": ANI, "n_groups": int(ncomp), "layers": LAYERS}
    rng = np.random.default_rng(0)
    P_rp = (rng.standard_normal((4096, K)) / np.sqrt(4096)).astype(np.float32)

    for layer in LAYERS:
        p = EMB / layer
        V = np.load(p / "cov_basis.npy", mmap_mode="r")
        lam = np.load(p / "cov_eigval.npy")
        print(layer, "building E[C] ...", flush=True)
        EC = ensemble_second_moment(V, lam)
        np.save(OUT / (layer + "_EC_trace.npy"), np.array([np.trace(EC)]))
        ECt = torch.tensor(EC, device=dev)
        evals, evecs = torch.linalg.eigh(ECt)
        evals = evals.flip(0).cpu().numpy()
        evecs = evecs.flip(1)
        P_pca = evecs[:, :K].cpu().numpy().astype(np.float32)
        frac = float(evals[:K].sum() / evals.sum())
        print(layer, "top-%d PCA directions capture %.4f of E[C] trace" % (K, frac), flush=True)
        del ECt, evecs

        for name, P in (("pca", P_pca), ("rp", P_rp)):
            M = project_basis(V, lam, P)
            np.save(OUT / ("%s_cov%s_k%d.npy" % (layer, name, K)), M)
            print(layer, name, "->", M.shape, "%.1f MB" % (M.nbytes / 1e6), flush=True)
            del M
        np.save(OUT / (layer + "_pca_basis.npy"), P_pca)
        np.save(OUT / (layer + "_pca_evals.npy"), evals[:K].astype(np.float32))
        meta[layer] = {"pca_trace_fraction": round(frac, 5),
                       "ec_trace": float(np.trace(EC))}
        del V, lam, EC, P_pca

    (OUT / "features_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
