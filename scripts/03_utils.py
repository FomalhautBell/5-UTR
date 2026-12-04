#!/usr/bin/env python
"""Helpers for reading the Evo2 5'UTR embedding arrays.

Arrays per layer (directory name is the layer with dots -> underscores):
    mean.npy         [N, 4096]      float32   mean pooling: X.mean(dim=0)
    cov_basis.npy    [N, 4096, 108] float16   right singular vectors V of X
    cov_eigval.npy   [N, 108]       float32   eigenvalues lam = S^2 / T

Covariance (second-moment) pooling:  C_i = (V_i * lam_i) @ V_i.T   [4096, 4096]
This is exact: rank(C) <= T = 108 tokens, so nothing is truncated.

Goodfire-style compressed embedding with learned projections L, R (4096 x k):
    M = L.T @ C @ R = (L.T @ V) * lam @ (V.T @ R)
so the 4096**2 matrix never has to be materialised for a low-rank probe.
"""
from pathlib import Path

import numpy as np


class Evo2Embeddings:
    def __init__(self, emb_dir):
        self.dir = Path(emb_dir)
        import json
        self.meta = json.loads((self.dir / "extract_meta.json").read_text())
        self.layers = self.meta["layers"]
        self.n = self.meta["n"]
        self.d = self.meta["d_model"]
        self.R = self.meta["R"]

    def _p(self, layer):
        return self.dir / layer.replace(".", "_")

    def mean(self, layer, mmap=True):
        return np.load(self._p(layer) / "mean.npy", mmap_mode="r" if mmap else None)

    def cov_factors(self, layer, mmap=True):
        mode = "r" if mmap else None
        return (np.load(self._p(layer) / "cov_basis.npy", mmap_mode=mode),
                np.load(self._p(layer) / "cov_eigval.npy", mmap_mode=mode))

    def covariance(self, layer, i):
        """Full 4096x4096 float32 second moment for one sequence."""
        V, lam = self.cov_factors(layer)
        Vi = np.asarray(V[i], dtype=np.float32)
        return (Vi * np.asarray(lam[i], dtype=np.float32)) @ Vi.T

    def cov_projected(self, layer, rows, P):
        """C projected into a k-dim subspace: (P.T C P) for the given rows -> [len(rows), k, k]."""
        V, lam = self.cov_factors(layer)
        P = np.asarray(P, dtype=np.float32)
        out = np.empty((len(rows), P.shape[1], P.shape[1]), dtype=np.float32)
        for j, i in enumerate(rows):
            Vi = np.asarray(V[i], dtype=np.float32)
            A = P.T @ Vi
            out[j] = (A * np.asarray(lam[i], dtype=np.float32)[None, :]) @ A.T
        return out

    def name(self):
        return "%s | layers=%s | n=%d | d=%d" % (self.meta["model"], ",".join(self.layers), self.n, self.d)
