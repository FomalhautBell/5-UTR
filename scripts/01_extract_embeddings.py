#!/usr/bin/env python
"""Extract Evo2-7B-262k 5'UTR embeddings: mean pooling + covariance (second-moment) pooling.

Layers blocks.24/26/28 (configurable). Covariance pooling = C = X^T X / T (uncentered
second moment, Goodfire 2026 "covariance-based sequence pooling"; they report mean-centering
does not help). A full 4096x4096 float32 C is 67 MB per sequence per layer, so we store the
exact low-rank factorisation:  X = U S V^T  =>  C = V diag(S^2/T) V^T.
Because T (108 tokens) << d (4096), rank(C) <= T and the factorisation is exact.
Reconstruct with:  C = (V * lam) @ V.T   (V: d x r float16, lam: r float32)
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"


def atomic_write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def open_mm(path, mode, dtype, shape):
    if mode == "r+" and not path.exists():
        mode = "w+"
    if mode == "w+" and path.exists():
        path.unlink()
    return np.lib.format.open_memmap(str(path), mode=mode, dtype=dtype, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="blocks.24,blocks.26,blocks.28")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    layers = [x.strip() for x in args.layers.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False) for p in args.tsv]
    df = pd.concat(frames, ignore_index=True)
    if args.limit:
        df = df.iloc[: args.limit].copy()
    n = len(df)
    seqs = df["sequence"].tolist()
    print(f"rows={n} layers={layers}", flush=True)
    idx = df[["Geneid", "source", "sequence", "RNA_label", "RNA_DNA_label",
              "RNA_mean_CPM", "DNA_mean_CPM", "RNA_DNA_reference"]].copy()
    idx.to_csv(out / "index.tsv", sep="\t", index=False)

    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    model = ck.model.to("cuda:0").eval()
    tok = ck.tokenizer
    d_model = model.config.hidden_size
    print(f"model ready hidden={d_model}", flush=True)

    tok_seqs = [tok.tokenize(s) for s in seqs]
    lengths = np.array([len(t) for t in tok_seqs], dtype=np.int32)
    T_max = int(lengths.max())
    R = T_max
    print(f"token length min/med/max = {lengths.min()}/{int(np.median(lengths))}/{T_max}", flush=True)

    meta_path = out / "extract_meta.json"
    prog_path = out / "progress.json"
    state = {"done": 0}
    if prog_path.exists():
        state = json.loads(prog_path.read_text())
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        assert meta["n"] == n and meta["layers"] == layers and meta["R"] == R, "meta mismatch"
    else:
        meta = {"n": n, "layers": layers, "R": R, "d_model": d_model,
                "model": "evo2_7b_262k", "ckpt": CKPT,
                "pooling": {"mean": "X.mean(dim=0) -> [d]",
                            "cov": "C = X^T X / T = V diag(lam) V^T ; V[d x R] float16 + lam[R] float32"},
                "input": {"files": args.tsv, "tokenizer": "CharLevelTokenizer(512), no BOS"},
                "columns": list(df.columns)}
        atomic_write(meta_path, meta)

    for L in layers:
        (out / L.replace(".", "_")).mkdir(exist_ok=True)
    arrays = {}
    for L in layers:
        p = out / L.replace(".", "_")
        mode = "r+" if state["done"] else "w+"
        arrays[L] = {
            "mean": open_mm(p / "mean.npy", mode, np.float32, (n, d_model)),
            "V": open_mm(p / "cov_basis.npy", mode, np.float16, (n, d_model, R)),
            "lam": open_mm(p / "cov_eigval.npy", mode, np.float32, (n, R)),
        }

    start = int(state["done"])
    bs = max(1, args.batch_size)
    t0 = time.time()
    order = np.argsort(lengths, kind="stable")[start:]
    idx_list = order.tolist()

    for bi in range(0, len(idx_list), bs):
        batch_idx = idx_list[bi: bi + bs]
        B = len(batch_idx)
        Tb = max(int(lengths[i]) for i in batch_idx)
        ids = np.zeros((B, Tb), dtype=np.int32)
        for j, i in enumerate(batch_idx):
            ids[j, : lengths[i]] = tok_seqs[i]
        input_ids = torch.tensor(ids, dtype=torch.int32, device="cuda:0")
        with torch.inference_mode():
            _, emb = ck(input_ids, return_embeddings=True, layer_names=layers)
        for L in layers:
            x = emb[L]
            if isinstance(x, tuple):
                x = x[0]
            x = x.float()
            keep = torch.zeros((B, Tb), dtype=torch.bool, device=x.device)
            for j, i in enumerate(batch_idx):
                keep[j, : lengths[i]] = True
            mean = (x * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True)
            Vs = arrays[L]["V"]
            lams = arrays[L]["lam"]
            for j, i in enumerate(batch_idx):
                T = int(lengths[i])
                xi = x[j, :T]
                _, S, Vh = torch.linalg.svd(xi, full_matrices=False)
                lam = (S[:R] ** 2) / T
                V = Vh[:R].T
                if V.shape[1] < R:
                    pad = torch.zeros((d_model, R - V.shape[1]), dtype=V.dtype, device=V.device)
                    V = torch.cat([V, pad], 1)
                    lam = torch.cat([lam, torch.zeros(R - lam.numel(), dtype=lam.dtype, device=lam.device)])
                Vs[i] = V.to(torch.float16).cpu().numpy()
                lams[i] = lam.cpu().numpy()
                arrays[L]["mean"][i] = mean[j].cpu().numpy()
        del emb, x, mean, keep, input_ids
        for L in layers:
            arrays[L]["mean"].flush(); arrays[L]["V"].flush(); arrays[L]["lam"].flush()
        if (bi // bs) % 25 == 0:   # Evo2 keeps its cache alive; release often
            torch.cuda.empty_cache()
        done = start + bi + B
        atomic_write(prog_path, {"done": done, "total": n,
                                 "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "elapsed_sec": round(time.time() - t0, 1)})
        if (bi // bs) % 20 == 0:
            rate = (bi + B) / max(time.time() - t0, 1e-6)
            print(f"{done}/{n} rows  {rate:.2f} seq/s  eta {int((n-done)/max(rate,1e-6))}s", flush=True)

    idx["n_tokens"] = lengths
    idx.to_csv(out / "index.tsv", sep="\t", index=False)
    atomic_write(prog_path, {"done": n, "total": n,
                             "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "elapsed_sec": round(time.time() - t0, 1), "finished": True})
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
