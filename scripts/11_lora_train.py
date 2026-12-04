#!/usr/bin/env python
"""LoRA fine-tuning of Evo2-7B-262k on the 5'UTR library (causal LM).

Manual LoRA (no peft): wraps every nn.Linear inside blocks.* with a low-rank
adapter. The checkpoint is loaded inside torch.inference_mode() by vortex, so all
parameters are re-registered once outside inference mode before autograd is used.

Usage:
  python 11_lora_train.py --tsv data/viral_5UTR_counts.tsv --source viral \
      --out adapters/lora_viral.pt --epochs 3 --batch 8 --lr 2e-4 --max-steps 0
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
DEV = "cuda:0"


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(base.in_features, r, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        y = self.base(x)
        return y + (((x.float() @ self.A) @ self.B).to(y.dtype)) * self.scale


def clear_inference_flags(model):
    with torch.inference_mode(False):
        for module in model.modules():
            for k, p in list(module._parameters.items()):
                if p is not None:
                    module._parameters[k] = nn.Parameter(p.detach().clone())


def attach_lora(model, r, alpha):
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")]
    for n in targets:
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], LoRALinear(model.get_submodule(n), r, alpha))
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="data/viral_5UTR_counts.tsv")
    ap.add_argument("--source", default="viral")
    ap.add_argument("--label", default="", help="optional RNA_label subset, e.g. positive")
    ap.add_argument("--out", default="adapters/lora.pt")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--tag-labels", default="", help="conditional mode: labels to tag, e.g. positive,negative")
    ap.add_argument("--tags", default="H,L", help="one-character tags matching --tag-labels")
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    df = df[df.source == args.source] if args.source else df
    if args.label:
        keep = [x.strip() for x in args.label.split(",")]
        df = df[df.RNA_label.isin(keep)]
    seqs = df.sequence.tolist()
    print(f"sequences {len(seqs)} (source={args.source}, label={args.label or 'all'})", flush=True)
    print("label counts:", df.RNA_label.value_counts().to_dict(), flush=True)

    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    model, tok = ck.model, ck.tokenizer
    print("loaded", flush=True)
    clear_inference_flags(model)
    model = model.to(DEV)
    targets = attach_lora(model, args.r, args.alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"lora targets {len(targets)} | trainable {n_train/1e6:.2f} M", flush=True)

    if args.tag_labels:
        labs = [x.strip() for x in args.tag_labels.split(",")]
        tags = [x.strip() for x in args.tags.split(",")]
        mapping = dict(zip(labs, tags))
        tags_per = df.RNA_label.map(mapping)
        keep = tags_per.notna().values
        seqs = [s for s, k in zip(seqs, keep) if k]
        tags_per = tags_per[keep].tolist()
        ids_all = np.stack([tok.tokenize(t + s) for t, s in zip(tags_per, seqs)]).astype(np.int64)
        print("conditional tags:", mapping, "| per-class:", pd.Series(tags_per).value_counts().to_dict(), flush=True)
    else:
        ids_all = np.stack([tok.tokenize(s) for s in seqs]).astype(np.int64)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(seqs))
    n_val = max(1, int(len(seqs) * args.val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    print(f"train {len(train_idx)} val {len(val_idx)} len {ids_all.shape[1]}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    model.train()
    t0 = time.time()
    losses = []
    step = 0
    while step < total_steps:
        rng.shuffle(train_idx)
        for bi in range(0, len(train_idx), args.batch):
            if step >= total_steps:
                break
            batch = train_idx[bi: bi + args.batch]
            if len(batch) < 2:
                continue
            x = torch.from_numpy(ids_all[batch]).to(DEV)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                print(f"step {step}/{total_steps} loss {np.mean(losses[-args.log_every:]):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s "
                      f"peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)

    model.eval()
    with torch.no_grad():
        xv = torch.from_numpy(ids_all[val_idx]).to(DEV)
        out = model(xv)
        logits = out[0] if isinstance(out, tuple) else out
        val_loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(), xv[:, 1:].reshape(-1)).item()
    print(f"VAL loss {val_loss:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(sd, out)
    meta = {"r": args.r, "alpha": args.alpha, "targets": targets, "steps": step,
            "tag_labels": args.tag_labels, "tags": args.tags,
            "val_loss": val_loss, "train_loss": float(np.mean(losses[-200:])),
            "n_seq": len(seqs), "source": args.source, "label": args.label,
            "tsv": args.tsv, "epochs": args.epochs, "batch": args.batch, "lr": args.lr}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    main()
