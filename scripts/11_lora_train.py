#!/usr/bin/env python
"""LoRA fine-tuning of Evo2-7B-262k on the 5'UTR library (causal LM).

Manual LoRA (no peft): wraps nn.Linear layers inside a clean block range
(default blocks.16..26, avoiding massive-activation blocks >= 28), with
LoRA dropout, weight decay, stratified validation, and best-val checkpointing.

Usage:
  # Stage 1: domain adaptation on all viral 5'UTRs
  python 11_lora_train.py --tsv data/viral_5UTR_counts.tsv --source viral \
      --out adapters/lora_viral.pt --epochs 2 --batch 8 --lr 5e-5 --r 4 --alpha 8

  # Stage 2: conditional adaptation initialised from Stage 1
  python 11_lora_train.py --tsv data/viral_5UTR_counts.tsv --source viral \
      --label positive,negative --tag-labels positive,negative --tags +,- \
      --init-adapter adapters/lora_viral.pt --out adapters/lora_viral_cond.pt \
      --epochs 3 --batch 8 --lr 3e-5
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
DEV = "cuda:0"
IUPAC_BASES = set("ACGTURYSWKMBDHVNacgturyswkmbdhvn")


class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8, dropout=0.1):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(base.in_features, r, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        y = self.base(x)
        h = self.drop(x.float())
        return y + (((h @ self.A) @ self.B).to(y.dtype)) * self.scale


def clear_inference_flags(model):
    with torch.inference_mode(False):
        for module in model.modules():
            for k, p in list(module._parameters.items()):
                if p is not None:
                    module._parameters[k] = nn.Parameter(p.detach().clone())


def select_lora_targets(model, min_block=16, max_block=26):
    targets = []
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        match = re.match(r"^blocks\.(\d+)\.", n)
        if not match:
            continue
        blk = int(match.group(1))
        if min_block <= blk <= max_block:
            targets.append(n)
    return targets


def attach_lora(model, r, alpha, dropout=0.1, targets=None, min_block=16, max_block=26):
    if targets is None:
        targets = select_lora_targets(model, min_block=min_block, max_block=max_block)
    for n in targets:
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], LoRALinear(model.get_submodule(n), r, alpha, dropout))
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
    return targets


def stratified_split(labels, val_frac, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    val_idx, train_idx = [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_v = max(1, int(round(len(idx) * val_frac))) if len(idx) >= 5 else 0
        val_idx.append(idx[:n_v])
        train_idx.append(idx[n_v:])
    val_idx = np.concatenate(val_idx) if any(len(a) for a in val_idx) else np.array([0])
    train_idx = np.concatenate(train_idx)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


@torch.no_grad()
def eval_loss(model, ids_all, val_idx, batch_size):
    was_train = model.training
    model.eval()
    total_loss, total_tok = 0.0, 0
    for bi in range(0, len(val_idx), batch_size):
        b = val_idx[bi: bi + batch_size]
        xv = torch.from_numpy(ids_all[b]).to(DEV)
        out = model(xv)
        logits = out[0] if isinstance(out, tuple) else out
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            xv[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_tok += xv[:, 1:].numel()
    if was_train:
        model.train()
    return total_loss / max(1, total_tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default="data/viral_5UTR_counts.tsv")
    ap.add_argument("--source", default="viral")
    ap.add_argument("--label", default="", help="optional RNA_label subset, e.g. positive,negative")
    ap.add_argument("--out", default="adapters/lora.pt")
    ap.add_argument("--init-adapter", default="", help="optional LoRA checkpoint to initialise from")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--min-block", type=int, default=16, help="first block to attach LoRA")
    ap.add_argument("--max-block", type=int, default=26, help="last block to attach LoRA (<28 avoids massive activations)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=0, help="eval val_loss every N steps (0 = twice per epoch)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag-labels", default="", help="conditional mode: labels to tag, e.g. positive,negative")
    ap.add_argument("--tags", default="+,-", help="one-char non-IUPAC tags matching --tag-labels")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.tsv, sep="\t")
    df = df[df.source == args.source] if args.source else df
    if args.label:
        keep = [x.strip() for x in args.label.split(",")]
        df = df[df.RNA_label.isin(keep)]
    df = df.reset_index(drop=True)
    seqs = df.sequence.tolist()
    print(f"sequences {len(seqs)} (source={args.source}, label={args.label or 'all'})", flush=True)
    print("label counts:", df.RNA_label.value_counts().to_dict(), flush=True)

    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    model, tok = ck.model, ck.tokenizer
    print("loaded", flush=True)
    clear_inference_flags(model)
    model = model.to(DEV)

    init_targets = None
    if args.init_adapter:
        init_meta = json.loads(Path(args.init_adapter).with_suffix(".json").read_text())
        args.r = init_meta["r"]
        args.alpha = init_meta["alpha"]
        init_targets = init_meta.get("targets")
        print(f"initialising from {args.init_adapter} (r={args.r}, alpha={args.alpha})", flush=True)

    targets = attach_lora(
        model, args.r, args.alpha, dropout=args.dropout,
        targets=init_targets, min_block=args.min_block, max_block=args.max_block,
    )
    if args.init_adapter:
        sd0 = torch.load(args.init_adapter, map_location=DEV)
        missing, unexpected = model.load_state_dict(sd0, strict=False)
        print(f"loaded init adapter: {len(sd0)} tensors, unexpected={len(unexpected)}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"lora targets {len(targets)} (blocks {args.min_block}..{args.max_block}) | trainable {n_train/1e6:.2f} M", flush=True)

    if args.tag_labels:
        labs = [x.strip() for x in args.tag_labels.split(",")]
        tags = [x.strip() for x in args.tags.split(",")]
        assert len(labs) == len(tags), "--tag-labels and --tags length mismatch"
        for t in tags:
            if len(t) != 1:
                raise ValueError(f"Tag {t!r} must be a single character")
            if t in IUPAC_BASES:
                print(f"WARNING: tag {t!r} is an IUPAC nucleotide symbol; prefer non-IUPAC chars like + / -", flush=True)
        mapping = dict(zip(labs, tags))
        tags_per = df.RNA_label.map(mapping)
        keep = tags_per.notna().values
        seqs = [s for s, k in zip(seqs, keep) if k]
        strat_labels = df.RNA_label.values[keep].astype(str)
        tags_per = tags_per[keep].tolist()
        ids_all = np.stack([tok.tokenize(t + s) for t, s in zip(tags_per, seqs)]).astype(np.int64)
        print("conditional tags:", mapping, "| per-class:", pd.Series(tags_per).value_counts().to_dict(), flush=True)
    else:
        strat_labels = df.RNA_label.fillna("none").astype(str).values
        ids_all = np.stack([tok.tokenize(s) for s in seqs]).astype(np.int64)

    train_idx, val_idx = stratified_split(strat_labels, args.val_frac, seed=args.seed)
    print(f"train {len(train_idx)} val {len(val_idx)} len {ids_all.shape[1]}", flush=True)

    base_val = eval_loss(model, ids_all, val_idx, args.batch)
    print(f"step 0 (init/base) VAL loss {base_val:.4f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_idx) / args.batch))
    total_steps = max(1, int(round(steps_per_epoch * args.epochs)))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    eval_every = args.eval_every if args.eval_every > 0 else max(10, steps_per_epoch // 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    best_val = base_val
    best_step = 0
    best_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    rng = np.random.default_rng(args.seed)
    model.train()
    t0 = time.time()
    losses = []
    val_history = [{"step": 0, "val_loss": base_val}]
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
            if step % eval_every == 0 or step == total_steps:
                vl = eval_loss(model, ids_all, val_idx, args.batch)
                val_history.append({"step": step, "val_loss": vl})
                marker = " *" if vl < best_val else ""
                print(f"  [eval step {step}] VAL loss {vl:.4f} (best {min(best_val, vl):.4f}){marker}", flush=True)
                if vl < best_val:
                    best_val = vl
                    best_step = step
                    best_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    final_val = val_history[-1]["val_loss"]
    print(f"DONE | base_val={base_val:.4f} | final_val={final_val:.4f} | best_val={best_val:.4f} @ step {best_step}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_sd, out)
    meta = {
        "r": args.r, "alpha": args.alpha, "dropout": args.dropout,
        "min_block": args.min_block, "max_block": args.max_block,
        "targets": targets, "steps": step, "best_step": best_step,
        "tag_labels": args.tag_labels, "tags": args.tags,
        "init_adapter": args.init_adapter,
        "base_val_loss": base_val, "val_loss": best_val, "final_val_loss": final_val,
        "val_history": val_history,
        "train_loss": float(np.mean(losses[-args.log_every:])) if losses else float("nan"),
        "n_seq": len(seqs), "source": args.source, "label": args.label,
        "tsv": args.tsv, "epochs": args.epochs, "batch": args.batch,
        "lr": args.lr, "weight_decay": args.weight_decay,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("SAVED best checkpoint ->", out, flush=True)


if __name__ == "__main__":
    main()
