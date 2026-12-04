#!/usr/bin/env python
"""Generate 5'UTR candidates from a LoRA-adapted Evo2 or the base model (control).

Fixes over round 1:
  - Loads exact target module list from adapter metadata (supports block-range LoRA).
  - Re-samples unconditional prompts every batch (no fixed 32-prefix lock-in).
  - Preserves exact 0..107 positional alignment:
      * Unconditional mode: samples `prompt_len` (default 1) prefix bases, generates
        `length - prompt_len` tokens, and concatenates `prompt + continuation`.
      * Conditional mode (`--prompt +`): generates `length` tokens after the 1-char tag.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from evo2 import Evo2

CKPT = "/data/tangchuqi/2604MICRO/Evo2-7B-262k/evo2_7b_262k.pt"
DEV = "cuda:0"


class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.zeros(base.in_features, r, device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=torch.float32))

    def forward(self, x):
        y = self.base(x)
        return y + (((x.float() @ self.A) @ self.B).to(y.dtype)) * self.scale


def attach_lora(model, r, alpha, targets=None):
    if not targets:
        targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")]
    for n in targets:
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], LoRALinear(model.get_submodule(n), r, alpha))
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--prompt-len", type=int, default=1, help="prefix length in unconditional mode (kept in final seq)")
    ap.add_argument("--length", type=int, default=108)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=500)
    ap.add_argument("--out", default="generated.tsv")
    ap.add_argument("--prompt", default="", help="fixed conditional tag (e.g. '+' or '-'), overrides random prompts")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    model = ck.model.to(DEV).eval()
    if args.adapter:
        meta = json.loads(Path(args.adapter).with_suffix(".json").read_text())
        targets = attach_lora(model, meta["r"], meta["alpha"], targets=meta.get("targets"))
        sd = torch.load(args.adapter, map_location=DEV)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys when loading adapter: {unexpected[:5]}")
        print(f"adapter loaded: {len(sd)} tensors across {len(targets)} modules", flush=True)

    rng = random.Random(args.seed)
    conditional = bool(args.prompt)
    if conditional:
        n_gen_tokens = args.length
    else:
        if not (1 <= args.prompt_len < args.length):
            raise ValueError(f"prompt_len must be in [1, {args.length - 1}]")
        n_gen_tokens = args.length - args.prompt_len

    outs = []
    batches = 0
    while len(outs) < args.n and batches < args.max_batches:
        batches += 1
        if conditional:
            prompts = [args.prompt] * args.batch
        else:
            prompts = ["".join(rng.choice("ACGT") for _ in range(args.prompt_len)) for _ in range(args.batch)]

        out = ck.generate(
            prompt_seqs=prompts,
            n_tokens=n_gen_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            batched=True,
            verbose=0,
        )
        seqs = out.sequences if hasattr(out, "sequences") else out[0]
        for p, s in zip(prompts, seqs):
            full = s if conditional else (p + s)
            if len(full) == args.length and set(full) <= set("ACGT"):
                outs.append(full)
        print(f"  batch {batches}: valid {len(outs)}/{args.n}", flush=True)

    seqs = outs[: args.n]
    df = pd.DataFrame({"sequence": seqs})
    df["prompt"] = args.prompt if conditional else f"rand_{args.prompt_len}"
    df["adapter"] = Path(args.adapter).name if args.adapter else "base"
    df.to_csv(args.out, sep="\t", index=False)
    acgt = all(set(s) <= set("ACGT") for s in seqs)
    gc = np.mean([(s.count("G") + s.count("C")) / len(s) for s in seqs]) if seqs else float("nan")
    print(f"saved {len(df)} -> {args.out} | all ACGT: {acgt} | GC {gc:.3f}", flush=True)


if __name__ == "__main__":
    main()
