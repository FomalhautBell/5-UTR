#!/usr/bin/env python
"""Generate 5'UTR candidates from a LoRA-adapted Evo2 and from the base model (control)."""
import argparse, json, math, random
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

    def forward(self, x):
        y = self.base(x)
        return y + (((x.float() @ self.A) @ self.B).to(y.dtype)) * self.scale


def attach_lora(model, r, alpha):
    for n in [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")]:
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], LoRALinear(model.get_submodule(n), r, alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--prompt-len", type=int, default=4)
    ap.add_argument("--length", type=int, default=108)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="generated.tsv")
    ap.add_argument("--prompt", default="", help="fixed prompt (conditional tag), overrides random prompts")
    args = ap.parse_args()

    ck = Evo2(model_name="evo2_7b_262k", local_path=CKPT)
    model = ck.model.to(DEV).eval()
    if args.adapter:
        meta = json.loads(Path(args.adapter).with_suffix(".json").read_text())
        attach_lora(model, meta["r"], meta["alpha"])
        sd = torch.load(args.adapter, map_location=DEV)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"adapter loaded: {len(sd)} tensors, missing={len(missing)}", flush=True)

    rng = random.Random(args.seed)
    if args.prompt:
        prompts = [args.prompt] * args.batch
    else:
        prompts = ["".join(rng.choice("ACGT") for _ in range(args.prompt_len)) for _ in range(args.batch)]
    outs = []
    while len(outs) < args.n:
        out = ck.generate(prompt_seqs=prompts, n_tokens=args.length,
                          temperature=args.temperature, top_k=args.top_k,
                          batched=True, verbose=0)
        seqs = out.sequences if hasattr(out, "sequences") else out[0]
        for s in seqs:
            if len(s) == args.length and set(s) <= set("ACGT"):
                outs.append(s)
        print(f"  generated {len(outs)}", flush=True)
    seqs = outs[: args.n]
    df = pd.DataFrame({"sequence": seqs})
    df["prompt_len"] = args.prompt_len
    df["adapter"] = Path(args.adapter).name if args.adapter else "base"
    df.to_csv(args.out, sep="\t", index=False)
    acgt = all(set(s) <= set("ACGT") for s in seqs)
    print(f"saved {len(df)} -> {args.out} | all ACGT: {acgt} | GC {np.mean([(s.count('G')+s.count('C'))/len(s) for s in seqs]):.3f}", flush=True)


if __name__ == "__main__":
    main()
