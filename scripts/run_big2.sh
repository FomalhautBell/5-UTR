#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
PY=/data/tangchuqi/miniconda3/envs/Evo2/bin/python
echo "=== top-up 18000 more H  $(date +%T)" >> big2_run.log
$PY -u scripts/12_generate.py --adapter adapters/lora_viral_cond.pt --prompt H --n 18000 \
    --batch 64 --max-batches 300 --out gen_H_more.tsv >> big2_run.log 2>&1
echo "=== merge $(date +%T)" >> big2_run.log
$PY - <<'PYEOF' >> big2_run.log 2>&1
import pandas as pd
a = pd.read_csv("gen_H_big.tsv", sep="\t")
b = pd.read_csv("gen_H_more.tsv", sep="\t")
c = pd.concat([a, b], ignore_index=True).drop_duplicates("sequence")
c.to_csv("gen_H_all.tsv", sep="\t", index=False)
print(f"merged {len(a)} + {len(b)} -> {len(c)} unique")
PYEOF
echo "=== prefilter $(date +%T)" >> big2_run.log
$PY -u scripts/18_prefilter.py --in gen_H_all.tsv --out prefiltered_all.tsv >> big2_run.log 2>&1
echo "=== score $(date +%T)" >> big2_run.log
$PY -u scripts/13_score_candidates.py --candidates prefiltered_all.tsv --batch 64 --out prefiltered_all_scored.csv >> big2_run.log 2>&1
echo "=== islands 1000 $(date +%T)" >> big2_run.log
$PY -u scripts/17_optimize_islands.py --scored prefiltered_all_scored.csv --source-file prefiltered_all.tsv \
    --lineages 1000 --children 4 --rounds 8 --max-drift 16 --out optimized_islands_1000.csv >> big2_run.log 2>&1
echo "DONE_$? $(date +%T)" >> big2_run.log
