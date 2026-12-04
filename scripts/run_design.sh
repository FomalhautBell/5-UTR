#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
PY=/data/tangchuqi/miniconda3/envs/Evo2/bin/python
$PY -u scripts/12_generate.py --adapter adapters/lora_viral_extremes.pt --n 3000 --out gen_ext.tsv > design_run.log 2>&1
$PY -u scripts/13_score_candidates.py --candidates gen_ext.tsv gen_lora.tsv gen_base.tsv --out candidates_scored2.csv >> design_run.log 2>&1
$PY -u scripts/14_filter_candidates.py --scored candidates_scored2.csv --min-score 0.78 --max-identity 0.50 --top 200 --out design_candidates.tsv >> design_run.log 2>&1
echo DONE_$? >> design_run.log
