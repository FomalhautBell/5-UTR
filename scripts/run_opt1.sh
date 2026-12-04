#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/15_optimize_utr.py \
  --seeds gen_H.tsv --pop 64 --children 4 --rounds 15 --out optimized_round1.csv > opt_round1.log 2>&1
echo DONE_$? >> opt_round1.log
