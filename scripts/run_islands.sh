#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/17_optimize_islands.py \
  --lineages 80 --children 4 --rounds 8 --max-drift 16 --out optimized_islands.csv > opt_islands.log 2>&1
echo DONE_$? >> opt_islands.log
