#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/05_bench.py --workers 16 --pls-k 2 --out bench_results_v2.csv > bench_v2.log 2>&1
echo DONE_$? >> bench_v2.log
