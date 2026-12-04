#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/05_bench.py --workers 16 --out bench_results.csv > bench.log 2>&1
echo DONE_$? >> bench.log
