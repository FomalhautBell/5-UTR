#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
PY=/data/tangchuqi/miniconda3/envs/Evo2/bin/python
$PY -u scripts/12_generate.py --adapter adapters/lora_viral_e3.pt --n 600 --out gen_lora.tsv > gen_base.log 2>&1
$PY -u scripts/12_generate.py --n 600 --out gen_base.tsv >> gen_base.log 2>&1
echo DONE_$? >> gen_base.log
