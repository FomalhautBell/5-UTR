#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
mkdir -p adapters
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/11_lora_train.py \
  --tsv data/viral_5UTR_counts.tsv --source viral --label positive \
  --out adapters/lora_viral_pos.pt \
  --epochs 20 --batch 8 --lr 2e-4 --r 8 --alpha 16 --log-every 50 > lora_pos_train.log 2>&1
echo DONE_$? >> lora_pos_train.log
