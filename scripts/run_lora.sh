#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
mkdir -p adapters
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/11_lora_train.py \
  --tsv data/viral_5UTR_counts.tsv --source viral --out adapters/lora_viral_e2.pt \
  --epochs 2 --batch 8 --lr 5e-5 --weight-decay 0.05 \
  --r 4 --alpha 8 --dropout 0.1 --min-block 16 --max-block 26 \
  --log-every 50 > lora_train.log 2>&1
echo DONE_$? >> lora_train.log
