#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
mkdir -p adapters
# Positive-only light adaptation initialised from domain-adapted adapter (avoids 20-epoch overfitting)
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/11_lora_train.py \
  --tsv data/viral_5UTR_counts.tsv --source viral --label positive \
  --init-adapter adapters/lora_viral_e2.pt \
  --out adapters/lora_viral_pos.pt \
  --epochs 3 --batch 8 --lr 2e-5 --weight-decay 0.1 \
  --dropout 0.15 --log-every 20 > lora_pos_train.log 2>&1
echo DONE_$? >> lora_pos_train.log
