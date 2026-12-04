#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
# Stage 2 conditional LoRA initialised from domain-adapted viral adapter (run_lora.sh first)
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/11_lora_train.py \
  --tsv data/viral_5UTR_counts.tsv --source viral --label positive,negative \
  --tag-labels positive,negative --tags +,- \
  --init-adapter adapters/lora_viral_e2.pt \
  --out adapters/lora_viral_cond.pt \
  --epochs 3 --batch 8 --lr 3e-5 --weight-decay 0.05 \
  --dropout 0.1 --log-every 25 > lora_cond_train.log 2>&1
echo DONE_$? >> lora_cond_train.log
