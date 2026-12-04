#!/usr/bin/env bash
set -e
cd /data/tangchuqi/261204huangsiyu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/data/tangchuqi/miniconda3/envs/Evo2/bin/python -u scripts/04_features.py embeddings > build_features.log 2>&1
echo DONE_$? >> build_features.log
