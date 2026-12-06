#!/usr/bin/env bash
# Frozen ISA features (global embeddings, speech/image tokens, Top-200 candidates) on one GPU.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

python extract_features.py --config configs/pro_spa.yaml
