#!/usr/bin/env bash
# Stage 2 (LSSA): 2 GPUs x 64 queries.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1

torchrun --rdzv_endpoint=127.0.0.1:29502 --nproc_per_node=2 \
    train_lssa.py --config configs/pro_spa.yaml
