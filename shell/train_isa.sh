#!/usr/bin/env bash
# Stage 1 (ISA): 8 GPUs x 4 pairs per contrastive batch.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

torchrun --rdzv_endpoint=127.0.0.1:29501 --nproc_per_node=8 \
    train_isa.py --config configs/pro_spa.yaml
