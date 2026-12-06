#!/usr/bin/env bash
# Test-set evaluation: ISA -> LSSA on the ISA Top-150 -> DGSC.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

python evaluate.py --config configs/pro_spa.yaml
