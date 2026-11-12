#!/bin/bash
set -euo pipefail
export LD_PRELOAD=/mnt/lustre/a2fs-work4/work/y07/shared/python/core/pytorch/2.9.1-gpu/python/3.11.7/lib/python3.11/site-packages/torch/lib/libgomp.so
export ROCR_VISIBLE_DEVICES=0
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES TM_PROFILE
exec "$@"
