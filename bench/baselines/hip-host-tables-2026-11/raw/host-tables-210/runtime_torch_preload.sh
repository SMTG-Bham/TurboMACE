#!/bin/bash
set -euo pipefail
export LD_PRELOAD=/mnt/lustre/a2fs-work4/work/y07/shared/python/core/pytorch/2.9.1-gpu/python/3.11.7/lib/python3.11/site-packages/torch/lib/libgomp.so
python -c 'import torch,turbomace; from pathlib import Path; from turbomace import _core; print("THREADS",torch.get_num_threads(),_core.num_threads()); print(sorted(set(l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines() if any(t in l for t in ("libgomp","libomp","libiomp")))))'
