#!/bin/bash
set -euo pipefail
export LD_PRELOAD=/work/e05/e05/ogs353/turbomace-hip-20261111/host-tables-210/runtime/libgomp.so
export LD_LIBRARY_PATH=/work/e05/e05/ogs353/turbomace-hip-20261111/host-tables-210/runtime:${LD_LIBRARY_PATH-}
python -c 'import torch,turbomace; from pathlib import Path; print(sorted(set(l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in l)))'
