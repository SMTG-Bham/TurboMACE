#!/bin/bash
set -euo pipefail
ulimit -c 0
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json
python -u - <<'PY'
from turbomace import _hip
print('DEVICE',_hip.device_info(0),flush=True)
print('NATIVE_MEMORY',_hip.memory_stats(0),flush=True)
import torch
x=torch.ones(1024,device='cuda'); print('TORCH_SUM',x.sum().item(),flush=True); del x; torch.cuda.empty_cache()
PY
