#!/bin/bash
set -euo pipefail
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/host-tables-210"
/bin/date -u > "$O/followon-start.txt"
hostname > "$O/followon-node.txt"
rocm-smi --showuniqueid --json > "$O/followon-identity.json"
python -u - <<'PY'
import json,os
from pathlib import Path
R=Path(os.environ['R'])/'host-tables-210'; d=json.loads((R/'followon-identity.json').read_text()); assert 'nid200004' in (R/'followon-node.txt').read_text(); assert '6f2327d18f86aa35' in json.dumps(d.get('card0',{})).lower(),d
record={k:os.environ.get(k) for k in ('LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}; (R/'followon-environment.json').write_text(json.dumps(record,indent=2)+'\n'); print('FOLLOWON_SAME_NODE_GPU0_ENV',record,flush=True)
PY
python "$O/profile_only.py" --cold "$O/cold-comparison" --output "$O/profiles-followon" --models nonlinear omat
