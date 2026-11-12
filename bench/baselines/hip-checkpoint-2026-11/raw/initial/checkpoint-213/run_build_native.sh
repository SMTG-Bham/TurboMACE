#!/bin/bash
set -euo pipefail
ulimit -c 0
export R=/work/e05/e05/ogs353/turbomace-hip-20261111
O="$R/checkpoint-213"
cd "$R/checkout"
/bin/date -u > "$O/start.txt"
rocm-smi --showuniqueid --showmeminfo vram --showuse --showpids --json > "$O/rocm-before.json"
python "$O/apply.py" > "$O/apply.log" 2>&1
bash "$R/build_candidate_only.sh" > "$O/build.log" 2>&1
python build_tools/record_build.py --build-dir build/hip-archer2-gnu > "$O/provenance.log" 2>&1
python -u - <<'PY'
import json,os,hashlib
from pathlib import Path
from turbomace import _hip
R=Path(os.environ['R'])/'checkpoint-213'; assert _hip.device_count()==1; assert hasattr(_hip.HipEngine,'checkpointing'); p=Path(_hip.__file__); (R/'new-native.json').write_text(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'device':_hip.device_info(0),'build':_hip.build_info()},indent=2)+'\n')
PY
python -m pytest -q -W ignore tests/backends/hip/test_hip_checkpoint.py > "$O/native24.log" 2>&1
/bin/date -u > "$O/native-finished.txt"
