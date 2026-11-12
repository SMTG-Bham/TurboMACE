#!/bin/bash
set -euo pipefail
R=/work/e05/e05/ogs353/turbomace-hip-20261111
rocm-smi --showuniqueid --showuse --showmemuse --showpids > "$R/host-tables-210/old-rocm-before.log"
date -u > "$R/host-tables-210/old-start.txt"
python "$R/cold_phased.py" old --root "$R/baseline-feature-v3" --extensions "$R/baseline-feature-v3/python/turbomace" --assets "$R/host-tables-210/assets-r3" --output "$R/host-tables-210/old-cold" --python "$R/hip-env/bin/python" --device hip:0 --threads 1 4 16 --repeats 3
rocm-smi --showuniqueid --showuse --showmemuse --showpids > "$R/host-tables-210/old-rocm-after.log"
date -u > "$R/host-tables-210/old-end.txt"
