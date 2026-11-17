#!/bin/bash
# #312: digests of the att halo case per ISA, config and thread count
cd $W
PY=$W/.venv-cluster/bin/python
$PY - <<'PYEOF'
import sys
sys.path.insert(0, "tests")
from support.model_cases import make_variant_cases
for name in ("att", "residual"):
    prog, _ = make_variant_cases(name)[0]
    prog.save(f"/rds/projects/s/scanlodo-sse-workflows/TurboMACE/cache/tmp/diag312-{name}.tmace")
PYEOF
for isa in base v3 v4; do for name in att residual; do for cfg in "TM_HALO_PAR=0 TM_HALO_OVW=0" "TM_HALO_OVW=0" "TM_HALO_PAR=0" "TM_X=1"; do for t in 1 2 4 16; do
  echo "$isa $name [$cfg] t$t $(env TM_ISA=$isa $cfg OMP_NUM_THREADS=$t $PY tests/support/halo_digest.py /rds/projects/s/scanlodo-sse-workflows/TurboMACE/cache/tmp/diag312-$name.tmace fp64 | grep DIGEST | cut -c1-90)"
done; done; done; done
