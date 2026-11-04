#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-g1
mk() { python3 bench/plan/g1case_dev.py "$@"; }
for spec in "ts-tm D3 {\"optimizer\":\"lbfgs\",\"cell\":true,\"fmax\":0.05,\"n\":20,\"repeats\":2}" "ts-mt D3 {\"optimizer\":\"fire\",\"cell\":false,\"fmax\":0.05,\"n\":20}"; do
  set -- $spec
  c=$(python3 bench/plan/g1case_dev.py $1 $2 "$3")
  bash bench/plan/run_g1.sh tm python -m bench.plan.drv worker "$c" 2>&1 | grep -E "^RESULT|Error|Traceback" | cut -c1-1500
done
