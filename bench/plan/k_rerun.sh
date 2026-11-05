#!/bin/bash
# re-runs after fixes: lmax=4 fp32 (model cache existed only after the fp64 run) and the receiver-tiled K2 point
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
bash $HERE/bench/plan/k_sweep.sh k1 --series L --where '{"lmax": 4}' > $HERE/bench/plan/cache/k_rerun1.log 2>&1
bash $HERE/bench/plan/k_sweep.sh k2 --series nodes --where '{"n": 58}' > $HERE/bench/plan/cache/k_rerun2.log 2>&1
echo RERUNDONE
