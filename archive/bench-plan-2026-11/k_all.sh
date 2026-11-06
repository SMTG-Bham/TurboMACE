#!/bin/bash
# all kernel sweeps in sequence; logs in bench/plan/cache/k_<name>.log. srun --jobid=<id> --overlap -n 1 -c 32 bash bench/plan/k_all.sh "k1 k2 ..."
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
for n in ${1:-k1 k2 k3 k4 k5 k6 k7}; do
  echo "=== $n $(date +%T)"; bash $HERE/bench/plan/k_sweep.sh $n > $HERE/bench/plan/cache/k_$n.log 2>&1
done; echo ALLDONE
