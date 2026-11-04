#!/bin/bash
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
bash $HERE/bench/plan/k_sweep.sh k6 --series replay0,replay1 > $HERE/bench/plan/cache/k_rerun3.log 2>&1
echo RERUN2DONE
