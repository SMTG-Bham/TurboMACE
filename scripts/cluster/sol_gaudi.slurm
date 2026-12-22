#!/bin/bash
# ASU Sol Gaudi2: build, test and benchmark the Gaudi backend as batch stages (docs/guide/gaudi.md).
#   sbatch scripts/cluster/sol_gaudi.slurm                         # build and ef
#   GAUDI_STAGES=build,bench sbatch scripts/cluster/sol_gaudi.slurm   # some of: build,ef,bench
# Stages:
#   build  bench/gaudi/build.sh (the backend's two libraries)
#   ef     energy and forces with turbomace.gaudi (tests/backends/gaudi/test_gaudi.py against the CPU fixtures)
#   bench  python -m bench.suite on bench/configs/gaudi2.json (results JSON for bench.suite compare)
# Results go to build/gaudi/results/<stage>-<job>.json[l], with the job, node, card module id and SDK
# version recorded in build/gaudi/results/env-<job>.json. The program is GAUDI_PROGRAM (default
# build/gaudi/fixtures/mp0_medium.tmace, the exported MACE-MP-0 medium checkpoint).
#SBATCH --job-name=tm-gaudi
#SBATCH --partition=gaudi
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=build/jobs/gaudi-%j.out
set -uo pipefail
# Submit from the repository root. Inside an existing allocation, `bash scripts/cluster/sol_gaudi.slurm`
# from the root works too (SLURM_SUBMIT_DIR is then the allocation's submit directory).
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
[[ -f $ROOT/scripts/cluster/sol_gaudi_env.sh ]] || ROOT=$(pwd)
cd "$ROOT"
mkdir -p build/jobs build/gaudi/results
source scripts/cluster/sol_gaudi_env.sh || exit 1
JOB=${SLURM_JOB_ID:-local}
OUT=build/gaudi/results
PROGRAM=${GAUDI_PROGRAM:-build/gaudi/fixtures/mp0_medium.tmace}
STAGES=",${GAUDI_STAGES:-build,ef},"
stage() { [[ $STAGES == *",$1,"* ]]; }
fail=0
run() { "$@" || { echo "FAILED ($?): $*"; fail=1; }; }

module_ids=""
for k in ${SLURM_JOB_GPUS//,/ }; do module_ids+="$(cat /sys/class/accel/accel$k/device/module_id 2>/dev/null),"; done
cat > "$OUT/env-$JOB.json" <<EOF
{"job": "$JOB", "host": "$(hostname)", "commit": "$(git rev-parse --short HEAD)",
 "branch": "$(git rev-parse --abbrev-ref HEAD)", "accel": "${SLURM_JOB_GPUS:-}", "module_id": "${module_ids%,}",
 "driver": "$(hl-smi -q 2>/dev/null | awk -F: '/Driver Version/ {gsub(/ /, "", $2); print $2; exit}')",
 "tpc_clang": "$(tpc-clang --version 2>/dev/null | head -1)"}
EOF
cat "$OUT/env-$JOB.json"

if stage build; then
    echo "=== build"
    run bash bench/gaudi/build.sh
fi

if [[ ! -f $PROGRAM ]] && stage ef; then
    echo "no program at $PROGRAM: export MACE-MP-0 medium there (see docs/guide/gaudi.md)"
    exit 1
fi

if stage ef; then
    echo "=== energy and forces (turbomace.gaudi)"
    run python -m pytest -q -W ignore -p no:cacheprovider tests/backends/gaudi/test_gaudi.py -rs
fi

if stage bench; then
    echo "=== bench.suite, bench/configs/gaudi2.json"
    run python -m bench.suite run --config bench/configs/gaudi2.json --output "$OUT/bench-$JOB.json"
fi

echo "done (failures: $fail)"
exit $fail
