#!/bin/bash
# ASU Sol Gaudi2: the Gaudi port's experiments as batch stages (archive/reports/gaudi.md).
#   sbatch scripts/cluster/sol_gaudi.slurm                         # all stages
#   GAUDI_STAGES=build,e3 sbatch scripts/cluster/sol_gaudi.slurm   # some of: build,smoke,e1py,e3,e4,ef,bench
# Stages:
#   build  bench/gaudi/build.sh (TPC objects, glue libraries, e0_smoke/e1_custom/e2_bandwidth/run_node)
#   smoke  E0 runtime smoke test and E2 bandwidth micro-benchmarks (JSON)
#   e1py   E1 last check: the Synapse route inside Python with torch loaded (bench/gaudi/e1_python.py)
#   e3     conv forward and backward kernels: float64 checks on a 2k-atom graph, then timings at
#          10k atoms x 60 neighbours for both radial paths (JSON lines)
#   ef     energy and forces with turbomace.gaudi (tests/backends/gaudi/test_gaudi.py against the CPU fixtures)
#   bench  python -m bench.suite on bench/configs/gaudi2.json (results JSON for bench.suite compare)
#   e4     radial path R0 against R1 including the matrix-engine GEMMs and their overlap, and R1's
#          hidden-layer spline kernels (JSON lines)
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
STAGES=",${GAUDI_STAGES:-build,smoke,e1py,ef,e3,e4},"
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

if stage smoke; then
    echo "=== E0 smoke, E2 bandwidth"
    run build/gaudi/e0_smoke > "$OUT/e0-$JOB.json"
    run build/gaudi/e2_bandwidth build/gaudi/libtm_bench.so build/gaudi > "$OUT/e2-$JOB.json"
fi

if [[ ! -f $PROGRAM ]] && { stage e1py || stage ef || stage e3 || stage e4; }; then
    echo "no program at $PROGRAM: export MACE-MP-0 medium there (see archive/reports/gaudi.md)"
    exit 1
fi

if stage e1py; then
    echo "=== E1 inside Python"
    run python bench/gaudi/e1_python.py "$PROGRAM"
fi

if stage ef; then
    echo "=== energy and forces (turbomace.gaudi)"
    run python -m pytest -q -W ignore -p no:cacheprovider tests/backends/gaudi/test_gaudi.py -rs
fi

if stage bench; then
    echo "=== bench.suite, bench/configs/gaudi2.json"
    run python -m bench.suite run --config bench/configs/gaudi2.json --output "$OUT/bench-$JOB.json"
fi

if stage e3; then
    echo "=== E3 checks (2k atoms)"
    J=$OUT/e3-$JOB.jsonl
    run python bench/gaudi/e3_conv.py "$PROGRAM" --atoms 2000 --reps 3 >> "$J"
    run python bench/gaudi/e3_conv.py "$PROGRAM" --atoms 2000 --reps 3 --radial input --reg-acc 4 >> "$J"
    for r in spline input; do
        run python bench/gaudi/e3_conv_bwd.py "$PROGRAM" --atoms 2000 --reps 3 --radial "$r" >> "$J"
    done
    run python bench/gaudi/e3_conv_bwd.py "$PROGRAM" --op 4 --atoms 2000 --reps 3 --no-sender-grad >> "$J"
    echo "=== E3 timings (10k atoms x 60)"
    run python bench/gaudi/e3_conv.py "$PROGRAM" --no-check >> "$J"
    run python bench/gaudi/e3_conv.py "$PROGRAM" --no-check --radial input --reg-acc 4 >> "$J"
    for r in spline input; do
        run python bench/gaudi/e3_conv_bwd.py "$PROGRAM" --no-check --radial "$r" >> "$J"
    done
    run python bench/gaudi/e3_conv_bwd.py "$PROGRAM" --op 4 --no-check --no-sender-grad >> "$J"
    cat "$J"
fi

if stage e4; then
    echo "=== E4 radial paths"
    run python bench/gaudi/e4_radial.py "$PROGRAM" > "$OUT/e4-$JOB.json"
    run python bench/gaudi/e4_r1_radial.py --edges 20000 --reps 2 >> "$OUT/e4-$JOB.json"
    run python bench/gaudi/e4_r1_radial.py >> "$OUT/e4-$JOB.json"
    cat "$OUT/e4-$JOB.json"
fi
echo "done (failures: $fail)"
exit $fail
