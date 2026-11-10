#!/bin/bash
#SBATCH --job-name=turbomace-gate
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=turbomace-gate-%j.out
# The merged-main gate in one job (#122): build, CUDA suite, generic kernels, q1 parity, MD/relax/torch-sim,
# compute-sanitizer, and the CUDA benchmark matrix against a baseline built and run in the same job.
#   sbatch --account=<proj> [--qos=<gpu qos>] [--export=ALL,BASE=<git ref>,STAGES="build cuda ..."] \
#     scripts/cluster/merged_gate.slurm
# Run from the checkout to test (its .venv-cluster, or TURBOMACE_VENV). BASE (default origin/main) is checked out
# in build/gate-base and built into the same venv for the benchmark only; the candidate is reinstalled afterwards.
# Both benchmark runs use this checkout's bench/ harness, so `bench.suite compare` compares the engines alone.
# STAGES (default all): build cuda generic q1 drivers sanitizer bench. Each stage prints a summary line;
# the job exits 1 if any stage failed. Logs and reports go to build/gate/.
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
VENV=${TURBOMACE_VENV:-$ROOT/.venv-cluster}
source "$VENV/bin/activate"
cd "$ROOT"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
STAGES=${STAGES:-build cuda generic q1 drivers sanitizer bench}
BASE=${BASE:-origin/main}
ARCH=${CUDA_ARCH:-80}
OUT=$ROOT/build/gate/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
status=0
has() { [[ " $STAGES " == *" $1 "* ]]; }
note() { echo "[$(date +%T)] $*"; }
fail() { echo "FAILED: $*"; status=1; }
install() {  # install <tree>: editable CUDA build of <tree> into the venv, with its build record
  # configured afresh, so both trees record the same CMake cache (an older cache spells some toolkit paths
  # differently, e.g. CUDAToolkit_CUPTI_INCLUDE_DIR, and bench.suite compare then calls every case incomparable)
  rm -f "$1/build/cuda/CMakeCache.txt"
  (cd "$1" && TURBOMACE_CUDA=ON CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-8} pip install -q --no-build-isolation -e . \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=$ARCH -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" \
    -Cbuild-dir="$1/build/cuda" && python build_tools/record_build.py --build-dir "$1/build/cuda" >/dev/null)
}
tests() {  # tests <name> [env assignments] -- <pytest args>: one summary line, full log in $OUT
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" python -m pytest -q -W ignore -p no:cacheprovider "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  echo "$name: $(tail -1 "$OUT/$name.txt")"
  [ $rc -eq 0 ] || fail "$name (see $OUT/$name.txt)"
}
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
note "candidate $(git rev-parse --short HEAD)$(git status --porcelain -uno | grep -q . && echo ' (uncommitted changes)')"

if has build; then
  install "$ROOT" > "$OUT/build.log" 2>&1 || { fail "build (see $OUT/build.log)"; exit 1; }
  note "build ok"
fi
if has cuda; then
  tests cuda -- -m cuda tests/backends/cuda
fi
if has generic; then  # generic kernels, eager: the path on which the k_conv_fwd race was found
  tests generic TM_JIT=0 TM_GRAPH=0 -- tests/backends/cuda/test_cuda_conv_split.py tests/parity/test_parity_mace_torch.py \
    tests/backends/cuda/test_cuda_tiling.py tests/backends/cuda/test_cuda_memory.py tests/backends/cuda/test_cuda_conv_ghbuf.py \
    tests/backends/cuda/test_cuda_fwd_split.py tests/backends/cuda/test_cuda_lin_small.py
fi
if has q1; then
  tests q1 -- tests/qualification/test_q1_parity.py
fi
if has drivers; then
  tests drivers -- tests/md tests/relax tests/constraints tests/search tests/interfaces/test_torchsim.py
fi
if has sanitizer; then
  # "fp32_against_mace and <variant>" selects test_cuda_fp64_against_cpu_and_fp32_against_mace[<variant>]: the CUDA
  # fp64 engine, then fp32, so each case covers both precisions (fp64 corr4 and att, as CLAUDE.md asks)
  SAN=$(command -v compute-sanitizer || echo "$EBROOTCUDA/bin/compute-sanitizer")
  san() {  # san <tool> <TM_JIT> <TM_GRAPH> <-k expression>
    local log="$OUT/san-$1-jit$2-graph$3-${4//[^a-z0-9]/_}.txt"
    TM_JIT=$2 TM_GRAPH=$3 timeout 2400 "$SAN" --tool "$1" --racecheck-report hazard --print-limit 10 --show-backtrace no \
      --error-exitcode 86 python -m pytest -q -s -W ignore -p no:cacheprovider tests/qualification/test_q1_parity.py -k "$4" > "$log" 2>&1
    local rc=$?
    echo "$1 TM_JIT=$2 TM_GRAPH=$3 '$4': $(grep -a -E 'RACECHECK SUMMARY|ERROR SUMMARY|SYNCCHECK SUMMARY' "$log" | tail -1) $(grep -a -E '[0-9]+ passed|failed' "$log" | tail -1)"
    [ $rc -eq 0 ] || fail "$1 '$4' TM_JIT=$2 TM_GRAPH=$3 (see $log)"
  }
  san racecheck 1 0 "fp32_against_mace and corr4"
  san racecheck 1 0 "fp32_against_mace and att"
  san racecheck 1 1 "fp32_against_mace and corr4"
  san memcheck  1 0 "fp32_against_mace and corr4"
  san racecheck 0 0 "fp32_against_mace and corr4"
fi
if has bench; then
  CAND=$OUT/bench-candidate.json BASEJ=$OUT/bench-base.json
  python -m bench.suite run --config bench/configs/cuda.json --output "$CAND" > "$OUT/bench-candidate.log" 2>&1 \
    || fail "bench candidate (see $OUT/bench-candidate.log)"
  BT=$ROOT/build/gate-base
  if git fetch -q origin 2>/dev/null; then :; fi
  if [ -d "$BT" ]; then git -C "$BT" checkout -q --detach "$BASE"; else git worktree add -q --detach "$BT" "$BASE"; fi
  note "base $BASE = $(git -C "$BT" rev-parse --short HEAD)"
  if install "$BT" > "$OUT/build-base.log" 2>&1; then
    mkdir -p "$ROOT/build/provenance" && cp -f "$BT"/build/provenance/*.json "$ROOT/build/provenance/"
    # this checkout's harness with the base engine, so the reports differ in the engine only
    python -m bench.suite run --config bench/configs/cuda.json --output "$BASEJ" > "$OUT/bench-base.log" 2>&1 \
      || fail "bench base (see $OUT/bench-base.log)"
    python -m bench.suite compare "$BASEJ" "$CAND" --output "$OUT/bench-compare.json" > "$OUT/bench-compare.txt" 2>&1
    rc=$?; tail -25 "$OUT/bench-compare.txt"; [ $rc -eq 0 ] || fail "bench compare (3% gate; see $OUT/bench-compare.txt)"
  else
    fail "base build (see $OUT/build-base.log)"
  fi
  install "$ROOT" > "$OUT/build-restore.log" 2>&1 || fail "reinstalling the candidate (see $OUT/build-restore.log)"
fi
note "done, status $status (logs in $OUT)"
exit $status
