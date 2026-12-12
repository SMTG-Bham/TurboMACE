#!/bin/bash
#SBATCH --job-name=turbomace-gate
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=turbomace-gate-%j.out
# The merged-main gate in one job: build, CUDA suite, generic kernels, q1 parity, MD/relax/torch-sim,
# compute-sanitizer, and the CUDA benchmark matrix against a baseline built and run in the same job.
#   sbatch --account=<proj> [--qos=<gpu qos>] [--export=ALL,BASE=<git ref>,STAGES="build cuda ..."] \
#     scripts/cluster/merged_gate.slurm
# Run from the checkout to test (its .venv-cluster, or TURBOMACE_VENV). BASE (default origin/main) is checked out
# in build/gate-base and built into the same venv for the benchmark only; the candidate is reinstalled afterwards.
# Both benchmark runs use this checkout's bench/ harness, so `bench.suite compare` compares the engines alone.
# STAGES (default all): build cuda generic q1 drivers large sanitizer bench. Each stage prints a summary line;
# the job exits 1 if any stage failed. Logs and reports go to build/gate/.
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
VENV=${TURBOMACE_VENV:-$ROOT/.venv-cluster}
source "$VENV/bin/activate"
cd "$ROOT"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
STAGES=${STAGES:-build cuda generic q1 drivers large sanitizer bench}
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
  # this checkout's build_tools/build.sh (the base may predate its options) installs <tree> and runs its record_build.py
  TURBOMACE_CUDA=ON CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-8} bash "$ROOT/build_tools/build.sh" --no-conda \
    --source "$1" --build-dir "$1/build/cuda" --cuda-arch "$ARCH" --blas-libraries "$EBROOTOPENBLAS/lib/libopenblas.so" -- -q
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
  tests drivers -- tests/md tests/relax tests/constraints tests/interfaces/test_torchsim.py \
    --ignore=tests/relax/test_relax_large.py  # the large stage
fi
if has large; then  # relax (FIRE, L-BFGS) and NpT above 2^21 atoms, counts-only graph vs stored edges (80 GB GPU)
  tests large -- -m "cuda and slow" tests/relax/test_relax_large.py
fi
if has sanitizer; then
  # "fp32_against_mace and <variant>" selects test_cuda_fp64_against_cpu_and_fp32_against_mace[<variant>]: the CUDA
  # fp64 engine, then fp32, so each case covers both precisions (fp64 corr4 and att, as CLAUDE.md asks)
  SAN=$(command -v compute-sanitizer || echo "$EBROOTCUDA/bin/compute-sanitizer")
  san() {  # san <tool> <TM_JIT> <TM_GRAPH> <-k expression> [test file, default the q1 parity file]
    local file=${5:-tests/qualification/test_q1_parity.py}
    local log="$OUT/san-$1-jit$2-graph$3-$(basename "$file" .py)-${4//[^a-z0-9]/_}.txt"
    # --target-processes all: tests that run each configuration in a child process are checked too. The children's
    # output is captured by the test, so every process writes its own sanitizer log (%p = process id); the line
    # below counts the processes that launched kernels and those with a hazard or error.
    local slog="${log%.txt}.san.d"
    rm -rf "$slog"; mkdir -p "$slog"
    TM_JIT=$2 TM_GRAPH=$3 timeout 3600 "$SAN" --tool "$1" --target-processes all --racecheck-report hazard \
      --print-limit 10 --show-backtrace no --error-exitcode 86 --log-file "$slog/%p.log" \
      python -m pytest -q -s -W ignore -p no:cacheprovider "$file" -k "$4" > "$log" 2>&1
    local rc=$?
    local pat='(RACECHECK|ERROR|SYNCCHECK) SUMMARY'
    local n bad kern
    n=$(cat "$slog"/*.log 2>/dev/null | grep -a -c -E "$pat")
    bad=$(cat "$slog"/*.log 2>/dev/null | grep -a -E "$pat" | grep -a -v -c -E ': 0 (hazards|errors)')
    kern=$(grep -a -L -E "$pat" "$slog"/*.log 2>/dev/null | wc -l)
    echo "$1 TM_JIT=$2 TM_GRAPH=$3 $(basename "$file") '$4': $n processes checked, $bad with hazards/errors," \
      "$kern logs without a summary; $(grep -a -E '[0-9]+ passed|failed' "$log" | tail -1)"
    [ $rc -eq 0 ] && [ "$bad" = 0 ] && [ "$kern" = 0 ] || fail "$1 '$4' TM_JIT=$2 TM_GRAPH=$3 $(basename "$file") (see $log)"
  }
  san racecheck 1 0 "fp32_against_mace and corr4"
  san racecheck 1 0 "fp32_against_mace and att"
  san racecheck 1 1 "fp32_against_mace and corr4"
  san memcheck  1 0 "fp32_against_mace and corr4"
  san racecheck 0 0 "fp32_against_mace and corr4"
  # kernels the q1 cases do not reach: the tensor-core linears k_lin_tc/k_lin_tc2 (forced on small graphs),
  # the multi-node symmetric contraction (TM_SYMCON_ATOMS > 1, depth-first walk: TM_SYMCON_TREE=0), and the pinned host buffers of the host offload and
  # host keep (device reads and copies of mapped host memory)
  # test_cuda_lin_small runs every configuration in a child process, which the sanitizer did not follow (it reported only the
  # parent's summary), so its child program (_CHILD: five variants, three calls each)
  # runs here in the checked process itself, once per configuration
  sanc() {  # sanc <tool> <precision> <tile_rows> <label> [VAR=value ...]
    local tool=$1 prec=$2 tr=$3 log="$OUT/san-$1-child-$4.txt"; shift 4
    env TM_GRAPH=0 "$@" timeout 3600 "$SAN" --tool "$tool" --racecheck-report hazard --print-limit 10 \
      --show-backtrace no --error-exitcode 86 python -W ignore -c "
import importlib.util, os, sys, tempfile
sys.path.insert(0, 'tests')
spec = importlib.util.spec_from_file_location('lin_small', 'tests/backends/cuda/test_cuda_lin_small.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as d:
    exec(m._CHILD.format(tests=os.path.abspath('tests'), precision='$prec', variants=m.VARIANTS,
                         out=os.path.join(d, 'r.npy'), tile_rows=$tr))
print('child ok')" > "$log" 2>&1
    local rc=$? s; s=$(grep -a -E '(RACECHECK|ERROR) SUMMARY' "$log" | tail -1)
    echo "$tool $prec tile_rows=$tr $*: ${s:-no summary} $(grep -a -c 'child ok' "$log")"
    [ $rc -eq 0 ] && grep -a -q 'child ok' "$log" && [[ "$s" =~ :\ 0\ (hazards|errors) ]] || fail "$tool child $* (see $log)"
  }
  for tool in racecheck memcheck; do
    sanc $tool fp32 0  lin_tc     TM_LIN_SMALL=0 TM_LIN_TC=1 TM_LIN_TC2=0
    sanc $tool fp32 16 lin_tc_t16 TM_LIN_SMALL=0 TM_LIN_TC=1 TM_LIN_TC2=0
    sanc $tool fp32 0  lin_tc2    TM_LIN_SMALL=0 TM_LIN_TC=1 TM_LIN_TC2=1
    sanc $tool fp32 16 lin_tc2_t16 TM_LIN_SMALL=0 TM_LIN_TC=1 TM_LIN_TC2=1
    for p in fp64 fp32; do
      sanc $tool $p 0 symcon4_$p TM_SYMCON_TREE=0 TM_SYMCON_ATOMS=4 TM_SYMCON_ATOMS_BWD=4 TM_SYMCON_ATOMS_N=0
    done
    sanc $tool fp32 0 symcon3_fp32 TM_SYMCON_TREE=0 TM_SYMCON_ATOMS=3 TM_SYMCON_ATOMS_BWD=3 TM_SYMCON_ATOMS_N=0
  done
  TL=tests/backends/cuda/test_cuda_tiling.py
  # the host offload test takes no parameters now and the host keep test runs three_layers and agnesi_zbl (a4bb77f8
  # dropped the residual variant, so the old "... and residual" selected nothing and pytest exited 5); three_layers
  # stands for the plain layers
  SEL="host_offload_is_bit_identical or (host_keep_is_bit_identical and three_layers)"
  san memcheck  1 0 "$SEL" $TL
  san racecheck 1 0 "$SEL" $TL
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
