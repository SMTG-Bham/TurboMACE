#!/bin/bash
# ---- Site-specific lines: edit these for another cluster ---------------------------------------------------------
#SBATCH --job-name=cpu-gate
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --dependency=singleton
#SBATCH --output=cpu-gate-%j.out
ENV_SH=${ENV_SH:-scripts/cluster/env.sh}   # sourced from the candidate checkout: compilers, CMake, OpenBLAS, Python
CACHES_SH=${CACHES_SH:-}                   # optional: sourced afterwards to keep pip and other caches off $HOME
BLAS_LIBRARIES=${BLAS_LIBRARIES:-\$EBROOTOPENBLAS/lib/libopenblas.so}   # expanded after ENV_SH is sourced
VENV_NAME=${VENV_NAME:-.venv-cluster}      # each checkout's virtual environment (it holds that checkout's editable install)
ONE_SOCKET=${ONE_SOCKET:-numactl --cpunodebind=0 --membind=0}   # binds the cases whose threads fit on one socket
WIDE=${WIDE:-}                             # binds the cases with more threads than one socket has cores (default: whole node)
# ---- End of site-specific lines ---------------------------------------------------------------------------------
#
# CPU timing gate (#283): a base build against a candidate build, built and timed in ONE job on an exclusive node.
#   sbatch --export=ALL,BASE=<worktree or git ref>,CAND=<worktree or git ref> scripts/cluster/cpu_gate.slurm
# Both are built here (a worktree is built in place, a ref gets a detached worktree and its own venv), one fresh
# process per case and build and round, ROUNDS (default 3) rounds interleaved with the build order alternating, one
# socket pinned (OMP_PLACES=cores, OMP_PROC_BIND=close, numactl). Cases with more threads than a socket has cores
# (the 64-thread sweep) run on the whole node. Prints the pass/fail table; exit status 0 only when the gate passes.
# bench/README.md ("Controlled CPU timing gate") describes the procedure and how to read the table.
#
# Variables (--export=ALL,NAME=value; sbatch splits --export on commas, so CONFIGS is colon-separated):
#   CAND        candidate: a checkout directory or a git ref (default: the directory sbatch was run from)
#   BASE        base: a checkout directory or a git ref (default origin/main). BASE=CAND measures noise
#   REPO        a checkout used to create worktrees for refs (default: CAND if it is a directory, else the submit dir)
#   REQS        pip requirements file for the venv of a ref's worktree (required when a ref is given)
#   CONFIGS     colon-separated bench/configs names (default cpu:cpu-fp32:cpu-16t:cpu-sweep:cpu-large)
#   ROUNDS      interleaved rounds (default 3, minimum 3)         THRESHOLD  slowdown limit (default 0.03)
#   ONLY, SKIP  regular expressions on case names                  MODEL      a trusted .tmace or checkpoint (all cases)
#   OUT         result directory (default <REPO>/build/cpu-gate/<job id>)
#   TIMEOUT     seconds per worker (default 1800)                  REQUIRE_CONTROLLED=1  uncontrolled cases are incomparable
#   PREPARE_ONLY=1  resolve and build both, then stop              NOBUILD=1  use the existing builds
set -o pipefail
JOB=${SLURM_JOB_ID:-local}
SUBMIT=${SLURM_SUBMIT_DIR:-$(pwd)}
CAND=${CAND:-$SUBMIT}
BASE=${BASE:-origin/main}
note() { echo "[$(date +%T)] $*"; }
die() { echo "ERROR: $*" >&2; exit 2; }

if [ -d "$CAND" ]; then CAND_DIR=$(cd "$CAND" && pwd); REPO=${REPO:-$CAND_DIR}; else CAND_DIR=; REPO=${REPO:-$SUBMIT}; fi
[ -f "$REPO/$ENV_SH" ] || die "no $ENV_SH in $REPO (set REPO or ENV_SH)"
source "$REPO/$ENV_SH" > /dev/null 2>&1
[ -z "$CACHES_SH" ] || source "$REPO/$CACHES_SH"
BLAS_LIBRARIES=$(eval echo "$BLAS_LIBRARIES")
WORK=${WORK:-$REPO/build/cpu-gate/work-$JOB}   # worktrees created for refs
mkdir -p "$WORK"
MAIN_PID=$$
cleanup() {  # remove the worktrees made for refs (KEEP_WORK=1 keeps them); only in the main shell, not in subshells
  [ "$BASHPID" = "$MAIN_PID" ] || return 0
  [ "${KEEP_WORK:-0}" = 1 ] || [ ! -f "$WORK/created.txt" ] || while read -r dir; do git -C "$REPO" worktree remove --force "$dir" > /dev/null 2>&1; done < "$WORK/created.txt"
}
trap cleanup EXIT

resolve() {  # resolve <label> <directory or git ref> -> the checkout directory (a ref gets a detached worktree)
  local label=$1 spec=$2
  if [ -d "$spec" ]; then (cd "$spec" && pwd); return 0; fi
  [ -n "${REQS:-}" ] || die "$label '$spec' is a git ref: set REQS to a pip requirements file for its venv"
  git -C "$REPO" worktree add -q --detach "$WORK/$label-src" "$spec" >&2 || die "git worktree add $spec failed"
  echo "$WORK/$label-src" >> "$WORK/created.txt"
  python -m venv --system-site-packages "$WORK/$label-src/$VENV_NAME" >&2 || die "venv for $label failed"
  "$WORK/$label-src/$VENV_NAME/bin/pip" install -q -r "$REQS" >&2 || die "pip install -r $REQS failed"
  echo "$WORK/$label-src"
}
build() {  # build <checkout>: CPU-only editable build in <checkout>/build/cpu, with its provenance record
  # REPO's build_tools/build.sh (a base ref may predate its options) installs <checkout> and runs its record_build.py
  local dir=$1
  TURBOMACE_CUDA=OFF CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) bash "$REPO/build_tools/build.sh" --no-conda --source "$dir" \
    --python "$dir/$VENV_NAME/bin/python" --build-dir "$dir/build/cpu" --blas-libraries "$BLAS_LIBRARIES" -- -q
}

note "host $(hostname), $(nproc) CPUs, load average $(cut -d' ' -f1-3 /proc/loadavg)"
[ -n "$CAND_DIR" ] || CAND_DIR=$(resolve cand "$CAND") || exit 2
if [ "$BASE" = "$CAND" ]; then BASE_DIR=$CAND_DIR; else BASE_DIR=$(resolve base "$BASE") || exit 2; fi
note "base $BASE_DIR $(git -C "$BASE_DIR" rev-parse --short HEAD)"
note "cand $CAND_DIR $(git -C "$CAND_DIR" rev-parse --short HEAD)$(git -C "$CAND_DIR" status --porcelain -uno | grep -q . && echo ' (uncommitted changes)')"
if [ "${NOBUILD:-0}" != 1 ]; then
  for dir in $(printf '%s\n' "$BASE_DIR" "$CAND_DIR" | awk '!seen[$0]++'); do
    note "building $dir"
    build "$dir" > "$WORK/build-$(basename "$dir").log" 2>&1 || { tail -30 "$WORK/build-$(basename "$dir").log"; die "build of $dir failed"; }
  done
fi
[ "${PREPARE_ONLY:-0}" != 1 ] || { note "prepared; stopping (PREPARE_ONLY=1)"; exit 0; }

# One socket pinned; the numactl prefix is chosen per case by bench/cpu_gate.py from its thread count.
export OMP_PLACES=cores OMP_PROC_BIND=close
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
SOCKET_CORES=${SOCKET_CORES:-$(lscpu -p=SOCKET,CORE | grep -v '^#' | sort -u | awk -F, '$1 == 0' | wc -l)}
[ "$SOCKET_CORES" -ge 1 ] 2> /dev/null || SOCKET_CORES=$(nproc)
OUT=${OUT:-$REPO/build/cpu-gate/$JOB}
mkdir -p "$OUT"
args=()
for c in $(echo "${CONFIGS:-cpu:cpu-fp32:cpu-16t:cpu-sweep:cpu-large}" | tr ':' ' '); do
  case "$c" in */*|*.json) args+=(--config "$c") ;; *) args+=(--config "$CAND_DIR/bench/configs/$c.json") ;; esac
done
[ -z "${MODEL:-}" ] || args+=(--model "$MODEL")
[ -z "${ONLY:-}" ] || args+=(--only "$ONLY")
[ -z "${SKIP:-}" ] || args+=(--skip "$SKIP")
[ "${REQUIRE_CONTROLLED:-0}" != 1 ] || args+=(--require-controlled)
{
  echo "gate $JOB $(date -u +%FT%TZ) host $(hostname) rounds ${ROUNDS:-3}"
  echo "base $BASE_DIR $(git -C "$BASE_DIR" rev-parse HEAD)"
  echo "cand $CAND_DIR $(git -C "$CAND_DIR" rev-parse HEAD)"
  lscpu | grep -E "Model name|Socket|Core|Thread|NUMA node[0-9]"
} > "$OUT/environment.txt"
note "gate: socket cores $SOCKET_CORES, output $OUT"
"$CAND_DIR/$VENV_NAME/bin/python" "$CAND_DIR/bench/cpu_gate.py" "${args[@]}" --output "$OUT" \
  --base-python "$BASE_DIR/$VENV_NAME/bin/python" --base-root "$BASE_DIR" \
  --cand-python "$CAND_DIR/$VENV_NAME/bin/python" --cand-root "$CAND_DIR" \
  --rounds "${ROUNDS:-3}" --threshold "${THRESHOLD:-0.03}" --timeout "${TIMEOUT:-1800}" \
  --one-socket "$ONE_SOCKET" --wide "$WIDE" --socket-cores "$SOCKET_CORES"
status=$?
note "gate finished with status $status; results in $OUT"
exit $status
