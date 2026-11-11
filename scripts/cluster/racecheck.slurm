#!/bin/bash
#SBATCH --job-name=turbomace-racecheck
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=turbomace-racecheck-%j.out
# compute-sanitizer over the NVRTC-specialised CUDA kernels (the default path) and the generic ones.
# Set --account/--qos for your cluster, e.g. sbatch --account=<proj> scripts/cluster/racecheck.slurm
# Each case must report "0 hazards" / "0 errors" and exit 0. The tests run small systems, so this
# covers every kernel variant but not large-system behaviour (sanitizer runs are very slow).
set -uo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
source "${TURBOMACE_VENV:-$ROOT/.venv-cluster}/bin/activate"
cd "$ROOT"
SAN=$(command -v compute-sanitizer || echo "$EBROOTCUDA/bin/compute-sanitizer")
nvidia-smi --query-gpu=name --format=csv,noheader
"$SAN" --version | head -2
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=4 TM_DEBUG=1
status=0
run() {  # run <tool> <TM_JIT> <TM_GRAPH> <pytest -k expression>
  local tool=$1 jit=$2 graph=$3 k=$4
  echo "=== $tool TM_JIT=$jit TM_GRAPH=$graph -k '$k'"
  TM_JIT=$jit TM_GRAPH=$graph timeout 2400 "$SAN" --tool "$tool" --racecheck-report hazard \
    --print-limit 10 --show-backtrace no --error-exitcode 86 \
    python -m pytest -q -s -W ignore tests/qualification/test_q1_parity.py -k "$k" 2>&1 \
    | grep -a -E "passed|failed|SUMMARY|hazard|Error|NVRTC.*ready" | sort | uniq -c | sort -rn | head -8
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED: $tool TM_JIT=$jit TM_GRAPH=$graph '$k'"; status=1; }
}
# specialised kernels (default path), eager and with CUDA-graph replay; each case runs fp64 against the CPU
# engine and fp32 against mace-torch (tests/qualification/test_q1_parity.py). The selector
# "fp32_against_mace and <variant>" matches test_cuda_fp64_against_cpu_and_fp32_against_mace[<variant>], which runs
# the CUDA fp64 engine first and then fp32, so every case covers both precisions: fp64 corr4 and att included, as
# CLAUDE.md asks after a conv-kernel change ("att" also matches att_mixed; #122).
run racecheck 1 0 "fp32_against_mace and corr4"
run racecheck 1 0 "fp32_against_mace and residual"
run racecheck 1 0 "fp32_against_mace and att"
run racecheck 1 1 "fp32_against_mace and corr4"
run synccheck 1 0 "fp32_against_mace and corr4"
run memcheck  1 0 "fp32_against_mace and corr4"
# generic kernels (TM_JIT=0): the path on which the k_conv_fwd race was found
run racecheck 0 0 "fp32_against_mace and corr4"
run racecheck 0 0 "fp32_against_mace and att"
exit $status
