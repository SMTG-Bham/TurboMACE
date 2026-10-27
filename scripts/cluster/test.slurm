#!/bin/bash
#SBATCH --job-name=turbomace-test
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=turbomace-test-%j.out
# Set --account/--qos for your cluster, e.g. sbatch --account=<proj> scripts/cluster/test.slurm
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
source "${TURBOMACE_VENV:-$ROOT/.venv-cluster}/bin/activate"
cd "$ROOT"
nvidia-smi
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python -m pytest -q -W ignore tests/ 2>&1 | tee test-results-${SLURM_JOB_ID:-local}.txt
