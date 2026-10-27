#!/bin/bash
#SBATCH --job-name=turbomace-bench
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=turbomace-bench-%j.out
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
source "$ROOT/scripts/cluster/env.sh"
source "${TURBOMACE_VENV:-$ROOT/.venv-cluster}/bin/activate"
cd "$ROOT"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
MODEL=${MODEL:-$HOME/.cache/mace/20231203mace128L1_epoch199model}
if [ ! -f "$MODEL" ]; then
  python -c "from mace.calculators import mace_mp; mace_mp(model='medium', device='cpu')"
fi
nvidia-smi --query-gpu=name --format=csv
python -W ignore bench/bench_gpu.py "$MODEL" 3 5 8 10
