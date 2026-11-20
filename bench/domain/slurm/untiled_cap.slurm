#!/bin/bash
#SBATCH --job-name=tm_untiled_cap
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=00:59:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 untiled capacity in fixed modes, like for like across GPU counts (build/cg-site from cg_job.slurm). The earlier
# untiled search (automatic choices) checkpointed on 1 GPU (663k atoms) but ran one tile of the owned rows without
# checkpointing on 3+ (548k per GPU), so its 81-83% of ideal mixed two regimes. Here: cap_dd.py search, `untiled`
# (no tiles, no checkpointing, every value kept) then `untiled-offload` (the same with the conv inputs in pinned host
# memory: applies to the single tile of the owned rows that a halo gives), on 1 GPU and on 3 GPUs (1x1x3). Host keep off.
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TM_TILE_HOST=0
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/cg-site
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
python -c "import turbomace; print('turbomace from', turbomace.__file__)" || exit 4
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)) srun -N 1 -n 1 --gres=gpu:ampere_a100:1 --export=ALL \
  python bench/domain/cap_dd.py search --modes untiled,untiled-offload --start 0.4 --tol 0.1 --budget 1300 \
  --tag un-g1 2>&1 | grep -E "^CAP|Error|error:|Traceback"
MASTER_PORT=$((20500 + SLURM_JOB_ID % 20000)) srun --export=ALL \
  python bench/domain/cap_dd.py search --modes untiled,untiled-offload --start 0.4 --tol 0.1 --budget 1700 \
  --tag un-g3 2>&1 | grep -E "^CAP|Error|error:|Traceback"
echo "end $(date)"
