#!/bin/bash
#SBATCH --job-name=tm_cg_cap
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=00:59:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 capacity with the counts-only graph under a domain halo (TM_DD_COUNTS, default on with the fixed tiled modes'
# regen_edges=1; build/cg-site from cg_job.slurm): cap_dd.py search, tiled then offload, on 1 GPU and on 3 GPUs (1x1x3).
# Compare: stored edges (job 2293308) tiled 6.84M / offload 8.64M on 1 GPU, 20.1M / 25.0M on 3. Host keep off.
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
python -c "import turbomace; print('turbomace from', turbomace.__file__)"
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)) srun -N 1 -n 1 --gres=gpu:ampere_a100:1 --export=ALL \
  python bench/domain/cap_dd.py search --modes tiled,offload --start 8 --tol 0.15 --budget 1300 --tag cg-g1 2>&1 \
  | grep -E "^CAP|Error|error:|Traceback"
MASTER_PORT=$((20500 + SLURM_JOB_ID % 20000)) srun --export=ALL \
  python bench/domain/cap_dd.py search --modes tiled,offload --start 8 --tol 0.15 --budget 1700 --tag cg-g3 2>&1 \
  | grep -E "^CAP|Error|error:|Traceback"
echo "end $(date)"
