#!/bin/bash
#SBATCH --job-name=tm_halo_rows
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=9
#SBATCH --cpus-per-task=14
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=00:30:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: how many ghost rows the halo exchange needs (halo_rows.py), 1x1x3 (3 ranks) and 1x3x3 (9 ranks sharing the
# node's 3 GPUs through gloo: lists only, no MD), 29k and 345k atoms, and ~3M atoms on 3 ranks.
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=4
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
port=$((20000 + SLURM_JOB_ID % 20000))
for c in "18 3" "18 9" "41 3" "41 9" "84 3"; do
  set -- $c
  port=$((port + 1))
  echo "=== reps $1, $2 ranks ==="
  MASTER_PORT=$port timeout 600 srun -n $2 --export=ALL python bench/domain/halo_rows.py $1 2>&1 \
    | grep -E "^HALOROWS|Error|Traceback" | head -5
done
echo "end $(date)"
