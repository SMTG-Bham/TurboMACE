#!/bin/bash
#SBATCH --job-name=tm_fixed_ab
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:1
#SBATCH --time=00:59:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: why dd.py's fixed tiled mode is ~30% slower than the automatic mode at 1M atoms on 1 GPU (3434 against
# 2641 ms per step, jobs 2293307 / 2292629). 975k atoms (reps 58), 20 MD steps (timed from step 10), one A100:
# the automatic mode, the fixed tiled mode, and the fixed tiled mode with one setting at a time back to automatic
# (-1), or TM_TILE_HOST unset, or the tile size chosen by the engine. First a 2-step TM_DEBUG run of the automatic and
# the fixed mode for the engine's choices ("choices:" lines: tile rows, lazy lists, keep, geometry, host keep, gH rows).
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/ho-site
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export MASTER_ADDR=$(hostname) MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
LOG=build/domain/logs
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
python -c "import turbomace; print('turbomace from', turbomace.__file__)"
REPS=58
run() {  # run TAG STEPS ENV... -- DD-ARGS...
  local tag=$1 steps=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  MASTER_PORT=$((MASTER_PORT + 3))
  echo "=== $tag ($(date +%T))"
  env "${envs[@]}" MASTER_PORT=$MASTER_PORT timeout 600 srun --export=ALL python bench/domain/dd.py $REPS $steps \
    --tag "$tag" "$@" > $LOG/fixed_ab-$SLURM_JOB_ID-$tag.txt 2>&1
  echo "rc $?"
  grep -E "^choices:" $LOG/fixed_ab-$SLURM_JOB_ID-$tag.txt | sort | uniq -c | head -5
  grep -oE '^DD .*"ms_per_step": [0-9.]+' $LOG/fixed_ab-$SLURM_JOB_ID-$tag.txt | grep -oE '"ms_per_step": [0-9.]+'
  grep -E "^MODE " $LOG/fixed_ab-$SLURM_JOB_ID-$tag.txt
  grep -E "Error|Traceback" $LOG/fixed_ab-$SLURM_JOB_ID-$tag.txt | head -3
}
run dbg-auto 12 TM_DEBUG=1 -- --mode auto
run dbg-tiled 12 TM_DEBUG=1 -- --mode tiled
run auto 20 X=1 -- --mode auto
run tiled 20 X=1 -- --mode tiled
for s in keep_tiles=-1 regen_edges=-1 lazy_tile_lists=-1 tile_geometry=-1 conv_ghbuf=-1 auto_tile=1,tile_rows=0; do
  run "tiled+${s//[=,]/_}" 20 X=1 -- --mode tiled --set "$s"
done
run tiled+tilehost 20 TM_TILE_HOST= -- --mode tiled
echo "end $(date)"
