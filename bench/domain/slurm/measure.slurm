#!/bin/bash
#SBATCH --job-name=tm_measure
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=00:40:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: where the distance from ideal scaling goes, on the current build (sulis-dev 63998ed, the halo-overlap worktree's
# wheel), one node.
# Speed, 29k and 345k atoms (60 steps): 1 GPU; 3 GPUs overlap off with --prof (step split: engine, halo exchange,
#   ghost updates, rebuilds, rest; --prof synchronises around each exchange, so it cannot run with the overlap);
#   3 GPUs overlap + copy-engine P2P with TM_HALO_TIME (halo left exposed, CUDA events only).
# Memory: cap_dd.py probe --memrep (every rank's memory_report after 2 MD steps) at the same atoms per GPU on 1 and on
#   3 GPUs, tiled (~5M per GPU) and untiled (~0.5M per GPU), overlap off, TM_DEBUG to logs/measure-<job>-*.txt
#   (the choosers' room and choices).
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/hx-site-w
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
LOG=build/domain/logs
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
python -c "import turbomace; print('turbomace from', turbomace.__file__)"
port=$((20000 + SLURM_JOB_ID % 20000))
run() {  # run GPUS ENV... -- CMD...: one step on GPUS GPUs of this node
  local k=$1; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  port=$((port + 3))
  local step=(srun --export=ALL)
  [ "$k" -lt "$SLURM_NTASKS" ] && step=(srun -N 1 -n "$k" --gres=gpu:ampere_a100:$k --export=ALL)
  env "${envs[@]}" MASTER_PORT=$port timeout 900 "${step[@]}" "$@"
}
CE="TM_HALO_OVERLAP=1 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1 TM_HALO_TIME=1"
for r in 18 41; do
  echo "=== speed: reps $r, 1 GPU"
  run 1 TM_HALO_OVERLAP=0 -- python bench/domain/dd.py $r 60 --tag sp$r-g1 2>&1 | grep -E "^DD |Error|Traceback" | sed -E 's/, "imbalance".*//'
  echo "=== speed: reps $r, 3 GPUs, overlap off, --prof"
  run 3 TM_HALO_OVERLAP=0 -- python bench/domain/dd.py $r 60 --prof --tag sp$r-g3-prof 2>&1 | grep -E "^DD |^DDPROF |Error|Traceback" | sed -E 's/, "imbalance".*//'
  echo "=== speed: reps $r, 3 GPUs, overlap + CE P2P, TM_HALO_TIME"
  run 3 $CE -- python bench/domain/dd.py $r 60 --tag sp$r-g3-ovl 2>&1 | grep -E "^DD |^HALO |Error|Traceback" | sed -E 's/, "imbalance".*//'
done
for c in "1 100 auto" "3 144 auto" "1 46 off" "3 67 off"; do
  set -- $c
  echo "=== memory: $1 GPUs, reps $2, tiling $3"
  run $1 TM_HALO_OVERLAP=0 TM_DEBUG=1 -- python bench/domain/cap_dd.py probe $2 --tiling $3 --memrep \
    > $LOG/measure-$SLURM_JOB_ID-mem-g$1-$3.txt 2>&1
  echo "rc $?"
  grep -E "^CAP |^MEMREP " $LOG/measure-$SLURM_JOB_ID-mem-g$1-$3.txt | cut -c1-4000
done
echo "end $(date)"
