#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=02:00:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 host offload under a domain halo on several nodes (branch halo-offload, build/ho-site from ho_job.slurm 2293307;
# do not rebuild ho-site while this is queued). Nodes from sbatch, 3 GPUs each:
#   sbatch --nodes=2 --job-name=tm_ho_g6 ho_multi.slurm   (6 GPUs, 1x2x3)
#   sbatch --nodes=3 --job-name=tm_ho_g9 ho_multi.slurm   (9 GPUs, 1x3x3)
# Speed (dd.py fixed modes, tiled = 32768-row tiles, offload = the same with the conv inputs in pinned host memory):
#   weak 1M atoms per GPU and strong 2.0M atoms, tiled (halo overlap + copy-engine P2P) against offload (the overlap
#   is off while offloading); then the weak pair again with the overlap off in both, whose energies must be the same
#   bits at every logged step (DD line). Capacity: cap_dd.py search, tiled then offload, on all ranks.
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
export TM_HALO_TIME=1 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST tasks $SLURM_NTASKS start $(date)"
python -c "import turbomace; print('turbomace from', turbomace.__file__)"
case $SLURM_NTASKS in
  6) WR=106 ;;  # 5.96M atoms, 0.99M per GPU
  9) WR=121 ;;  # 8.86M atoms, 0.98M per GPU
  *) echo "unexpected task count $SLURM_NTASKS"; exit 2 ;;
esac
port=$((20000 + SLURM_JOB_ID % 20000))
for c in $WR:30:w1M:1 74:20:s2M:1 $WR:20:w1M-ov0:0; do
  IFS=: read -r reps steps tag ovl <<< "$c"
  for mode in tiled offload; do
    port=$((port + 3))
    echo "=== $SLURM_NTASKS GPUs, reps $reps, $steps steps, $tag, $mode, overlap $ovl ($(date +%T))"
    TM_HALO_OVERLAP=$ovl MASTER_PORT=$port timeout 1200 srun --export=ALL python bench/domain/dd.py "$reps" "$steps" \
      --mode $mode --tag "$tag-$mode" 2>&1 | grep -E "^DD |^HALO |^MODE |Error|Traceback" | sed -E 's/, "imbalance".*//'
    echo "rc ${PIPESTATUS[0]}"
  done
done
echo "=== capacity ($(date +%T))"
TM_TILE_HOST=0 TM_HALO_OVERLAP=0 MASTER_PORT=$((port + 10)) srun --export=ALL \
  python bench/domain/cap_dd.py search --modes tiled,offload --start 6 --tol 0.15 --budget 3600 \
  --tag ho-g$SLURM_NTASKS 2>&1 | grep -E "^CAP|Error|error:|Traceback"
echo "end $(date)"
