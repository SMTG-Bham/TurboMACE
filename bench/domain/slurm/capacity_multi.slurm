#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=02:00:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 capacity on up to 30 GPUs (23-26 Nov; the Sulis runs 2297418-24 used --partition=gpulowpri): the largest
# SrTiO3 system that runs domain-decomposed MD (cap_dd.py search: set-up and 2 MD steps per probe, fresh processes,
# bracket within 15%) on all of this job's ranks, in dd.py's fixed modes: untiled (one tile of the owned rows, no
# checkpointing), then tiled (32768-row tiles), offload (the same with the conv inputs in pinned host memory) and
# auto (the engine's own choices). Build cg-site (counts-only graph per rank and host offload with a halo, as the
# 1/3-GPU counts-only capacity rows of job 2293465); overlap and host keep off, as in offload_multi.slurm. Nodes from
# sbatch, 3 A100 each:
#   sbatch --chdir=$TM_ROOT --nodes=4 --job-name=tm_cap_g12 bench/domain/slurm/capacity_multi.slurm
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/cg-site
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export TM_TILE_HOST=0 TM_HALO_OVERLAP=0 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=build/domain/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST tasks $SLURM_NTASKS start $(date)"

# warm-up on every rank (imports from GPFS on fresh nodes; see scale.slurm)
srun --export=ALL timeout 900 python -c '
import os, socket, time
t0 = time.time()
import torch, turbomace
t1 = time.time()
torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", "0")) % torch.cuda.device_count())
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
print("WARM rank %s %s import %.1f s cuda %.1f s %s" % (os.environ.get("SLURM_PROCID"), socket.gethostname(),
      t1 - t0, time.time() - t1, turbomace.__file__), flush=True)
' > "$OUT/warmup.log" 2>&1
echo "warm-up rc $? ($(date +%T))"
grep '^WARM' "$OUT/warmup.log" | sort -k3n | head -3

port=$((20000 + SLURM_JOB_ID % 20000))
# COUNTS: GPU counts to search, one after the other (default: all of the job's ranks); a count below the job's runs
# on one node, e.g. --nodes=1 --export=ALL,COUNTS="1 3"
for k in ${COUNTS:-$SLURM_NTASKS}; do
  step=(srun --export=ALL)
  [ "$k" -lt "$SLURM_NTASKS" ] && step=(srun -N 1 -n "$k" --gres=gpu:ampere_a100:$k --export=ALL)
  echo "=== $k GPUs: untiled ($(date +%T))"
  MASTER_PORT=$port "${step[@]}" python bench/domain/cap_dd.py search --modes untiled --start 0.4 --tol 0.15 \
    --budget 900 --tag un-g$k > "$OUT/untiled-g$k.log" 2>&1
  echo "rc $?"; grep -E '^CAPSEARCH' "$OUT/untiled-g$k.log"
  # tiled and offload: fixed 32768-row tiles (like for like across GPU counts); auto: the engine's own choices
  # (smaller tiles near the limit, automatic offload and checkpointing), the largest system it can run
  echo "=== $k GPUs: tiled, offload, auto ($(date +%T))"
  MASTER_PORT=$((port + 500)) "${step[@]}" python bench/domain/cap_dd.py search --modes tiled,offload,auto \
    --start 6 --tol 0.15 --budget ${CAP_BUDGET:-4800} --tag cap-g$k > "$OUT/tiled-g$k.log" 2>&1
  echo "rc $?"; grep -E '^CAPSEARCH' "$OUT/tiled-g$k.log"
  port=$((port + 1000))
done
echo "end $(date)"
