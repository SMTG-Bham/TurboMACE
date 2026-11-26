#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 rerun of the 6- and 9-GPU scaling rows that 2292632/3 (scale_ov.slurm, 18 Nov) lost: the same build (hx-site-w,
# 16 Nov, as the 1-3 GPU rows of 2292731/2), cases and settings, with the modes passed as --mode instead of through
# modes.json. Changes against scale_ov.slurm:
# - Warm-up: every rank imports torch and turbomace and initialises its GPU once before the first case, and prints
#   the times. In 2292632/3 the first case on newly allocated nodes failed at start-up (torch.distributed's 10 min
#   rendezvous timeout, "client socket has timed out ... trying to connect to (gpu008, 32635)"; the job's own import
#   check had taken 5 min on the first node); the later cases of 2292633 ran.
# - Each case's full output goes to logs/<job name>-<job id>/<tag>-r<rep>.log (scale_ov kept only the DD, HALO and
#   Error lines, so 2292632's failures could not be followed further), with NCCL_DEBUG=WARN.
# - A case that fails is run once more on a new port (its log: ...-retry.log).
# CASES is "gpus:reps:steps:tag:mode ...", run REPEATS times, interleaved (all cases once, then again):
#   sbatch --chdir=$TM_ROOT --nodes=2 --job-name=tm_rerun_g6 --time=01:30:00 \
#     --export=ALL,REPEATS=3,CASES="6:59:40:w170k:untiled 6:106:40:w1M:tiled-keep 6:41:40:s345k:untiled 6:110:40:s6M:tiled" \
#     bench/domain/slurm/scale.slurm
# 12-30 GPUs (jobs 2297407-13, 24-26 Nov, --partition=gpulowpri): one job per count, --nodes=4 to 10, with two more
# series, e.g. at 12 GPUs CASES="12:74:40:w170k:untiled 12:134:40:w1M:tiled-keep 12:134:40:w1M-tiled:tiled
# 12:41:40:s345k:untiled 12:74:40:s2M:tiled 12:110:40:s6M:tiled".
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/hx-site-w
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export TM_HALO_OVERLAP=1 TM_HALO_TIME=1 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1 NCCL_DEBUG=WARN
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=build/domain/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST tasks $SLURM_NTASKS start $(date)"
echo "cases: $CASES  repeats: ${REPEATS:-3}  full logs: $OUT"

# warm-up on every rank: import and GPU initialisation times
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
grep '^WARM' "$OUT/warmup.log" | sort -k3n

port=$((20000 + SLURM_JOB_ID % 20000))
for rep in $(seq 1 "${REPEATS:-3}"); do
  for c in $CASES; do
    IFS=: read -r k reps steps tag mode <<< "$c"
    if [ "$k" -eq "$SLURM_NTASKS" ]; then
      step=(srun --export=ALL)
    else
      step=(srun -N 1 -n "$k" --gres=gpu:ampere_a100:$k --export=ALL)
    fi
    for try in 1 2; do
      port=$((port + 3))
      log=$OUT/$tag-r$rep.log
      [ "$try" -gt 1 ] && log=$OUT/$tag-r$rep-retry.log
      echo "=== rep $rep: $k GPUs, reps $reps, $steps steps, $tag, $mode, try $try, port $port ($(date +%T))"
      MASTER_PORT=$port timeout 1200 "${step[@]}" python bench/domain/dd.py "$reps" "$steps" --mode "$mode" \
        --tag "$tag-r$rep" > "$log" 2>&1
      rc=$?
      grep -E '^DD |^HALO ' "$log" | sed -E 's/, "imbalance".*//'
      echo "rc $rc ($(date +%T))"
      [ "$rc" -eq 0 ] && break
      grep -E 'Error|NCCL WARN|timed out' "$log" | cut -c1-200 | sort | uniq -c | sort -rn | head -5
    done
  done
done
echo "end $(date)"
