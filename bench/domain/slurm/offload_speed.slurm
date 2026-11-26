#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=01:45:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120 host offload against plain tiled runs, speed above 9 GPUs: the cases of offload_multi.slurm (2293317/8, 6 and 9
# GPUs, one run each) on 12-30 GPUs, 2 repeats interleaved (every case once, then again), same build (ho-site,
# branch halo-offload) and settings. tiled = 32768-row tiles, layer outputs recomputed per tile; offload = the same with
# the conv inputs in pinned host memory (the halo overlap is off while offloading).
#   w1M     weak 1M atoms per GPU, 30 steps, tiled (overlap + copy-engine P2P) against offload
#   s2M     strong 2.03M atoms, 20 steps, the same pair
#   w1M-ov0 weak 1M atoms per GPU, 20 steps, overlap off in both: the offload copies alone; energies must be the same
#           bits at every logged step (DD line)
# The Sulis runs (2307103-6) used --account=su002-gpulowpri --partition=gpulowpri. Nodes from sbatch, 3 GPUs each:
#   sbatch --chdir=$TM_ROOT --nodes=4 --job-name=tm_ho_g12 bench/domain/slurm/offload_speed.slurm
# Full output per case: logs/<job name>-<job id>/<tag>-r<rep>.log
set -o pipefail
ROOT=${TM_ROOT:-$PWD}  # the TurboMACE checkout
cd "$ROOT"
module purge
source ~/miniconda3/etc/profile.d/conda.sh
conda activate turbomace
module load CUDA/12.6.0
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONPATH=${TM_SITES:?directory of the unpacked wheels}/ho-site
export TM_OMAT_TMACE=$ROOT/build/models/omat.tmace
export TM_HALO_TIME=1 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1 NCCL_DEBUG=WARN
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=build/domain/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST tasks $SLURM_NTASKS start $(date)"
case $SLURM_NTASKS in  # SrTiO3 reps^3 x 5 atoms, the w1M sizes of the scaling runs (2297407-13)
  12) WR=134 ;;  # 12.03M atoms
  18) WR=153 ;;  # 17.91M
  24) WR=169 ;;  # 24.13M
  30) WR=182 ;;  # 30.14M
  *) echo "unexpected task count $SLURM_NTASKS"; exit 2 ;;
esac

# warm-up on every rank: import and GPU initialisation (a first import from GPFS took 6 min on 2297413)
srun --export=ALL timeout 1200 python -c '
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
grep '^WARM' "$OUT/warmup.log" | sort -k5n | tail -2

port=$((20000 + SLURM_JOB_ID % 20000))
for rep in 1 2; do
  for c in $WR:30:w1M:1 74:20:s2M:1 $WR:20:w1M-ov0:0; do
    IFS=: read -r reps steps series ovl <<< "$c"
    for mode in tiled offload; do
      tag=$series-$mode-r$rep
      for try in 1 2; do
        port=$((port + 3))
        log=$OUT/$tag.log
        [ "$try" -gt 1 ] && log=$OUT/$tag-retry.log
        echo "=== $tag: $SLURM_NTASKS GPUs, reps $reps, $steps steps, overlap $ovl, try $try ($(date +%T))"
        TM_HALO_OVERLAP=$ovl MASTER_PORT=$port timeout 1200 srun --export=ALL python bench/domain/dd.py "$reps" \
          "$steps" --mode $mode --tag "$tag" > "$log" 2>&1
        rc=$?
        grep -E '^DD ' "$log" | sed -E 's/, "imbalance".*//'
        echo "rc $rc ($(date +%T))"
        [ "$rc" -eq 0 ] && break
        grep -E 'Error|NCCL WARN|timed out' "$log" | cut -c1-200 | sort | uniq -c | sort -rn | head -5
      done
    done
  done
done

# summary: mean ms per step per case, offload against tiled, and whether the overlap-off energies are the same bits
python - "$OUT" <<'PY'
import collections, glob, json, os, re, statistics as st, sys
def parse(s):
    s = s.strip()
    return json.loads(s if s.endswith("}") else s + "}")
t, e = collections.defaultdict(list), collections.defaultdict(list)
for p in glob.glob(os.path.join(sys.argv[1], "*.log")):
    for l in open(p, errors="replace"):
        if l.startswith("DD "):
            d = parse(l[3:])
            key = re.sub(r"-r\d+$", "", d["tag"])
            t[key].append(d["ms_per_step"])
            e[key].append(d.get("energy"))
for s in ("w1M", "s2M", "w1M-ov0"):
    a, b = t.get(f"{s}-tiled"), t.get(f"{s}-offload")
    if a and b:
        print(f"SUMMARY {s:8} tiled {st.mean(a):9.2f} ms (n={len(a)})  offload {st.mean(b):9.2f} ms (n={len(b)})  "
              f"{100 * (st.mean(b) / st.mean(a) - 1):+.1f}%")
ea, eb = e.get("w1M-ov0-tiled", []), e.get("w1M-ov0-offload", [])
if ea and eb:
    print(f"SUMMARY w1M-ov0 energies tiled == offload at every logged step: {all(x == ea[0] for x in ea + eb)}")
PY
echo "end $(date)"
