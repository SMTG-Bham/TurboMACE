#!/bin/bash
#SBATCH --job-name=tm_grid_ab
#SBATCH --partition=gpu
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=02:15:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: is the bumpy scaling (2297407-13) the domain grid's shape? With choose_grid's grids, the GPU counts whose grid
# cuts an axis in 2 (12: 2x2x3, 18: 2x3x3, 24: 2x3x4, 30: 2x3x5) run slower than their neighbours (15: 1x3x5, 21:
# 1x3x7) and expose more halo (345k: 15-17 against 11-15 ms per step), although they have no more ghosts per owned
# atom. This job runs the same systems at 12 and 18 GPUs on other grids (dd.py --grid):
#   12 GPUs: 2x2x3 (choose_grid) | 1x3x4 (no axis in 2) | 1x2x6 (an axis in 2, 2-D grid)
#   18 GPUs: 2x3x3 (choose_grid) | 1x3x6 (no axis in 2) | 1x2x9 (an axis in 2, 2-D grid)
# If the 2 is the cause, 1x3x4 / 1x3x6 are the fastest and 1x2x6 / 1x2x9 as slow as the default.
# Series: s345k (untiled, 3 repeats) and w1M (1M atoms/GPU, tiled-keep, 2 repeats), 40 steps (30 timed), interleaved
# (every case once, then again). Same build (hx-site-w) and settings as scale.slurm (overlap on, copy-engine P2P).
# 12-GPU cases run on the allocation's first 4 nodes (rank 0 on MASTER_ADDR). The Sulis run (2307082) used gpulowpri.
# Full output per case: logs/tm_grid_ab-<job>/<tag>.log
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
HOSTS=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
export MASTER_ADDR=${HOSTS[0]}
FIRST4=$(IFS=,; echo "${HOSTS[*]:0:4}")
OUT=build/domain/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST tasks $SLURM_NTASKS start $(date)"
echo "12-GPU cases on $FIRST4; full logs: $OUT"

# warm-up on every rank: import and GPU initialisation (a first import from GPFS took 6 min on 2297413)
srun --export=ALL timeout 1200 python -c '
import os, socket, time
t0 = time.time()
import torch, turbomace
t1 = time.time()
torch.cuda.set_device(int(os.environ.get("SLURM_LOCALID", "0")) % torch.cuda.device_count())
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
print("WARM rank %s %s import %.1f s cuda %.1f s" % (os.environ.get("SLURM_PROCID"), socket.gethostname(),
      t1 - t0, time.time() - t1), flush=True)
' > "$OUT/warmup.log" 2>&1
echo "warm-up rc $? ($(date +%T))"
grep '^WARM' "$OUT/warmup.log" | sort -k5n | tail -3

# gpus:reps:series:mode:grid, in run order
CASES="12:41:s345k:untiled:2x2x3 12:41:s345k:untiled:1x3x4 12:41:s345k:untiled:1x2x6
       18:41:s345k:untiled:2x3x3 18:41:s345k:untiled:1x3x6 18:41:s345k:untiled:1x2x9
       12:134:w1M:tiled-keep:2x2x3 12:134:w1M:tiled-keep:1x3x4 12:134:w1M:tiled-keep:1x2x6
       18:153:w1M:tiled-keep:2x3x3 18:153:w1M:tiled-keep:1x3x6 18:153:w1M:tiled-keep:1x2x9"
port=$((20000 + SLURM_JOB_ID % 20000))
for rep in 1 2 3; do
  for c in $CASES; do
    IFS=: read -r k reps series mode grid <<< "$c"
    [ "$series" = w1M ] && [ "$rep" -eq 3 ] && continue  # w1M: 2 repeats (4-5 min each)
    tag=$series-g$k-$grid-r$rep
    step=(srun --export=ALL)
    [ "$k" -lt "$SLURM_NTASKS" ] && step=(srun -N $((k / 3)) -n "$k" --ntasks-per-node=3 --nodelist="$FIRST4"
                                          --gres=gpu:ampere_a100:3 --export=ALL)
    for try in 1 2; do
      port=$((port + 3))
      log=$OUT/$tag.log
      [ "$try" -gt 1 ] && log=$OUT/$tag-retry.log
      echo "=== $tag: $k GPUs, grid $grid, reps $reps, $mode, try $try ($(date +%T))"
      MASTER_PORT=$port timeout 1200 "${step[@]}" python bench/domain/dd.py "$reps" 40 --mode "$mode" \
        --grid "$grid" --tag "$tag" > "$log" 2>&1
      rc=$?
      grep -E '^DD ' "$log" | sed -E 's/, "engine".*//'
      echo "rc $rc ($(date +%T))"
      [ "$rc" -eq 0 ] && break
      grep -E 'Error|NCCL WARN|timed out' "$log" | cut -c1-200 | sort | uniq -c | sort -rn | head -5
    done
  done
done

# summary: mean ms per step and mean exposed halo (rank mean) per case, over the repeats
python - "$OUT" <<'PY'
import collections, glob, json, os, re, statistics as st, sys
def parse(s):
    s = s.strip()
    return json.loads(s if s.endswith("}") else s + "}")
t, h = collections.defaultdict(list), collections.defaultdict(list)
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    halo = [parse(l[5:]) for l in open(p, errors="replace") if l.startswith("HALO ")]
    for l in open(p, errors="replace"):
        if l.startswith("DD "):
            d = parse(l[3:])
            key = re.sub(r"-r\d+$", "", d["tag"])
            t[key].append(d["ms_per_step"])
            if len(halo) == d["gpus"]:
                h[key].append(st.mean(x["gap_ms"] for x in halo))
for key in sorted(t):
    hs = f"{st.mean(h[key]):7.2f} ms" if h[key] else "      -"
    m = st.mean(t[key])
    print(f"SUMMARY {key:22} n={len(t[key])} {m:9.2f} ms ({min(t[key]):.2f}-{max(t[key]):.2f})  halo {hs}")
PY
echo "end $(date)"
