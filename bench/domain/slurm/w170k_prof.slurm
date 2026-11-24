#!/bin/bash
#SBATCH --job-name=tm_w170k_prof
#SBATCH --partition=gpu-devel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=00:50:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: why weak 170k atoms/GPU (untiled mode) loses ~35 ms per step on 2 GPUs and ~22 ms on 3 against the 1-GPU rate
# (409 / 398 ms against ~374 / 376 ideal; jobs 2292731/2), with the halo fully hidden at both. Same build (hx-site-w)
# and mode as those runs; 1x1x2 and 1x1x3 grids. Each case's full output (every rank) goes to
# logs/w170k_prof-<job>/<case>[-rank<r>].txt; summaries here.
#   A. step split (dd.py --prof: engine, halo exchange, ghost update, rebuilds), TM_HALO_OVERLAP=0 (one tile of the
#      owned rows) and =2 (interior/boundary order, tiles cut at the interior rows, no overlap), 1/2/3 GPUs
#   B. one GPU in tiles on purpose: the 1-GPU system as one tile of all rows, and as tiles of 143,677 rows (the 2-GPU
#      ranks' interior tile), no halo: the tiling cost alone
#   C. TM_PROFILE=1 per-op GPU times, overlap 0, 1/2/3 GPUs, 30 steps, summed per op over the calls after the first 10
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
export NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=build/domain/logs/w170k_prof-$SLURM_JOB_ID
mkdir -p $OUT
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
python -c "import turbomace; print('turbomace from', turbomace.__file__)" || exit 4
port=$((20000 + SLURM_JOB_ID % 20000))
reps_of() { case $1 in 1) echo 32;; 2) echo 41;; 3) echo 47;; esac; }
run() {  # run NAME GPUS STEPS ENV... -- DD-ARGS...   (per-rank output files)
  local name=$1 k=$2 steps=$3; shift 3
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  port=$((port + 3))
  local step=(srun --export=ALL)
  [ "$k" -lt "$SLURM_NTASKS" ] && step=(srun -N 1 -n "$k" --gres=gpu:ampere_a100:$k --export=ALL)
  echo "=== $name: $k GPUs, reps $(reps_of $k), $steps steps ($(date +%T))"
  env "${envs[@]}" MASTER_PORT=$port timeout 900 "${step[@]}" --output="$OUT/$name-rank%t.txt" \
    python bench/domain/dd.py $(reps_of $k) $steps --mode untiled --tag "$name" "$@"
  echo "rc $?"
  grep -h -E "^DDPROF |^DD |^HALO " "$OUT/$name"-rank*.txt | sed -E 's/, "imbalance".*//' | cut -c1-330
  grep -h -oE '"stats": \{[^}]*\}' "$OUT/$name"-rank0.txt | head -1 | cut -c1-330
  grep -h -E "Error|Traceback" "$OUT/$name"-rank*.txt | head -3
}
for k in 1 2 3; do
  run A-ov0-g$k $k 50 TM_HALO_OVERLAP=0 -- --prof
  [ $k -gt 1 ] && run A-ov2-g$k $k 50 TM_HALO_OVERLAP=2 -- --prof
done
run B-onetile-g1 1 50 TM_HALO_OVERLAP=0 -- --set tile_rows=163840
run B-tiles143k-g1 1 50 TM_HALO_OVERLAP=0 -- --set tile_rows=143677
for k in 1 2 3; do
  run C-ops-g$k $k 30 TM_HALO_OVERLAP=0 TM_PROFILE=1 --
  python - "$OUT" "C-ops-g$k" <<'PY'
import glob, re, sys
from collections import OrderedDict
out, name = sys.argv[1], sys.argv[2]
pat = re.compile(r"^cuda (.+?)\s+([0-9.]+) ms(?:\s+\((\d+) x\))?\s*$")
for f in sorted(glob.glob(f"{out}/{name}-rank*.txt")):
    calls, cur = [], OrderedDict()
    for line in open(f, errors="replace"):
        m = pat.match(line.rstrip("\n"))
        if not m:
            continue
        op, ms = m.group(1).strip(), float(m.group(2))
        if op.startswith("TOTAL"):
            calls.append(cur); cur = OrderedDict(); continue
        cur[op] = cur.get(op, 0.0) + ms
    use = calls[10:] or calls
    if not use:
        print(f"{f}: no profile"); continue
    ops = OrderedDict()
    for c in use:
        for op, ms in c.items():
            ops[op] = ops.get(op, 0.0) + ms / len(use)
    rank = f.rsplit("rank", 1)[1].split(".")[0]
    top = sorted(ops.items(), key=lambda x: -x[1])
    print(f"OPS {name} rank {rank}: {len(use)} calls, sum {sum(ops.values()):.2f} ms/call; " +
          "; ".join(f"{op} {ms:.2f}" for op, ms in top[:22]))
PY
done
echo "end $(date)"
