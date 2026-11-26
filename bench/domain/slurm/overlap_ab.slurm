#!/bin/bash
#SBATCH --job-name=tm_ov_ab
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH --mem-per-cpu=3850
#SBATCH --gres=gpu:ampere_a100:3
#SBATCH --time=01:20:00
#SBATCH --output=build/domain/logs/%x-%j.log
#
# #120: does the halo overlap save nothing at 2 GPUs? Weak 170k atoms/GPU (untiled) runs 409 ms per step on 2 GPUs
# with TM_HALO_OVERLAP=1 (jobs 2292731/2) against 404 ms with the overlap off (2295797, a --prof run, one repeat,
# another node), while on 3 GPUs the overlap cuts 416 -> 398 ms. 345k strong shows the same 2-GPU dip (91.9% against
# 94.9% at 3). This job runs overlap 1 (interior/boundary tiles, exchange overlapped), 0 (one tile, no overlap) and
# 2 (interior/boundary tiles, no overlap: the tiling cost alone) on the same node, no --prof, 3 repeats, interleaved
# (every case once, then again), 40 steps (30 timed) as in the scaling runs. Same build (hx-site-w), mode and
# settings as 2292731/2. 1 GPU has no halo, so it runs once per repeat. The Sulis run (2297806)
# used --account=su002-gpulowpri --partition=gpulowpri. Full output per case: logs/tm_ov_ab-<job>/<tag>.log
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
export TM_HALO_TIME=1 NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1 NCCL_DEBUG=WARN
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
OUT=build/domain/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "job $SLURM_JOB_ID node $SLURM_JOB_NODELIST start $(date)"
nvidia-smi topo -m | head -5
python -c "import turbomace; print('turbomace from', turbomace.__file__)" || exit 4

# gpus:reps:series:overlap, in run order (w170k first, so a late failure costs 345k cases only)
CASES="1:32:w170k:1 2:41:w170k:1 2:41:w170k:0 2:41:w170k:2 3:47:w170k:1 3:47:w170k:0 3:47:w170k:2
       1:41:s345k:1 2:41:s345k:1 2:41:s345k:0 3:41:s345k:1 3:41:s345k:0"
port=$((20000 + SLURM_JOB_ID % 20000))
for rep in 1 2 3; do
  for c in $CASES; do
    IFS=: read -r k reps series ov <<< "$c"
    tag=$series-ov$ov-g$k-r$rep
    step=(srun --export=ALL)
    [ "$k" -lt "$SLURM_NTASKS" ] && step=(srun -N 1 -n "$k" --gres=gpu:ampere_a100:$k --export=ALL)
    for try in 1 2; do
      port=$((port + 3))
      log=$OUT/$tag.log
      [ "$try" -gt 1 ] && log=$OUT/$tag-retry.log
      echo "=== $tag: $k GPUs, reps $reps, TM_HALO_OVERLAP=$ov, try $try ($(date +%T))"
      TM_HALO_OVERLAP=$ov MASTER_PORT=$port timeout 900 "${step[@]}" python bench/domain/dd.py "$reps" 40 \
        --mode untiled --tag "$tag" > "$log" 2>&1
      rc=$?
      grep -E '^DD |^HALO ' "$log" | sed -E 's/, "imbalance".*//'
      echo "rc $rc ($(date +%T))"
      [ "$rc" -eq 0 ] && break
      grep -E 'Error|NCCL WARN|timed out' "$log" | cut -c1-200 | sort | uniq -c | sort -rn | head -5
    done
  done
done

# summary: mean ms per step over the repeats, and efficiency against 1 GPU (strong for s345k, weak for w170k)
python - "$SLURM_JOB_NAME-$SLURM_JOB_ID" <<'PY'
import json, re, statistics as st, sys
runs = {}
for line in open(f"build/domain/logs/{sys.argv[1]}.log"):
    if line.startswith("DD "):
        s = line[3:].strip()
        d = json.loads(s if s.endswith("}") else s + "}")
        key = re.sub(r"-r\d+$", "", d["tag"])
        runs.setdefault(key, []).append((d["atoms"], d["ms_per_step"]))
for series in ("w170k", "s345k"):
    n1, t1 = runs[f"{series}-ov1-g1"][0][0], st.mean(t for _, t in runs[f"{series}-ov1-g1"])
    for key in sorted(k for k in runs if k.startswith(series)):
        g = int(key.rsplit("-g", 1)[1])
        n, ts = runs[key][0][0], [t for _, t in runs[key]]
        t = st.mean(ts)
        eff = 100 * (t1 / (g * t) if series == "s345k" else (n / t / g) / (n1 / t1))
        print(f"SUMMARY {key:16} n={len(ts)} {t:8.2f} ms ({min(ts):.2f}-{max(ts):.2f}) eff {eff:5.1f}%")
PY
echo "end $(date)"
