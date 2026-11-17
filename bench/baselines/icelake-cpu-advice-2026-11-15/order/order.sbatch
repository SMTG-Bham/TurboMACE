#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: the #301 atom-order measurement (scratch/2026-11/cpu-wave1/cpu-301-node-order: node_order_bench.py and
# analyse.py, unchanged; copied into the archived set) on main 30d33575: SrTiO3 10985 and 98415 atoms in four orders
# (shuffled, block, natural, Morton), graph mode, fp64/fp32, 1 and 16 threads, socket 0, three rotated rounds.
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
D0=$P/scratch/2026-11/cpu-wave1/cpu-301-node-order
B=$D0/node_order_bench.py
OUT=$R/order-$SLURM_JOB_ID.jsonl
SAVE=$R/order-save-$SLURM_JOB_ID
export OMP_PLACES=cores OMP_PROC_BIND=close
PIN="numactl --cpunodebind=0 --membind=0"
ORDERS=(shuffled block natural morton)
run() {
  local T=$1 n=$2 prec=$3 o=$4; shift 4
  ( cd $W && OMP_NUM_THREADS=$T $PIN $PY $B --precision $prec --size $n --order $o "$@" ) 2>&1 | tee -a "$OUT" | \
    grep -E "Error|error|Traceback" | cut -c1-300
}
for rep in 1 2 3; do
  echo "##### round $rep $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  for n in 10985 98415; do for prec in fp64 fp32; do for T in 16 1; do
    extra=()
    if [ $n = 98415 ] && [ $T = 1 ]; then extra=(--repeats 2 --warmup 0); fi
    if [ $n = 98415 ] && [ $T = 16 ]; then extra=(--repeats 3 --warmup 1); fi
    sv=(); [ $rep = 1 ] && [ $T = 16 ] && sv=(--save $SAVE)
    for i in 0 1 2 3; do
      o=${ORDERS[$(( (i + rep - 1) % 4 ))]}
      run $T $n $prec $o "${extra[@]}" "${sv[@]}" --tag r$rep
    done
  done; done; done
done
echo "##### analysis $(date +%T)"
$PY $D0/analyse.py "$OUT" "$SAVE" | tee $R/order-$SLURM_JOB_ID-tables.md
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
