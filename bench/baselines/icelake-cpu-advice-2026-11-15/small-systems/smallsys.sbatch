#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=60G
#SBATCH --time=05:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: the #286 small-structure sweep (stages A and C of bench/baselines/cpu-small-systems-2026-11/sweep.sbatch,
# unchanged harness small_bench.py) on main 30d33575: sizes 3-200 atoms, 1-16 threads, graph/compute/ase; wait policy.
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
BENCH=$SETS/cpu-small-systems-2026-11/small_bench.py
OUT=$R/smallsys-$SLURM_JOB_ID.jsonl
export OMP_PLACES=cores OMP_PROC_BIND=close
PIN="numactl --cpunodebind=0 --membind=0"
SIZES=SrTiO3-5,SrTiO3-10,SrTiO3-20,SrTiO3-40,SrTiO3-80,SrTiO3-135,SrTiO3-200
ALL=$SIZES,ZnO-4,ZnO-32,H2O,C6H6
run() {
  local stage=$1 label=$2 T=$3 prec=$4 envs=$5; shift 6
  (cd $W && env $envs OMP_NUM_THREADS=$T $PIN $PY $BENCH --precision $prec --tag "$stage:$label" "$@" 2>&1) \
    | grep '^R ' | sed 's/^R //' >> $OUT
}
echo "##### A: sweep $(date +%T)"
for rep in 1 2 3 4 5; do for prec in fp64 fp32; do for T in 16 8 4 2 1; do
  if [ $T -le 2 ] && [ $rep -gt 3 ]; then continue; fi
  extra=""; [ $T -le 2 ] && extra="--min-reps 10 --prof-reps 8 --piece-reps 10 --budget 0.3"
  run A r$rep $T $prec "" -- --cases $ALL --modes graph,compute,ase $extra
  echo "A rep $rep $prec t$T done $(date +%T) lines $(wc -l < $OUT) load $(cut -d' ' -f1 /proc/loadavg)"
done; done; done
echo "##### C: wait policy over sizes $(date +%T)"
CS=SrTiO3-5,SrTiO3-20,SrTiO3-40,SrTiO3-135,SrTiO3-200
for rep in 1 2 3; do for prec in fp64 fp32; do for T in 16 4; do
  for v in "default" "OMP_WAIT_POLICY=active" "OMP_WAIT_POLICY=passive" "GOMP_SPINCOUNT=0" "GOMP_SPINCOUNT=10000" "GOMP_SPINCOUNT=100000000"; do
    e=""; [ "$v" != default ] && e="$v"
    run C "${v//[= ]/_}-r$rep" $T $prec "$e" -- --cases $CS --modes graph,ase --no-profile --piece-reps 0
  done
  echo "C rep $rep $prec t$T done $(date +%T) lines $(wc -l < $OUT)"
done; done; done
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
