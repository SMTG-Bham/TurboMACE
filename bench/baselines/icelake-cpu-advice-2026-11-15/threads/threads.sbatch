#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: the #285 thread-scaling sweep (parts A, B, D of bench/baselines/cpu-thread-scaling-2026-11/sweep.sbatch,
# unchanged harness scaling_case.py) on main 30d33575. A: one socket 1-36 threads; B: two sockets 36 (spread)
# 48 64 72, memory membind 0 / interleave / local; D: OMP_WAIT_POLICY=passive. A and B twice (round 2 without profile).
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
S=$SETS/cpu-thread-scaling-2026-11
OUT=$R/threads-$SLURM_JOB_ID.jsonl
numactl -H | head -3
PL2=$(numactl -H | awk '/^node [0-9]+ cpus:/{for(i=4;i<=NF;i++) printf "{%s},", $i}' | sed 's/,$//')
run() {
  local tag=$1 T=$2 bind=$3 places=$4 numa=$5 prec=$6 sizes=$7 mode=$8; shift 8
  ( cd $W && TM_NUMA="$numa" OMP_NUM_THREADS=$T OMP_PROC_BIND=$bind OMP_PLACES="$places" \
      numactl $numa $PY $S/scaling_case.py --tag "$tag" --precision $prec --sizes $sizes --mode $mode "$@" ) 2>&1 \
      | tee -a $OUT.raw | grep -E "Error|error|Traceback" | cut -c1-300
  grep "^CASE " $OUT.raw >> $OUT; : > $OUT.raw
}
S1="--cpunodebind=0 --membind=0"
partA() { for prec in fp64 fp32; do for T in 1 2 4 8 16 24 32 36; do
  sz=1080,10985; [ $T -ge 16 ] && sz=1080,10985,98415
  run "A-s1-r$1" $T close cores "$S1" $prec $sz graph $2
done; echo "A r$1 $prec done $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"; done; }
partB() { for prec in fp64 fp32; do for T in 36 48 64 72; do
  b=close; [ $T = 36 ] && b=spread
  for pl in m0 il loc; do
    case $pl in m0) n="--membind=0";; il) n="--interleave=all";; loc) n="--localalloc";; esac
    run "B-$pl-r$1" $T $b "$PL2" "$n" $prec 1080,10985,98415 graph $2
  done
done; echo "B r$1 $prec done $(date +%T)"; done; }
echo "##### round 1 $(date +%T)"; partA 1 ""; partB 1 ""
echo "##### part D (passive wait) $(date +%T)"
for prec in fp64 fp32; do
  for T in 16 36; do OMP_WAIT_POLICY=passive run D-passive-s1 $T close cores "$S1" $prec 1080,10985 graph --noprofile; done
  for T in 64 72; do OMP_WAIT_POLICY=passive run D-passive-loc $T close "$PL2" "--localalloc" $prec 1080,10985 graph --noprofile; done
done
echo "##### round 2 (no time record) $(date +%T)"; partA 2 --noprofile; partB 2 --noprofile
rm -f $OUT.raw
echo "cases: $(wc -l < $OUT)"
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
