#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: the #298 two-socket measurements (quick.sbatch and final.sbatch of bench/baselines/cpu-numa-2026-11, harness
# numa_case.py unchanged) on main 30d33575, one worktree: one process over both sockets with local / interleaved /
# membind-0 memory, two processes one per socket (local, interleaved memory), and the NUMA split against
# TM_CONV_NUMA=0 at 1080-98415 atoms, 72 and 64 threads. Three interleaved rounds.
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
S=$SETS/cpu-numa-2026-11
OUT=$R/numa-$SLURM_JOB_ID.jsonl
numactl --hardware | head -3
NN=$(numactl --hardware | awk '/^available:/{print $2}')
[ "$NN" = 2 ] || { echo "need 2 NUMA nodes, have $NN"; echo "DONE (aborted)"; exit 1; }
PL2=$(numactl -H | awk '/^node [0-9]+ cpus:/{for(i=4;i<=NF;i++) printf "{%s},", $i}' | sed 's/,$//')
one1() {  # one1 TAG T "NUMACTL" PREC SIZES [extra]
  local tag=$1 T=$2 numa=$3 prec=$4 sizes=$5; shift 5
  ( cd $W && TM_NUMA="$numa" OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES="$PL2" \
      numactl $numa $PY $S/numa_case.py --tag "$tag" --precision $prec --sizes $sizes "$@" ) > $TMPDIR/one.log 2>&1
  grep "^CASE " $TMPDIR/one.log >> $OUT; grep -E "Error|error|Traceback" $TMPDIR/one.log | cut -c1-300
}
two() {  # two TAG T MODE PREC SIZES
  local tag=$1 T=$2 mode=$3 prec=$4 sizes=$5; shift 5
  local sd=$TMPDIR/sync-$RANDOM-$(date +%s%N); mkdir -p $sd
  for r in 0 1; do
    case $mode in L) n="--cpunodebind=$r --membind=$r";; I) n="--cpunodebind=$r --interleave=all";; esac
    ( cd $W && TM_NUMA="$n" OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
        numactl $n $PY $S/numa_case.py --tag "$tag" --precision $prec --sizes $sizes \
        --sync $sd --rank $r --nranks 2 "$@" > $TMPDIR/two$r.log 2>&1 ) &
  done
  wait
  for r in 0 1; do grep "^CASE " $TMPDIR/two$r.log >> $OUT; grep -E "Error|error|Traceback" $TMPDIR/two$r.log | cut -c1-300; done
  rm -rf $sd
}
for rep in 1 2 3; do
  echo "##### round $rep $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  for prec in fp64 fp32; do
    for T in 72 64; do
      one1 1p-loc-$T $T "--localalloc" $prec 1080,10985,98415
      TM_CONV_NUMA=0 one1 1p-off-$T $T "--localalloc" $prec 1080,10985,98415
    done
    one1 1p-il 72 "--interleave=all" $prec 10985,98415
    one1 1p-m0 72 "--membind=0" $prec 10985,98415
    two 2p-L 36 L $prec 10985,98415
    two 2p-I 36 I $prec 10985,98415
  done
done
echo "cases: $(wc -l < $OUT)"
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
