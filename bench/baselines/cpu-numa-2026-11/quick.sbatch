#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --job-name=tm-cpu-298-numa-first-touch
#SBATCH --dependency=singleton
#SBATCH --output=quick-%j.out
# #298 quick test: an upper bound on what NUMA-aware placement can gain for a call over both sockets.
# MACE-OMAT-0 medium, SrTiO3 10985 and 98415 atoms, energy + forces + virial, graph mode, fp64 and fp32.
# Timing (parts A, 3 interleaved rounds) uses the pristine baseline wt/cpu-w4-base (main 5e70d9d7):
#   1p-loc / 1p-il / 1p-m0: one process, 72 (or 64) threads over both sockets, memory local first touch /
#                           --interleave=all / --membind=0 (the worst placement)
#   2p-L / 2p-I / 2p-R:     two processes started together, one per socket (--cpunodebind=N), 36 (or 32) threads
#                           each, each computing the whole system; memory --membind=N (all local, the ideal
#                           placement) / --interleave=all (half remote, as a two-socket process has) /
#                           --membind=1-N (all remote)
# Part P (one round, PROFILE on) uses wt/cpu-298-numa-first-touch with a throwaway engine hack (TM_NUMA_MAP:
# the arena, graph and spline-table address ranges, read back with move_pages) for the page placement per region.
set -o pipefail
P=${TM_PROJECT:?set TM_PROJECT to the folder holding TurboMACE/, wt/, scratch/ and omat.tmace}
WB=$P/wt/cpu-w4-base
WH=$P/wt/cpu-298-numa-first-touch
S=$P/scratch/2026-11/cpu-wave1/cpu-298-numa-first-touch
OUT=$S/quick-$SLURM_JOB_ID.jsonl
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp/tm298-$SLURM_JOB_ID; mkdir -p $TMPDIR
trap 'rm -rf $TMPDIR' EXIT
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1 TM_BENCH_MODEL=$P/omat.tmace
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "base $(git -C $WB rev-parse --short HEAD)   hack $(git -C $WH rev-parse --short HEAD)"
git -C $WB status --short | head -5
git -C $WH status --short | head -10
lscpu | grep -E "Model name|Socket|Core|Thread|NUMA" | cut -c1-200
numactl --hardware
NN=$(numactl --hardware | awk '/^available:/{print $2}')
if [ "$NN" != 2 ]; then echo "need 2 NUMA nodes, have $NN"; echo "DONE (aborted) $(date)"; exit 1; fi
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
PL2=$(numactl -H | awk '/^node [0-9]+ cpus:/{for(i=4;i<=NF;i++) printf "{%s},", $i}' | sed 's/,$//')
SIZES=10985,98415

# one process over both sockets: one1 TAG T "NUMACTL" PREC WORKTREE [extra]
one1() {
  local tag=$1 T=$2 numa=$3 prec=$4 X=$5; shift 5
  ( cd $X && TM_NUMA="$numa" OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES="$PL2" \
      numactl $numa $X/.venv-cluster/bin/python $S/numa_case.py --tag "$tag" --precision $prec --sizes $SIZES "$@" ) \
    > $TMPDIR/one.log 2>&1
  grep "^CASE " $TMPDIR/one.log >> $OUT; grep -E "^#|Error|error|Traceback" $TMPDIR/one.log | cut -c1-300
}
# two processes, one per socket: two TAG T(per process) MODE(L|I|R) PREC WORKTREE [extra]
two() {
  local tag=$1 T=$2 mode=$3 prec=$4 X=$5; shift 5
  local sd=$TMPDIR/sync-$RANDOM-$(date +%s%N); mkdir -p $sd
  for r in 0 1; do
    case $mode in L) n="--cpunodebind=$r --membind=$r";; I) n="--cpunodebind=$r --interleave=all";;
                  R) n="--cpunodebind=$r --membind=$((1-r))";; esac
    ( cd $X && TM_NUMA_MAP=${TM_NUMA_MAP:+$TM_NUMA_MAP.$r} TM_NUMA="$n" OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
        numactl $n $X/.venv-cluster/bin/python $S/numa_case.py --tag "$tag" --precision $prec --sizes $SIZES \
        --sync $sd --rank $r --nranks 2 "$@" > $TMPDIR/two$r.log 2>&1 ) &
  done
  wait
  for r in 0 1; do grep "^CASE " $TMPDIR/two$r.log >> $OUT; grep -E "^#|Error|error|Traceback" $TMPDIR/two$r.log | cut -c1-300; done
  rm -rf $sd
}

for rep in 1 2 3; do
  echo "##### round $rep $(date +%T)"
  for prec in fp64 fp32; do
    one1 1p-loc 72 "--localalloc" $prec $WB
    two 2p-L 36 L $prec $WB
    one1 1p-il 72 "--interleave=all" $prec $WB
    two 2p-I 36 I $prec $WB
    one1 1p-m0 72 "--membind=0" $prec $WB
    two 2p-R 36 R $prec $WB
    one1 1p-loc 64 "--localalloc" $prec $WB
    two 2p-L 32 L $prec $WB
    two 2p-I 32 I $prec $WB
  done
done

echo "##### part P: profile and page placement per region (hack build) $(date +%T)"
if grep -q "build ok" $S/build_test-*.out 2>/dev/null && ! git -C $WH diff --quiet; then
  for prec in fp64 fp32; do
    TM_NUMA_MAP=$TMPDIR/map-1p one1 P-1p-loc 72 "--localalloc" $prec $WH --profile
    TM_NUMA_MAP=$TMPDIR/map-1pil one1 P-1p-il 72 "--interleave=all" $prec $WH --profile
    ( export TM_NUMA_MAP=$TMPDIR/map-2pL; two P-2p-L 36 L $prec $WH --profile )
    ( export TM_NUMA_MAP=$TMPDIR/map-2pI; two P-2p-I 36 I $prec $WH --profile )
  done
else
  echo "hack build missing: part P skipped"
fi
echo "cases: $(wc -l < $OUT)"
echo "DONE $(date)"
