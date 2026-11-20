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
#SBATCH --output=proto-%j.out
# #298 step 2 prototype: the conv node loops with a static schedule (TM_CONV_SCHED=static, throwaway), so each
# socket's threads own a contiguous half of the rows, against the present dynamic schedule.
# Variants: base (wt/cpu-w4-base), cand (worktree, default = dynamic), stat (worktree, TM_CONV_SCHED=static).
# 72 threads over both sockets (local first touch; stat also with --interleave=all), and one socket (16, 36).
set -o pipefail
P=${TM_PROJECT:?set TM_PROJECT to the folder holding TurboMACE/, wt/, scratch/ and omat.tmace}
WB=$P/wt/cpu-w4-base
WH=$P/wt/cpu-298-numa-first-touch
S=$P/scratch/2026-11/cpu-wave1/cpu-298-numa-first-touch
OUT=$S/proto-$SLURM_JOB_ID.jsonl
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp/tm298-$SLURM_JOB_ID; mkdir -p $TMPDIR
trap 'rm -rf $TMPDIR' EXIT
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1 TM_BENCH_MODEL=$P/omat.tmace
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "base $(git -C $WB rev-parse --short HEAD)   cand $(git -C $WH rev-parse --short HEAD)"
git -C $WH status --short | head -10
numactl --hardware | head -3
NN=$(numactl --hardware | awk '/^available:/{print $2}')
if [ "$NN" != 2 ]; then echo "need 2 NUMA nodes, have $NN"; echo "DONE (aborted) $(date)"; exit 1; fi
cd $WH
if ! TURBOMACE_CUDA=OFF $WH/.venv-cluster/bin/pip install -q --no-build-isolation -e . \
     -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -Cbuild-dir=$WH/build/cpu > "$S/build-$SLURM_JOB_ID.log" 2>&1; then
  echo "##### BUILD FAILED"; grep -nE "error" "$S/build-$SLURM_JOB_ID.log" | head -40; echo "DONE (build failed)"; exit 1
fi
echo "candidate rebuilt; load average: $(cut -d' ' -f1-3 /proc/loadavg)"
PL2=$(numactl -H | awk '/^node [0-9]+ cpus:/{for(i=4;i<=NF;i++) printf "{%s},", $i}' | sed 's/,$//')
SIZES=1080,10985,98415

# run TAG T "NUMACTL" PLACES PREC WORKTREE [extra]
run() {
  local tag=$1 T=$2 numa=$3 places=$4 prec=$5 X=$6; shift 6
  ( cd $X && TM_NUMA="$numa" OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES="$places" \
      numactl $numa $X/.venv-cluster/bin/python $S/numa_case.py --tag "$tag" --precision $prec --sizes $SIZES "$@" ) \
    > $TMPDIR/one.log 2>&1
  grep "^CASE " $TMPDIR/one.log >> $OUT; grep -E "^#|Error|error|Traceback" $TMPDIR/one.log | cut -c1-300
}
S1="--cpunodebind=0 --membind=0"
for rep in 1 2 3; do
  echo "##### round $rep $(date +%T)"
  for prec in fp64 fp32; do
    run base-loc 72 "--localalloc" "$PL2" $prec $WB
    run cand-loc 72 "--localalloc" "$PL2" $prec $WH
    TM_CONV_SCHED=static run stat-loc 72 "--localalloc" "$PL2" $prec $WH
    TM_CONV_SCHED=static run stat-il 72 "--interleave=all" "$PL2" $prec $WH
    for T in 16 36; do
      run base-s1 $T "$S1" cores $prec $WB
      TM_CONV_SCHED=static run stat-s1 $T "$S1" cores $prec $WH
    done
  done
done
echo "##### page placement and profile, stat-loc and cand-loc $(date +%T)"
for prec in fp64 fp32; do
  TM_NUMA_MAP=$TMPDIR/map run P-cand-loc 72 "--localalloc" "$PL2" $prec $WH --profile
  TM_CONV_SCHED=static TM_NUMA_MAP=$TMPDIR/map run P-stat-loc 72 "--localalloc" "$PL2" $prec $WH --profile
done
echo "cases: $(wc -l < $OUT)"
echo "DONE $(date)"
