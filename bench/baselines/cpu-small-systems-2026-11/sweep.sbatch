#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=tm-cpu-286
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/sh-logs/%x-%j.out
# #286 sweep on one exclusive Ice Lake node, socket 0 pinned (as timing.sbatch). Stages (STAGES=A:B:C:D):
#   A  size x precision x threads x modes sweep, fresh process per round        (small_bench.py)
#   B  40-atom bimodality: variants of placement / wait policy / ASLR, many fresh processes
#   C  OMP_WAIT_POLICY / GOMP_SPINCOUNT over sizes (graph + ASE), 4 and 16 threads
#   D  machine facts, empty-region and barrier cost (ompmicro), parallel regions per call (LD_PRELOAD shim)
#   sbatch --parsable --export=ALL,STAGES=D:A:B:C sweep.sbatch
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-286-small-cells
D=$P/scratch/2026-11/cpu-wave1/cpu-286-small-cells
exec > >(tee "$D/sweep-$SLURM_JOB_ID.out") 2>&1
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
PY=$W/.venv-cluster/bin/python
BENCH=$D/small_bench.py
OUT=$D/sweep-$SLURM_JOB_ID.jsonl
STAGES=${STAGES:-D:A:B:C}
echo "host $(hostname) job $SLURM_JOB_ID $(date)  worktree $(git -C $W rev-parse --short HEAD)  stages $STAGES"
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
export OMP_PLACES=cores OMP_PROC_BIND=close
PIN="numactl --cpunodebind=0 --membind=0"
SIZES=SrTiO3-5,SrTiO3-10,SrTiO3-20,SrTiO3-40,SrTiO3-80,SrTiO3-135,SrTiO3-200
ALL=$SIZES,ZnO-4,ZnO-32,H2O,C6H6

# run <stage> <label> <threads> <prec> <envs "A=1 B=2"> <prefix> -- bench args
run() {
  local stage=$1 label=$2 T=$3 prec=$4 envs=$5 prefix=$6; shift 7
  env $envs OMP_NUM_THREADS=$T $prefix $PIN $PY $BENCH --precision $prec --tag "$stage:$label" "$@" 2>&1 \
    | grep '^R ' | sed 's/^R //' >> $OUT
}
inStage() { [[ ":$STAGES:" == *":$1:"* ]]; }

if inStage D; then
  echo "##### D: machine $(date +%T)"
  lscpu | grep -E "Model name|Socket|Thread|Core|NUMA|MHz|L2|L3"
  numactl -H | head -6
  cat /sys/kernel/mm/transparent_hugepage/enabled
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
  gcc -O2 -shared -fPIC -o $D/libgompcount.so $D/gompcount.c -ldl || echo SHIM BUILD FAILED
  gcc -O2 -fopenmp -o $D/ompmicro $D/ompmicro.c || echo MICRO BUILD FAILED
  echo "-- empty region / barrier / parallel-for(4096) cost, microseconds (gap = us of main-thread work between regions)"
  for pol in default active passive; do for gap in 0 300; do for T in 1 2 4 8 16; do
    e=""; [ $pol != default ] && e="OMP_WAIT_POLICY=$pol"
    echo -n "policy $pol: "; env $e OMP_NUM_THREADS=$T $PIN $D/ompmicro $gap
  done; done; done
  for spin in 0 1000 100000; do for gap in 0 300; do for T in 4 16; do
    echo -n "GOMP_SPINCOUNT=$spin: "; env GOMP_SPINCOUNT=$spin OMP_NUM_THREADS=$T $PIN $D/ompmicro $gap
  done; done; done
  echo "-- parallel regions per call (shim), graph/compute/ase"
  for prec in fp64 fp32; do for T in 16 1; do
    run D regions $T $prec "LD_PRELOAD=$D/libgompcount.so" "" -- --cases $ALL --modes graph,compute,ase --no-profile --min-reps 5 --max-reps 5 --budget 0 --piece-reps 5
  done; done
fi

if inStage A; then
  echo "##### A: sweep $(date +%T)"
  for rep in 1 2 3 4 5; do for prec in fp64 fp32; do for T in 16 8 4 2 1; do
    if [ $T -le 2 ] && [ $rep -gt 3 ]; then continue; fi
    extra=""; [ $T -le 2 ] && extra="--min-reps 10 --prof-reps 8 --piece-reps 10 --budget 0.3"
    run A r$rep $T $prec "" "" -- --cases $ALL --modes graph,compute,ase $extra
    echo "A rep $rep $prec t$T done $(date +%T) lines $(wc -l < $OUT)"
  done; done; done
fi

CPUS0=($(numactl -H | awk '/node 0 cpus/ {for(i=4;i<=NF;i++) print $i}'))
join() { local IFS=,; echo "$*"; }
if inStage B; then
  echo "##### B: 40-atom bimodality $(date +%T)  node0 cpus ${CPUS0[0]}..${CPUS0[-1]}"
  F16=$(join "${CPUS0[@]:0:16}"); S16=$(join "${CPUS0[@]:16:16}"); L16=$(join "${CPUS0[@]: -16}")
  NR=${NRB:-8}
  for rep in $(seq 1 $NR); do for prec in fp64 fp32; do
    b="--cases SrTiO3-40 --modes graph --min-reps 100 --max-reps 100 --budget 0 --prof-reps 20"
    m="graph,compute,ase"
    run B default 16 $prec "" "" -- --cases SrTiO3-40 --modes $m --min-reps 100 --max-reps 100 --budget 0 --prof-reps 20
    run B wait_active 16 $prec "OMP_WAIT_POLICY=active" "" -- $b
    run B wait_passive 16 $prec "OMP_WAIT_POLICY=passive" "" -- $b
    run B spin0 16 $prec "GOMP_SPINCOUNT=0" "" -- $b
    run B spin1e8 16 $prec "GOMP_SPINCOUNT=100000000" "" -- $b
    run B aslr_off 16 $prec "" "setarch $(uname -m) -R" -- $b
    run B bind_false 16 $prec "OMP_PROC_BIND=false OMP_PLACES=" "" -- $b
    run B bind_spread 16 $prec "OMP_PROC_BIND=spread" "" -- $b
    # explicit cpu sets (replace the node binding): first, second and last 16 cores of socket 0
    for v in "first16 $F16" "second16 $S16" "last16 $L16"; do set -- $v
      env OMP_NUM_THREADS=16 numactl --physcpubind=$2 --membind=0 $PY $BENCH --precision $prec --tag "B:$1" $b 2>&1 \
        | grep '^R ' | sed 's/^R //' >> $OUT
    done
    echo "B rep $rep $prec done $(date +%T) lines $(wc -l < $OUT)"
  done; done
fi

if inStage C; then
  echo "##### C: wait policy over sizes $(date +%T)"
  CS=SrTiO3-5,SrTiO3-20,SrTiO3-40,SrTiO3-135,SrTiO3-200
  for rep in 1 2 3; do for prec in fp64 fp32; do for T in 16 4; do
    for v in "default" "OMP_WAIT_POLICY=active" "OMP_WAIT_POLICY=passive" "GOMP_SPINCOUNT=0" "GOMP_SPINCOUNT=10000" "GOMP_SPINCOUNT=100000000"; do
      e=""; [ "$v" != default ] && e="$v"
      run C "${v//[= ]/_}-r$rep" $T $prec "$e" "" -- --cases $CS --modes graph,ase --no-profile --piece-reps 0
    done
    echo "C rep $rep $prec t$T done $(date +%T) lines $(wc -l < $OUT)"
  done; done; done
fi
echo "DONE $(date)"
