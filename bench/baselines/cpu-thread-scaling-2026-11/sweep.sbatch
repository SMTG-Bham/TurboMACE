#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --job-name=tm-cpu-285-thread-scaling
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-285-thread-scaling/sweep-%j.out
# #285 thread-scaling sweep on one exclusive Ice Lake node (adapted copy of cpu-wave1/timing.sbatch).
# MACE-OMAT-0 medium, SrTiO3, energy + forces + virial, worktree wt/cpu-285-thread-scaling (main 007aaee, no
# engine changes). Every process: scaling_case.py (timing, engine time record, CPU time, clock, NUMA pages).
#   Part A  one socket (cpunodebind 0, membind 0, places cores, close): 1 2 4 8 16 24 32 36 threads
#   Part B  two sockets, places = node-0 cores then node-1 cores: 36 (spread) 48 64 72 (close),
#           memory membind 0 / interleave all / local first touch
#   Part C  one socket's cores with all memory on the other socket (membind 1): 16 36
#   Part D  OMP_WAIT_POLICY=passive (CPU time = working time): 16 36 one socket, 64 72 two sockets local
#   Part E  64 threads two sockets local: OMP_PROC_BIND=spread; TM_CONV_CHUNK=1 and 16
#   Part F  compute() mode (native neighbour list + Python front end): 1 16 36 one socket, 64 72 local
# Parts A and B run twice (round 2 without the time record).
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-285-thread-scaling
S=$P/scratch/2026-11/cpu-wave1/cpu-285-thread-scaling
OUT=$S/sweep-$SLURM_JOB_ID.jsonl
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp/tm285-$SLURM_JOB_ID; mkdir -p $TMPDIR
trap 'rm -rf $TMPDIR' EXIT
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1 TM_BENCH_MODEL=$P/omat.tmace
echo "host $(hostname) job $SLURM_JOB_ID $(date)   worktree $(git -C $W rev-parse --short HEAD)"
git -C $W status --short | head
lscpu | grep -E "Model name|Socket|Core|Thread|NUMA|MHz|L3|Flags" | cut -c1-200
numactl -H
cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null | sed 's/^/no_turbo /'
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null | sed 's/^/governor /'
ls /sys/class/powercap 2>/dev/null | head -4; cat /sys/class/powercap/intel-rapl:0/energy_uj 2>&1 | head -1
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
# places: node 0 cores, then node 1 cores (so "close" fills socket 0 first whatever the CPU numbering)
PL2=$(numactl -H | awk '/^node [0-9]+ cpus:/{for(i=4;i<=NF;i++) printf "{%s},", $i}' | sed 's/,$//')
echo "two-socket places: $PL2"

# run TAG T BIND PLACES "NUMACTL ARGS" PREC SIZES MODE [extra args]   (extra env: set before the call)
run() {
  local tag=$1 T=$2 bind=$3 places=$4 numa=$5 prec=$6 sizes=$7 mode=$8; shift 8
  ( cd $W && TM_NUMA="$numa" OMP_NUM_THREADS=$T OMP_PROC_BIND=$bind OMP_PLACES="$places" \
      numactl $numa $W/.venv-cluster/bin/python $S/scaling_case.py --tag "$tag" --precision $prec --sizes $sizes \
      --mode $mode "$@" ) 2>&1 | tee -a $OUT.raw | grep -E "^#|Error|error|Traceback" | cut -c1-400
  grep "^CASE " $OUT.raw >> $OUT; : > $OUT.raw
}
S1="--cpunodebind=0 --membind=0"
partA() { for prec in fp64 fp32; do for T in 1 2 4 8 16 24 32 36; do
  sz=1080,10985; [ $T -ge 16 ] && sz=1080,10985,98415
  run "A-s1-r$1" $T close cores "$S1" $prec $sz graph $2
done; done; }
partB() { for prec in fp64 fp32; do for T in 36 48 64 72; do
  b=close; [ $T = 36 ] && b=spread
  for pl in m0 il loc; do
    case $pl in m0) n="--membind=0";; il) n="--interleave=all";; loc) n="--localalloc";; esac
    run "B-$pl-r$1" $T $b "$PL2" "$n" $prec 1080,10985,98415 graph $2
  done
done; done; }

echo "##### round 1 $(date +%T)"; partA 1 ""; partB 1 ""
echo "##### part C (remote memory) $(date +%T)"
for prec in fp64 fp32; do for T in 16 36; do run C-rem $T close cores "--cpunodebind=0 --membind=1" $prec 1080,10985 graph --noprofile; done; done
echo "##### part D (passive wait) $(date +%T)"
for prec in fp64 fp32; do
  for T in 16 36; do OMP_WAIT_POLICY=passive run D-passive-s1 $T close cores "$S1" $prec 1080,10985 graph --noprofile; done
  for T in 64 72; do OMP_WAIT_POLICY=passive run D-passive-loc $T close "$PL2" "--localalloc" $prec 1080,10985 graph --noprofile; done
done
echo "##### part E (64 threads: spread, conv chunk) $(date +%T)"
for prec in fp64 fp32; do
  run E-spread-loc 64 spread "$PL2" "--localalloc" $prec 1080,10985 graph --noprofile
  TM_CONV_CHUNK=1 run E-chunk1-loc 64 close "$PL2" "--localalloc" $prec 1080,10985 graph --noprofile
  TM_CONV_CHUNK=16 run E-chunk16-loc 64 close "$PL2" "--localalloc" $prec 1080,10985 graph --noprofile
done
echo "##### part F (compute mode) $(date +%T)"
for prec in fp64 fp32; do
  for T in 1 16 36; do run F-s1 $T close cores "$S1" $prec 1080,10985 compute; done
  for T in 64 72; do run F-loc $T close "$PL2" "--localalloc" $prec 1080,10985 compute; done
done
echo "##### round 2 (no time record) $(date +%T)"; partA 2 --noprofile; partB 2 --noprofile
rm -f $OUT.raw
echo "cases: $(wc -l < $OUT)"
echo "DONE $(date)"
