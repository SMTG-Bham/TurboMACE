#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=tm-cpu-316-edge-tiles
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/cpu-316-edge-tiles/%x-%j.out
# #316: the stand-alone conv forward benchmark (present per-edge kernel against edge-tiled kernels) on one exclusive
# Ice Lake node, socket 0 pinned, with the engine's own per-op profile of the same case from the same node.
#   REPS (default 3) fresh processes per case   ROUNDS (5)   INNER (3)   EXTRA=0 skips the side cases
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
D=$P/scratch/2026-11/cpu-wave1/cpu-316-edge-tiles
W=$P/wt/cpu-316-edge-tiles
WB=$P/wt/cpu-w3-base
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)   cpus: $(nproc)"
lscpu | grep -E "Model name|L1d|L2|L3"
echo "thp: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
( cd $W/archive/cpu-conv-tiles && sha256sum conv_tiles_bench.cpp present_kernel.hpp layer_instr.txt )
source $D/build.sh || { echo "BUILD FAILED"; exit 1; }
export OMP_PLACES=cores OMP_PROC_BIND=close
PIN="numactl --cpunodebind=0 --membind=0"
INSTR=$W/archive/cpu-conv-tiles/layer_instr.txt
A="--instr=$INSTR --graph=$D/data/graph1080.bin"
R="--rounds=${ROUNDS:-5} --inner=${INNER:-3}"
SUB="--only=present:weights,present:products,fused1,tile8,tile4f,tile8f,tile16f,tile32f,tile8f:order,send:tile8f"
NOHEAD="^  ins\|^CHECK\|^LAYER\|^COUNT\|^TILE"

echo "##### engine (wt/cpu-w3-base $(git -C $WB rev-parse --short HEAD)): per-op profile, SrTiO3 1080 atoms, ms per call"
echo "##### (the engine numbers its backward ops in the order they run: bwd conv#0 is the second conv layer)"
BENCH=$P/scratch/2026-11/supervisor/cpu_case_bench.py
for prec in fp64 fp32; do for T in 16 1; do
  ( cd $WB && OMP_NUM_THREADS=$T $PIN $WB/.venv-cluster/bin/python $BENCH --tag base --precision $prec --sizes 1080 --profile ) 2>/dev/null |
    $WB/.venv-cluster/bin/python -c "
import sys, json
res = prof = None
for l in sys.stdin:
    if l.startswith('RESULT '): res = json.loads(l[7:])
    if l.startswith('PROFILE '): prof = json.loads(l[8:])
ops = {o['op']: o['median_ms'] for o in prof['ops']}
E, T = res['edges'], res['threads']
print(f\"ENGINE {res['precision']} t{T} atoms {res['atoms']} edges {E} isa {res['isa']} call {res['median_ms']:.3f} ms\")
for k in ('fwd conv#0', 'fwd conv#1', 'bwd conv#0', 'bwd conv#1'):
    print(f\"ENGINE {res['precision']} t{T} {k:<11s} {ops[k]:9.3f} ms  {ops[k] * 1e6 * T / E:8.1f} ns per edge (thread time)\")
"
done; done

for rep in $(seq 1 ${REPS:-3}); do
  for prec in fp64 fp32; do for T in 16 1; do
    echo "##### real graph, v4 $prec, $T thread(s), process $rep $(date +%T)"
    OMP_NUM_THREADS=$T $PIN $D/bin/bench_v4_$prec $A $R --tag=real-$rep | grep -v "^  ins"
  done; done
done

if [ "${EXTRA:-1}" != 0 ]; then
  for prec in fp64 fp32; do for T in 16 1; do
    echo "##### cache-resident data (one spline row, one sender), v4 $prec, $T thread(s) $(date +%T)"
    OMP_NUM_THREADS=$T $PIN $D/bin/bench_v4_$prec $A $R $SUB --rows-mod=1 --snd-mod=1 --tag=resident | grep -v "$NOHEAD"
    echo "##### 8 spline rows (the table in L2), real senders, v4 $prec, $T thread(s) $(date +%T)"
    OMP_NUM_THREADS=$T $PIN $D/bin/bench_v4_$prec $A $R $SUB --rows-mod=8 --tag=rows8 | grep -v "$NOHEAD"
  done; done
  for prec in fp64 fp32; do
    for hot in 64 256 1000 2500 100000; do
      echo "##### synthetic graph (random senders, spline rows drawn from $hot rows of the table), v4 $prec, 16 threads $(date +%T)"
      OMP_NUM_THREADS=16 $PIN $D/bin/bench_v4_$prec --instr=$INSTR --hot=$hot $R $SUB --tag=synthetic-$hot | grep -v "$NOHEAD"
    done
    for T in 16 1; do
      echo "##### real graph, v3 flags (16 vector registers) $prec, $T thread(s) $(date +%T)"
      OMP_NUM_THREADS=$T $PIN $D/bin/bench_v3_$prec $A $R $SUB,tile8f:nv11 --tag=real-v3 | grep -v "^  ins\|^LAYER\|^COUNT\|^TILE"
    done
    echo "##### real graph, v4 $prec, 36 threads (every core of the socket) $(date +%T)"
    OMP_NUM_THREADS=36 $PIN $D/bin/bench_v4_$prec $A --rounds=9 --inner=3 $SUB --tag=real-t36 | grep -v "$NOHEAD"
  done
fi
echo "DONE $(date)"
