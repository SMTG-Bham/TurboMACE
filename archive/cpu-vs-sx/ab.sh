#!/bin/bash
# ab.sh <rounds> <sizes> <precs> <label=worktree>...: interleaved A/B of CPU builds, graph scope, 16 threads,
# fresh process per case and round. Each worktree must have build/cpuonly (tiling/build/opt_build_cpu.sh).
# Appends JSON records to $OUT (default bench/cpu_vs_sx/ab.jsonl). Run under: srun --jobid=J --overlap -n1 -c 16 bash ab.sh ...
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/tiling/build
rounds=$1; sizes=$2; precs=$3; shift 3
OUT=${OUT:-$R/cpu-vs-sx/bench/cpu_vs_sx/ab.jsonl}
SC=${SCOPE:-graph}; MODEL=${MODEL:-omat0}; THR=${THR:-16}
CORES=$(bash $T/core_slice.sh 0 $THR)
for r in $(seq 1 $rounds); do
 for n in $sizes; do for pr in $precs; do
  for lw in "$@"; do
   lab=${lw%%=*}; wt=${lw#*=}
   OMP_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR CUDA_VISIBLE_DEVICES= taskset -c $CORES \
     bash $T/wt_run_cpu.sh $wt python $R/cpu-vs-sx/bench/plan/cpu_case.py --pkg tm --row AB --model $MODEL --prec $pr \
       --atoms $n --scope $SC --threads $THR --samples ${SAMPLES:-20} --warmup 3 --budget 120 --no-fid --tag "$lab r$r" \
       --out $OUT 2>&1 | grep -E "median|Error|error" | sed "s/^/$lab r$r n=$n $pr: /"
  done
 done; done
done
