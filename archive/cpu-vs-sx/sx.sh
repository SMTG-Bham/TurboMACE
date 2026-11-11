#!/bin/bash
# sx.sh <sizes> <precs>: Symmetrix-XL (capacity and speed profiles) on the same cores, ASE scope, 16 threads
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/tiling/build
sizes=$1; precs=$2
OUT=${OUT:-$R/cpu-vs-sx/bench/cpu_vs_sx/sx.jsonl}; THR=${THR:-16}
CORES=$(bash $T/core_slice.sh 0 $THR)
D=$R/cpu-vs-sx/bench/plan
for n in $sizes; do for pr in $precs; do for pk in ${PKGS:-sx-cap sx-thr}; do
 ( source $D/env_sx.sh >/dev/null 2>&1; export OMP_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR; unset OMP_PROC_BIND OMP_PLACES
   cd $R/cpu-vs-sx; taskset -c $CORES python $D/cpu_case.py --pkg $pk --row SX --model omat0 --prec $pr --atoms $n --scope ase \
     --threads $THR --samples ${SAMPLES:-20} --warmup 3 --budget 120 --no-fid --out $OUT 2>&1 | grep -E "median|Error|error" | sed "s/^/$pk n=$n $pr: /" )
done; done; done
