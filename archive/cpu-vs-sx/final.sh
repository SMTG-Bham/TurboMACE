#!/bin/bash
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; D=$R/cpu-vs-sx/bench/cpu_vs_sx
bash $D/ase_tm.sh "40 135 1000 4000 10000" "fp64 fp32"
T=$R/tiling/build; CORES=$(bash $T/core_slice.sh 0 16)
for r in 1 2; do for sk in 0 1; do
 TM_CONV_SKIP=$sk OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= taskset -c $CORES bash $T/wt_run_cpu.sh $R/cpu-vs-sx python $R/cpu-vs-sx/bench/plan/cpu_case.py --pkg tm --row SK --model off23s --struct water --prec fp64 --atoms 960 --scope ase --threads 16 --samples 15 --warmup 3 --no-fid --tag "skip=$sk" --out $D/skip_off.jsonl 2>&1 | grep median | sed "s/^/off23s water skip=$sk: /"
done; done
