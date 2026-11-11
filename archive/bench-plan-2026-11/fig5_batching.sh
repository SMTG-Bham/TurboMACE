#!/bin/bash
# Fig. 5 batching cases (GPU 0): 5/40/135-atom SrTiO3 cells, batch 1/8/64/512, fp32, E+F+S, OMAT-0 medium.
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/TurboMACE
B=1,8,64,512; S=1,2,3
run() { bash bench/plan/run_g0.sh "$@"; }
run tm   python -m bench.plan.common run --row P2 --prec fp32 --pkgs tm --sizes $S --batches $B
run cueq python -m bench.plan.common run --row P2 --prec fp32 --pkgs mt-cueq --sizes $S --batches $B
run sx   python -m bench.plan.common run --row P2 --prec fp32 --pkgs sx-cap --sizes $S --batches $B
run tm   python -m bench.plan.common run --row P2 --prec fp32 --pkgs ts-tm,ts-mt --sizes $S --batches $B
echo FIG5 DONE
