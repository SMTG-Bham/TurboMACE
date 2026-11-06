#!/bin/bash
# re-measurement after review: CUDA fp64, CUDA fp32, CPU fp64, CPU fp32 (separate locked calls)
B=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-att/build/review
J="srun --jobid=60592734 --overlap -n 1 -c 32 bash $B/bench.sh /rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-att python $B/rd.py"
$J 3 cuda float64 6 20 base_old new_old new_p new_p_mlp0 new_p_ovw0 omat_base omat_new > $B/m_cuda64.log 2>&1
$J 3 cuda float32 6 20 base_old new_old new_p new_p_mlp0 new_p_ovw0 omat_base omat_new > $B/m_cuda32.log 2>&1
$J 3 cpu float64 4 15 base_old new_p new_p_ovw0 omat_base omat_new > $B/m_cpu64.log 2>&1
$J 3 cpu float32 4 15 base_old new_p new_p_ovw0 omat_base omat_new > $B/m_cpu32.log 2>&1
