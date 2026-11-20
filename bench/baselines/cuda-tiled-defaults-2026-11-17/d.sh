#!/bin/bash
# #105 defaults, job D: 25.74M atoms fp32, three compute() calls in a row (docs/performance.md, #115). In job A the
# second call ran out of device memory with the defaults and with both switches off. Here: the rule before #105
# round 2 for the graph after a host-offload call (TM_COUNTS_OFFLOAD=0), with the switches off and on, and one run
# of the defaults with TM_DEBUG=1 for the allocation that fails. Same build as job C. --mem=240G --cpus-per-task=16.
set -uo pipefail
. <project>/scratch/2026-11/cuda-r2/dflt/common.sh
echo "build $(cat $F/BUILD_OK)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; free -g | head -2
OUT=$F/d-$SLURM_JOB_ID; mkdir -p $OUT
ENVS="WARM=0 $OFF TM_COUNTS_OFFLOAD=0 TAGX=-off-stored" prof off-stored-25.74M 25740000 fp32 2
ENVS="WARM=0 TM_COUNTS_OFFLOAD=0 TAGX=-on-stored" prof on-stored-25.74M 25740000 fp32 2
ENVS="WARM=0 $OFF TM_DEBUG=1 TAGX=-off-debug" prof off-debug-25.74M 25740000 fp32 2
tail -60 $OUT/$n-off-debug-25.74M.err | cut -c1-400
ENVS="WARM=0 $OFF TAGX=-off-25.6" prof off-25.6M 25600000 fp32 2
echo "END $(date +%T)"
