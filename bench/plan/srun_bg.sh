#!/bin/bash
# srun_bg.sh <script> <log> [env...]: run a bench script in the reservation in the background (nohup), log on /rds
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c
nohup srun --jobid=60592734 --overlap -n 1 -c 32 bash "$1" > "$2" 2>&1 &
