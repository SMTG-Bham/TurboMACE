#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
while srun_alive=$(pgrep -f "bench/plan/p[1].sh"); [ -n "$srun_alive" ]; do sleep 20; done
srun --jobid=60592734 --overlap -n 1 -c 8 bash bench/plan/p234.sh
