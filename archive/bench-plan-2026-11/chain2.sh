#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-a
sleep 60
while [ -n "$(pgrep -f 'bench/plan/chain[.]sh')$(pgrep -f 'bench/plan/p[1].sh')$(pgrep -f 'bench/plan/p234[.]sh')" ]; do sleep 20; done
srun --jobid=60592734 --overlap -n 1 -c 8 bash bench/plan/p56.sh
