#!/bin/bash
# srun_g1.sh <script> <log>: run a bench script on the reservation (GPU 1 side), log on /rds; run it with run_in_background
exec srun --jobid=60765481 --overlap -n 1 -c 32 bash "$1" > "$2" 2>&1
