python3 -c "import os;print(len(os.sched_getaffinity(0)),sorted(os.sched_getaffinity(0)))"
S=$(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/core_slice.sh 16 32); echo slice $S
taskset -c $S python3 -c "import os;print(len(os.sched_getaffinity(0)))"
hostname; nproc; ls /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/ | head -30
