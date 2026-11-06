#!/bin/bash
# build.sh <worktree>: CPU-only build with all node cores (run under srun on the allocated node)
export CORES=$(bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/core_slice.sh 16 72); export JOBS=${JOBS:-40}
exec bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_build_cpu.sh "$@"
