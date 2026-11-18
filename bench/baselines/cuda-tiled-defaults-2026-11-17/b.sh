#!/bin/bash
# #105 defaults, job B (waits for job A's build): compute() of mixed sizes in one process, 10M fp32 and 6.5M fp64
# timings, MD at 10M and 20M atoms and relaxations, each with the new defaults and with both switches off.
# Run with --mem=240G --cpus-per-task=16.
set -uo pipefail
. <project>/scratch/2026-11/cuda-r2/dflt/common.sh
for i in $(seq 1 90); do [ -e $F/BUILD_OK ] || [ -e $F/BUILD_FAILED ] && break; sleep 20; done
[ -e $F/BUILD_OK ] || { echo "NO_BUILD"; exit 1; }
echo "build $(cat $F/BUILD_OK)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; free -g | head -2
OUT=$F/b-$SLURM_JOB_ID; mkdir -p $OUT
ENVS="" cap seq-on seq fp32 10000000 25300000
ENVS="$OFF" cap seq-off seq fp32 10000000 25300000
for rep in 1 2; do
  ENVS="TAGX=-on" prof on-10M 10000000 fp32 2
  ENVS="$OFF TAGX=-off" prof off-10M 10000000 fp32 2
done
ENVS="TAGX=-on" prof on-6.5M-fp64 6500000 fp64 2
ENVS="$OFF TAGX=-off" prof off-6.5M-fp64 6500000 fp64 2
ENVS="" cap md10-on md fp32 10000000 8
ENVS="$OFF" cap md10-off md fp32 10000000 8
ENVS="" cap md20-on md fp32 20000000 6
ENVS="$OFF" cap md20-off md fp32 20000000 6
ENVS="" cap lbfgs2-on relax fp32 2160000 lbfgs 8
ENVS="$OFF" cap lbfgs2-off relax fp32 2160000 lbfgs 8
ENVS="" cap fire8-on relax fp32 8000000 fire 8
ENVS="$OFF" cap fire8-off relax fp32 8000000 fire 8
ENVS="" cap md6-fp64-on md fp64 6500000 6
ENVS="$OFF" cap md6-fp64-off md fp64 6500000 6
echo "END $(date +%T)"
