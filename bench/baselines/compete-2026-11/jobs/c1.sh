#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --job-name=cm-c1
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# compete-matrix: C1/C2 capacity of TurboMACE (current main): largest system completing 3 jittered E+F+S calls, bisected to 3%.
# tm = untiled (auto_tile off), tm-tiled = automatic tiling with host offload / host keep. STAGE selects what runs.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
cd $T
O=$T/bench/baselines/compete-2026-11
export TM_BENCH_DEVICE=A100-80
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname
C="bash scripts/cluster/envs/tm.sh python -m bench.plan.capacity"
STAGE=${STAGE:-all}
if [ "$STAGE" = all ] || [ "$STAGE" = untiled ]; then
for prec in fp32 fp64; do
  $C --row C1 --package tm --precision $prec --start 800000 --growth 1.4 --tol 0.03 --timeout 3600 --out $O/C1-tm.jsonl
done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = tiled ]; then
  $C --row C1 --package tm-tiled --precision fp32 --start 20000000 --growth 1.2 --tol 0.03 --timeout 5400 --out $O/C1-tm-tiled.jsonl
  $C --row C1 --package tm-tiled --precision fp64 --start 8000000 --growth 1.25 --tol 0.03 --timeout 5400 --out $O/C1-tm-tiled.jsonl
fi
if [ "$STAGE" = all ] || [ "$STAGE" = water ]; then
  $C --row C2 --model mpa0 --structure water --package tm-tiled --precision fp32 --start 16000000 --growth 1.25 --tol 0.03 --timeout 5400 --out $O/C2-tm-tiled.jsonl
fi
echo end
