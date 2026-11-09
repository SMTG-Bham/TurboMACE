#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=05:00:00
#SBATCH --job-name=cm-t1
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# compete-matrix: TurboMACE (main 6f4caaf, #71-#88) rows T1 (throughput vs N), T2 (MPA-0 water), B1 (batching), X1 (control re-runs of the
# competitors at 1080 atoms, to show the 6-7 Nov competitor records are reproducible on this node type), S1 (first call).
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
cd $T
export TM_BENCH_OUT=$T/bench/baselines/compete-2026-11 TM_BENCH_DEVICE=A100-80
E="bash scripts/cluster/envs/tm.sh python -m bench.plan.common run"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
hostname
STAGE=${STAGE:-all}
if [ "$STAGE" = t2e ]; then
for prec in fp32 fp64; do
  $E --row T2 --model mpa0 --structure water --pkgs tm --scope e2e --sizes 27,216,1000,8000,64000,216000 --prec $prec --stop-on-fail --timeout 2400
done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = t1 ]; then
for prec in fp32 fp64; do
  $E --row T1 --model omat0 --structure srtio3 --pkgs tm --scope graph --sizes 2,3,4,6,10,20,34,58 --prec $prec --stop-on-fail --timeout 2400
  $E --row T1 --model omat0 --structure srtio3 --pkgs tm --scope e2e --sizes 2,3,4,6,10,20,34,58 --prec $prec --stop-on-fail --timeout 2400
done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = t2 ]; then
for prec in fp32 fp64; do
  $E --row T2 --model mpa0 --structure water --pkgs tm --scope graph --sizes 27,216,1000,8000,64000,216000 --prec $prec --stop-on-fail --timeout 2400
done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = b1 ]; then
for prec in fp32 fp64; do
  $E --row B1 --model omat0 --structure srtio3 --pkgs tm --scope graph --sizes 2x2x3,3x3x4 --batches 1,8,64,256,1024 --prec $prec
done
fi
if [ "$STAGE" = all ] || [ "$STAGE" = x1 ]; then
  $E --row X1 --model omat0 --structure srtio3 --pkgs sx012-cap,sx012-thr --scope ase --sizes 6 --prec fp32 --timeout 1200
  $E --row X1 --model omat0 --structure srtio3 --pkgs mt-cueq13,mt-oeq --scope graph --sizes 6 --prec fp32 --timeout 1200
  $E --row X1 --model omat0 --structure srtio3 --pkgs tm --scope graph --sizes 6 --prec fp32 --timeout 1200
fi
echo end
