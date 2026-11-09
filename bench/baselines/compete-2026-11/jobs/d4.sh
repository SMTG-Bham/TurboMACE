#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --job-name=cm-d4
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# compete-matrix: D1 (MD throughput) and D4 (mixed relaxation with refill) of TurboMACE against torch-sim
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
cd $T
export TM_BENCH_OUT=$T/bench/baselines/compete-2026-11 TM_BENCH_DEVICE=A100-80
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname
bash scripts/cluster/envs/tm.sh python -m bench.plan.compete_drv ${GROUPS_RUN:-d4 d1}
echo end
