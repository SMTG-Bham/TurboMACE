#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=cm-report
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
T=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/wt/compete-matrix
cd $T
bash scripts/cluster/envs/tm.sh python -m bench.plan.compete_report > $T/bench/baselines/compete-2026-11/tables.md 2>$T/../../scratch/2026-11/dev/compete-matrix/report.err
echo rc=$?
echo end
