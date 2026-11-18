#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: host D3/D4 dispersion (bench/dispersion_cpu.py, as in #317) on main 30d33575: SrTiO3 40/320/2560 atoms,
# 1 and 16 threads on socket 0, with the MACE CPU step of omat.tmace beside it, three rounds (fresh process each).
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
OUT=$R/disp-$SLURM_JOB_ID.jsonl
export OMP_PLACES=cores OMP_PROC_BIND=close
for rep in 1 2 3; do for T in 1 16; do
  echo "##### dispersion round $rep t$T $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  (cd $W && OMP_NUM_THREADS=$T numactl --cpunodebind=0 --membind=0 $PY -m bench.dispersion_cpu --sizes 2 4 8 \
     --model $P/omat.tmace --repeat 5) > $TMPDIR/d.log 2>&1
  sed "s/^/r$rep t$T /" $TMPDIR/d.log | tail -40 | tee -a $R/disp-$SLURM_JOB_ID.log | grep -E "Error|Traceback" 
  grep '^{' $TMPDIR/d.log | sed "s/^{/{\"round\": $rep, \"threads\": $T, /" >> $OUT
done; done
echo "rows: $(wc -l < $OUT)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
