#!/bin/bash
#SBATCH --account=<account>
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=10:00:00
#SBATCH --output=<project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/%x-%j.out
# #318: TurboMACE (main 30d33575) against mace-torch 0.3.16 and Symmetrix-XL 0.1.2 on one exclusive Ice Lake node,
# 16 threads on socket 0 for every package, fresh process per case, three interleaved rounds (xcode_cpu.py).
# Fidelity against mace-torch fp64 (ASE scope) is checked at the end on the same structures.
set -o pipefail
source <project>/scratch/2026-11/cpu-wave1/cpu-318-claims/r2/common_icl.sh
X=$R/xcode_cpu.py
OUT=$R/xcode-$SLURM_JOB_ID.jsonl; DUMP=$R/xcode-dump-$SLURM_JOB_ID
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close TM_ROOT=$W
PIN="numactl --cpunodebind=0 --membind=0"
SX=$W/scripts/cluster/envs/sx012.sh
ls -la $P/TurboMACE/bench/plan/cache/sxjson012/omat0.json $P/venvs/sx012/bin/python
case1() {  # pkg prec cells scope tag [threads]
  local cmd T=${6:-16}
  if [ $1 = sxc ] || [ $1 = sxs ]; then cmd="bash $SX env OMP_NUM_THREADS=$T KOKKOS_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close $PIN python $X"; else cmd="$PIN $PY $X"; fi
  (cd $W && OMP_NUM_THREADS=$T timeout 3600 $cmd --pkg $1 --prec $2 --cells $3 --scope $4 --tag $5 --threads $T --out $OUT --dump $DUMP-t$T) 2>&1 \
    | grep -E "^ROW|Error|error|Traceback|Killed" | cut -c1-260
}
for rep in 1 2 3; do
  echo "##### round $rep $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  for prec in fp64 fp32; do for cells in 1 2 3 4 6 13; do
    for pkg in tm sxc sxs mt; do case1 $pkg $prec $cells ase r$rep; done
    case1 tm $prec $cells graph r$rep
    case1 mt $prec $cells graph r$rep
  done
  for cells in 2 3 4; do for pkg in tm sxc sxs mt; do case1 $pkg $prec $cells ase r$rep 1; done; done
  done
done
echo "##### fidelity against mace-torch fp64 (ASE scope) $(date +%T)"
for T in 16 1; do (cd $W && $PY $X --check --out $R/xcode-fidelity-t$T-$SLURM_JOB_ID.json --dump $DUMP-t$T); done
echo "rows: $(wc -l < $OUT)"
echo "worktree changes at end: $(git -C $W status --porcelain | wc -l)"
echo "DONE $(date -u +%FT%TZ)"
exec >&- 2>&-
exit 0
