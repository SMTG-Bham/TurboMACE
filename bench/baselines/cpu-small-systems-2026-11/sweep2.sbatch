#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbdefault
#SBATCH --partition=icelake-shared
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --job-name=tm-cpu-286
#SBATCH --dependency=singleton
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cpu-wave1/sh-logs/%x-%j.out
# #286 follow-up: does the 40-atom process-to-process bimodality come back with the pre-wave-1 code or the old paths
# of wave-1 switches?  40 atoms, 16 threads, graph mode, fresh process per sample, interleaved.
set -o pipefail
P=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
W=$P/wt/cpu-286-small-cells
WO=$P/wt/cpu-w1-base
D=$P/scratch/2026-11/cpu-wave1/cpu-286-small-cells
exec > >(tee "$D/sweep2-$SLURM_JOB_ID.out") 2>&1
source $P/TurboMACE/scripts/cluster/env.sh >/dev/null 2>&1
source $P/TurboMACE/scripts/cluster/envs/_caches.sh
export TMPDIR=$P/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OPENBLAS_NUM_THREADS=1
BENCH=$D/small_bench.py
OUT=$D/sweep2-$SLURM_JOB_ID.jsonl
echo "host $(hostname) job $SLURM_JOB_ID $(date) cand $(git -C $W rev-parse --short HEAD) old $(git -C $WO rev-parse --short HEAD)"
export OMP_PLACES=cores OMP_PROC_BIND=close
PIN="numactl --cpunodebind=0 --membind=0"
run() { local label=$1 prec=$2 py=$3 envs=$4
  (cd $5 && env $envs OMP_NUM_THREADS=16 $PIN $py $BENCH --precision $prec --tag "E:$label" --cases SrTiO3-40 --modes graph \
     --min-reps 100 --max-reps 100 --budget 0 --no-profile 2>&1 | grep '^R ' | sed 's/^R //' >> $OUT); }
for rep in $(seq 1 12); do for prec in fp64 fp32; do
  run main $prec $W/.venv-cluster/bin/python "" $W
  run old_43d2fdf $prec $WO/.venv-cluster/bin/python "" $WO
  run align0 $prec $W/.venv-cluster/bin/python "TM_ALIGN=0" $W
  run recv0 $prec $W/.venv-cluster/bin/python "TM_CONV_RECV=0" $W
  run align0_recv0 $prec $W/.venv-cluster/bin/python "TM_ALIGN=0 TM_CONV_RECV=0" $W
  run actsimd0 $prec $W/.venv-cluster/bin/python "TM_ACT_SIMD=0" $W
  run symtab0 $prec $W/.venv-cluster/bin/python "TM_SYMCON_TABLE=0" $W
  echo "rep $rep $prec $(date +%T) lines $(wc -l < $OUT)"
done; done
echo DONE
