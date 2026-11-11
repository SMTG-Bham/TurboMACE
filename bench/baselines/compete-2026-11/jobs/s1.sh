#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --job-name=cm-s1
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/dev/compete-matrix/%x-%j.out
# S1 first-call time of TurboMACE (current main), fresh process, cold (empty NVRTC kernel cache) and warm; OMAT-0 medium SrTiO3 fp32+fp64.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE
T=$R/wt/compete-matrix
cd $T
source scripts/cluster/env.sh >/dev/null 2>&1
source scripts/cluster/envs/_caches.sh
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"; hostname
probe() { bash scripts/cluster/envs/tm.sh python -m bench.plan.probe --package tm --precision $2 --atoms $1 --calls 1 2>/dev/null | grep '^PROBE_JSON' | sed 's/^PROBE_JSON //' |
    python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print(f\"{r['package']:5s} {r['atoms']:9d} load={r.get('load_s',0):6.2f}s first={r.get('first_call_s',0):6.2f}s total={r.get('load_s',0)+r.get('first_call_s',0):6.2f}s {r['status']}\")" 2>&1 || true; }
for prec in fp32 fp64; do
for n in 40 40000 975560; do
  KC=/tmp/$USER-kc-$SLURM_JOB_ID-$n-$prec; rm -rf $KC
  for state in cold warm; do
    echo -n "tm $prec $state  "; TM_KERNEL_CACHE=$KC probe $n $prec
  done
done
done
echo end
