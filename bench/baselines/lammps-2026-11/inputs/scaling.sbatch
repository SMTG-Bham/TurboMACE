#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --job-name=tm-n2-121
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cuda-issues/lmp121/n2/n2-%j.out
# #121: 2-node LAMMPS KOKKOS scaling (one A100-80 per node, OMAT-0 medium fp32 SrTiO3): weak (0.49M atoms per GPU)
# and strong (0.98M atoms on 1 and 2 GPUs); exchange through host (gpu_aware no) and device (yes, UCX).
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; D=$R/scratch/2026-11/cuda-issues/lmp121/n2; WT=$R/wt/lmp-ghbuf-121; S=$R/sxl
source $R/TurboMACE/scripts/cluster/envs/_caches.sh
source $WT/scripts/cluster/env.sh >/dev/null 2>&1
export TMPDIR=$R/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=16
export SLURM_EXPORT_ENV=ALL  # BlueBEAR sets NONE: srun steps (mpirun's remote prted) would get an empty environment
cd $WT; git log --oneline -1; scontrol show hostnames $SLURM_JOB_NODELIST | tr '\n' ' '; echo; nvidia-smi --query-gpu=name --format=csv,noheader
cd $D
[ -f data.sto.46 ] || $WT/.venv-cluster/bin/python mkdata.py 46 data.sto.46
[ -f data.sto.58 ] || $WT/.venv-cluster/bin/python mkdata.py 58 data.sto.58
LMP="$S/install-cuda-sm80/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half"
run() {  # tag, ranks, data, gpu_aware
  sed -e "s#DATA#$D/$3#" -e "s#GPUAWARE#gpu_aware $4#" in.tmpl > in.$1
  if [ "$2" = 1 ]; then cmd="mpirun -np 1 --host $(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)"; else cmd="mpirun -np 2 --map-by ppr:1:node"; fi
  $cmd --mca pml ucx $LMP -in in.$1 -log log.$1 > out.$1 2>&1
  echo "$1 ranks $2 $(grep -m1 ' atoms$' log.$1 | head -1) | $(grep 'Loop time' log.$1 | tail -1)"
  grep -A1 "^ *Step" log.$1 | tail -1 | sed 's/^/   first: /'; tail -n 30 log.$1 | grep -B1 "^Loop time" | head -1 | sed 's/^/   last:  /'
}
[ -f log.w1 ] || run w1 1 data.sto.46 no
run w2 2 data.sto.58 no
run w2d 2 data.sto.58 yes
[ -f log.s1 ] || run s1 1 data.sto.58 no
