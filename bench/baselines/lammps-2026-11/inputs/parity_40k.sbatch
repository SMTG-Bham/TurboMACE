#!/bin/bash
#SBATCH --account=scanlodo-sse-workflows
#SBATCH --qos=bbgpu
#SBATCH --partition=icelake-gpua100_80-shared
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --job-name=tm-l121
#SBATCH --output=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/cuda-issues/lmp121/main/run-%j.out
# #121 on main (with #275 ghbuf and #276 skip of past-cutoff gH rows): KOKKOS plugin against the bare engine at 40,000
# atoms, fp32 OMAT-0 medium, three interleaved rounds.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; D=$R/scratch/2026-11/cuda-issues/lmp121; M=$D/main; WT=$R/wt/md-ramp-resume-127; S=$R/sxl
source $R/TurboMACE/scripts/cluster/envs/_caches.sh
source $WT/scripts/cluster/env.sh >/dev/null 2>&1
export TMPDIR=$R/cache/tmp TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=16
cd $WT; git log --oneline -1; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
cmake --build build/cuda -j 16 --target turbomace_lammps 2>&1 | grep -E "error" | tail
ls build/cuda/libturbomace_lammps.so || exit 1
cmake -S lammps -B build/lammps-kk -DLAMMPS_HEADER_DIR=$S/lammps/src -DTURBOMACE_LAMMPS_LIBRARY=$WT/build/cuda/libturbomace_lammps.so \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=$S/lammps/lib/kokkos/bin/nvcc_wrapper -DTURBOMACE_KOKKOS=ON \
  -DLAMMPS_BUILD_DIR=$S/build/a6d5945e4acf363b -DKokkos_ARCH=sm_80 2>&1 | grep -iE "error" | head
cmake --build build/lammps-kk -j 8 2>&1 | grep -E "error" | head
ls build/lammps-kk/turbomaceplugin.so || exit 1
export OMP_NUM_THREADS=4
peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $1 & echo $!; }
for gh in auto no; do
  sed -e "s|wt/compete-matrix/build/lammps-kk|wt/md-ramp-resume-127/build/lammps-kk|" -e "s|precision fp32|precision fp32 ghbuf $gh|" $D/in.kk100 > $M/in.$gh
done
for round in 1 2 3; do
  pid=$(peak $M/mb_$round.txt)
  $WT/.venv-cluster/bin/python -W ignore $M/bare.py 2>&1 | grep BARE | sed "s/^/round $round /"
  kill $pid; echo "round $round bare peak MB $(sort -n $M/mb_$round.txt | tail -1)"
  for gh in auto no; do
    pid=$(peak $M/mk_${gh}_$round.txt)
    timeout 1200 $EBROOTOPENMPI/bin/mpirun --oversubscribe -np 1 $S/install-cuda-sm80/bin/lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in $M/in.$gh > $M/k_${gh}_$round.log 2>&1
    kill $pid
    l=$(grep -a "^Loop time" $M/k_${gh}_$round.log | awk '{print $4}')
    if [ -n "$l" ]; then echo "round $round ghbuf $gh loop ${l}s $(awk -v l=$l 'BEGIN{printf "%.3e atom-steps/s", 40000*100/l}') peak MB $(sort -n $M/mk_${gh}_$round.txt | tail -1) $(grep -a -A1 'Step' $M/k_${gh}_$round.log | tail -1)"
    else echo "round $round ghbuf $gh: $(grep -a -m2 -i error $M/k_${gh}_$round.log)"; fi
  done
done
