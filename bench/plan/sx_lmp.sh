#!/bin/bash
# sx_lmp.sh <n> <steps> <profile capacity|speed> <fp32|fp64> [tiled yes|no] [skin]
# Symmetrix-XL through its LAMMPS Kokkos pair style (1 rank, GPU 1, cores c[7:14]); MACE-OMAT-0 medium on SrTiO3 5 n^3 atoms.
# Pair style, JIT arguments and run set-up follow the Symmetrix docs (user/lammps.md) and our sxl/compare.sh.
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; W=$R/bench-plan-b; S=$R/sxl; T=$R/tiling
n=$1; steps=$2; prof=$3; prec=$4; tiled=${5:-no}; skin=${6:-0.5}
source $T/scripts/cluster/env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=1 SYMMETRIX_JIT_CACHE=$HOME/.cache/symmetrix-jit OMP_NUM_THREADS=4
case $prec in fp32) style=symmetrix/mace/float32/kk; JA=$W/logs/jit_args_float32.txt;; fp64) style=symmetrix/mace/kk; JA=$W/logs/jit_args_float64.txt;; esac
CORES=$(python3 -c "import os;c=sorted(os.sched_getaffinity(0));print(','.join(map(str,c[7:14])))")
D=$W/logs/lmp; mkdir -p $D; tag=${prec}_${prof}_${tiled}_n${n}
cat > $D/in.$tag <<EOT
units metal
atom_style atomic
boundary p p p
atom_modify map yes
newton on
read_data $T/build/lammps_md/data.sto
replicate $n $n $n
pair_style $style no_domain_decomposition streamed_edges direct profile $prof allow_fixed_workspace $tiled $(cat $JA)
pair_coeff * * $S/omat.json O Ti Sr
neighbor $skin bin
velocity all create 300.0 1 mom yes rot no
timestep 0.001
fix nve all nve
thermo 1
thermo_style custom step pe ke etotal press
thermo_modify format float %.10g
run $steps
EOT
echo "=== LAMMPS sx $tag ($((5*n*n*n)) atoms) skin=$skin"
$EBROOTOPENMPI/bin/mpirun --oversubscribe -np 1 taskset -c $CORES $S/install-cuda-sm80/bin/lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in $D/in.$tag > $D/run_$tag.log 2>&1
grep -a -E "^ +0 +-|^Loop time|^Pair |ERROR|out of memory|illegal|Total wall" $D/run_$tag.log | cut -c1-250 | head -8
