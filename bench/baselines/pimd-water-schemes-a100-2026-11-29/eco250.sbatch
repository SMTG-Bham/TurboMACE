#!/bin/bash
#SBATCH -J tm-eco250
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-01:20:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -G a100:1
#SBATCH -o /scratch/lslocomb/TurboMACE/build/claude-1129b/eco250/slurm.%j.out
#SBATCH -e /scratch/lslocomb/TurboMACE/build/claude-1129b/eco250/slurm.%j.err
# #373 "other temperatures": the 300 K water sweep repeated at 250 K (supercooled liquid; the generated box is
# equilibrated classically at 250 K): Trotter and Eco at 16 and 32 beads against a 128-bead Trotter reference with a
# 64-bead check, eight 3 ps walkers at 0.25 fs, MACE-OFF23 small fp32, omega_max 4000 cm^-1.
# Criterion fixed before the run (as at 300 K): a case passes 5 meV/molecule when |dV| + 2 se and |dK_cv| + 2 se are
# both <= 5 against 128 beads.
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8
D=build/claude-1129b/eco250
git rev-parse HEAD > $D/HEAD; nvidia-smi --query-gpu=name --format=csv,noheader > $D/gpu.txt; hostname >> $D/gpu.txt
python examples/pimd/eco_water.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --precision fp32 --device cuda \
  --molecules 32 --walkers 8 --ps 3 --timestep 0.25 --temperature 250 --beads 16 32 --reference 64 128 \
  --omega-max 4000 --checkpoint-interval 2000 --out $D/water-250K.json > $D/run.log 2>&1
rc=$?
python examples/pimd/eco_water.py --assess $D/water-250K.json --energy-tolerance 5 > $D/assess.json 2>&1 || true
echo "rc=$rc"; grep -E '^P=' $D/run.log
exit $rc
