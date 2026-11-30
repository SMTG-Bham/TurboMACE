#!/bin/bash
#SBATCH -J tm-sc529
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-03:30:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -G a100:1
#SBATCH -o /scratch/lslocomb/TurboMACE/build/claude-1129b/sc529/slurm.%j.out
#SBATCH -e /scratch/lslocomb/TurboMACE/build/claude-1129b/sc529/slurm.%j.err
# #529 / #373: settle the 5 meV/molecule ranking of 16-bead Suzuki-Chin vs TI-reweighted Trotter (and Eco) in
# 32-water MACE-OFF23 small fp32 at 300 K with a second, larger Trotter reference (128 beads, check 64) and twice the
# walkers of the 27 Nov sweep (bench/baselines/pimd-water-schemes-a100-2026-11-27/water-300K.json).
# Criterion fixed before the run: a scheme passes at 5 meV/molecule when |dV| + 2 se and |dK_cv| + 2 se are both
# <= 5 against the 128-bead reference, and the reference counts as converged when the 64-bead check passes too.
set -o pipefail
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8
D=build/claude-1129b/sc529
git rev-parse HEAD > $D/HEAD; nvidia-smi --query-gpu=name,memory.total --format=csv > $D/gpu.txt; hostname >> $D/gpu.txt
python examples/pimd/eco_water.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --precision fp32 --device cuda \
  --molecules 32 --walkers 16 --ps 3 --timestep 0.25 --temperature 300 --beads 16 --reference 64 128 \
  --suzuki-chin --omega-max 4000 --checkpoint-interval 2000 --out $D/water-300K-ref128.json > $D/run.log 2>&1
rc=$?
python examples/pimd/eco_water.py --assess $D/water-300K-ref128.json --energy-tolerance 5 > $D/assess.log 2>&1 || true
echo "rc=$rc"; tail -20 $D/run.log; cat $D/assess.log
exit $rc
