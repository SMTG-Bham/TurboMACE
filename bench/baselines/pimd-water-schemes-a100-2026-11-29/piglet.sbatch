#!/bin/bash
#SBATCH -J tm-piglet135
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-02:30:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -G a100:1
#SBATCH -o /scratch/lslocomb/TurboMACE/build/claude-1129b/piglet/slurm.%j.out
#SBATCH -e /scratch/lslocomb/TurboMACE/build/claude-1129b/piglet/slurm.%j.err
# #135: GLE4MD PIGLET fits for 8 and 12 beads (pigle-{8,12}_20_8_t, centroid kh_8-4, 300 K, 4000 cm^-1) in the
# 27 Nov setup (32 waters, MACE-OFF23 small fp32, eight 3 ps walkers at 0.1 fs, first ps discarded) against a
# 64-bead Trotter/PILE reference run in each case. Criterion fixed before the run (as on 27 Nov): PIGLET at P passes
# when dV and dK_cv are both within two combined standard errors of the reference.
set -o pipefail
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8
D=build/claude-1129b/piglet
git rev-parse HEAD > $D/HEAD; nvidia-smi --query-gpu=name,memory.total --format=csv > $D/gpu.txt; hostname >> $D/gpu.txt
rc=0
for P in 8 12; do
  python examples/pimd/eco_water.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --precision fp32 --device cuda \
    --molecules 32 --walkers 8 --ps 3 --timestep 0.1 --temperature 300 --beads $P --reference 64 \
    --piglet-xml $D/water-${P}beads.xml --checkpoint-interval 5000 --out $D/water-piglet-${P}-300K.json \
    > $D/run-$P.log 2>&1 || rc=1
  grep -v Warning $D/run-$P.log | tail -4
done
echo "rc=$rc"
exit $rc
