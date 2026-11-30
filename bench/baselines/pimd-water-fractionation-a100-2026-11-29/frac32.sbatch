#!/bin/bash
#SBATCH -J tm-frac32
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-02:30:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -G a100:1
#SBATCH -o /scratch/lslocomb/TurboMACE/build/claude-1129b/frac528/slurm.%j.out
#SBATCH -e /scratch/lslocomb/TurboMACE/build/claude-1129b/frac528/slurm.%j.err
# #528 open item "converge liquid-vapour H/D fractionation": examples/pimd/water_fractionation.py at P = 32 with the
# paired TD and scaled-coordinate estimators (--method both), defaults otherwise (32 waters, 8 liquid and 64 gas walkers,
# MACE-OFF23 small fp64). The pair P = 32 / 64 checks convergence in P, which the 11 November value (1000 ln alpha =
# 95 +- 10 at P = 32) did not. Criterion fixed before the run: converged in P if the P = 32 and P = 64 SC values of
# 1000 ln alpha agree within two combined standard errors.
cd /scratch/lslocomb/TurboMACE/examples/pimd
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
D=/scratch/lslocomb/TurboMACE/build/claude-1129b/frac528
git rev-parse HEAD > $D/HEAD-32
python water_fractionation.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --device cuda --precision fp64 \
  --beads 32 --method both --run-dir $D/run32 --checkpoint-interval 500 > $D/frac32.log 2>&1
rc=$?; echo "rc=$rc"; tail -30 $D/frac32.log; exit $rc
