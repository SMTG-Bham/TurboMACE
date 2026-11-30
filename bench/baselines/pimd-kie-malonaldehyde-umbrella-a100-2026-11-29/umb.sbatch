#!/bin/bash
#SBATCH -J tm-kie536
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-03:00:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -G a100:1
#SBATCH -o /scratch/lslocomb/TurboMACE/build/claude-1129b/kie536/slurm.%j.out
#SBATCH -e /scratch/lslocomb/TurboMACE/build/claude-1129b/kie536/slurm.%j.err
# #536: is the umbrella estimate of the malonaldehyde KIE (2.90 -> 3.17 at 64 beads, 1.2 -> 1.6 ps, two walkers per
# centre) under-sampled? Same example, 64 beads, fp64 on an A100, 13 centres x 8 replicas, 16000 steps of 0.25 fs
# (4 ps per walker), then the saved-window analysis through 1.2, 1.6, 2, 3 and 4 ps (500 fs discarded).
# Criterion fixed before the run: "reconciled" if the 4 ps umbrella ratio is within two combined standard errors of
# the constrained 5.5 +- 0.15 and the series moves towards it; otherwise not reconciled, and the components
# (activation shift, flux ratio, PMFs) are compared with the constrained runs'.
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8 PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so
D=build/claude-1129b/kie536; R=$D/malon-64
git rev-parse HEAD > $D/HEAD; nvidia-smi --query-gpu=name,memory.total --format=csv > $D/gpu.txt; hostname >> $D/gpu.txt
python examples/pimd/malonaldehyde_kie.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --device cuda \
  --precision fp64 --method umbrella --beads 64 --replicas 8 --steps 16000 --discard 500 --run-dir $R \
  > $D/umbrella.log 2>&1
rc=$?
for u in 1200 1600 2000 3000 4000; do
  echo "== until $u fs"
  python examples/pimd/malonaldehyde_kie.py --method saved-umbrella --run-dir $R --discard 500 --until $u 2>&1 \
    | grep -E 'Umbrella|Analysed|Disconnected|overlap'
done > $D/series.log
echo "rc=$rc"; grep -v -i warn $D/umbrella.log | tail -25; cat $D/series.log
exit $rc
