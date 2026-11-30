#!/bin/bash
# #373 cutoff sensitivity: Eco at 16 beads with omega_max 3500 and 4500 cm^-1 (4000 is the archived
# bench/baselines/pimd-water-schemes-a100-2026-11-27/water-300K.json), same setup: 32 waters, MACE-OFF23 small fp32,
# 300 K, eight 3 ps walkers at 0.25 fs, against a 64-bead Trotter reference run in each case.
cd /scratch/lslocomb/TurboMACE
module load mamba/latest >/dev/null 2>&1; source activate turbomace-cuda
export OMP_NUM_THREADS=8
D=build/claude-1129b/eco373
for w in 3500 4500; do
  python examples/pimd/eco_water.py --model $HOME/.cache/mace/MACE-OFF23_small.tmace --precision fp32 --device cuda \
    --molecules 32 --walkers 8 --ps 3 --timestep 0.25 --temperature 300 --beads 16 --reference 64 \
    --omega-max $w --checkpoint-interval 2000 --out $D/water-300K-w$w.json > $D/run-w$w.log 2>&1
  echo "w=$w rc=$?"; grep -E '^P=' $D/run-w$w.log
done
