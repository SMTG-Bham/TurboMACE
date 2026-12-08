# Centroid force matching for water

Train a correction to a classical potential from ring-polymer trajectories. At each saved centroid geometry, the Te-PIGS force target is the bead-average physical force minus the baseline force at that centroid. The fitted correction then runs alongside the same baseline in classical MD. [Te-PIGS method](https://arxiv.org/abs/2208.06205)

## Export training and validation trajectories

From the repository root, use independent seeds and the same model, isotope masses, density and sampling temperature. Splitting by trajectory keeps neighbouring frames together.

```bash
python examples/pimd/tepigs_water.py --model water.tmace --seed 17 --labels train.xyz
python examples/pimd/tepigs_water.py --model water.tmace --seed 81 --labels valid.xyz
```

For an existing run, use `export_centroid_forces(path, results, model, discard=...)` from `turbomace.pimd.coarse_graining`. See {py:func}`turbomace.pimd.coarse_graining.export_centroid_forces` for the accepted results and output fields. Set `trajectory_interval` when sampling and give `discard` in fs. The extended XYZ file stores the residual in `REF_forces` in eV/Å. Use unconstrained bead coordinates and full forces for this export. A centroid bias changes the distribution of sampled geometries.

## Fit and compare the spectrum

Fit the force residual with mace-torch, export the resulting checkpoint and evaluate it with the original potential. This example uses a small model for elemental water.

```bash
mace_run_train --name=water-correction --train_file=train.xyz --valid_file=valid.xyz \
  --loss=forces_only --forces_key=REF_forces --E0s='{1:0.0,8:0.0}' \
  --model=MACE --hidden_irreps='32x0e + 32x1o' --r_max=4.5
turbomace-export water-correction.model -o water-correction.tmace
python examples/pimd/tepigs_water.py --model water.tmace --correction water-correction.tmace \
  --compare-trpmd --beads 32 --trajectories 4 --spectrum water-comparison.txt
```

The output contains hydrogen velocity power spectra on a common frequency grid. Use a dipole correlation for infrared intensities. Check the held-out force error, bead-count convergence and centroid distributions. A change of density, isotope mass or composition needs fresh validation. [Water example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/tepigs_water.py)

Time the fitted correction against on-the-fly bead forces on the same hardware from the repository root.

```bash
python -m bench.pimd_adiabatic_cost --water-model water.tmace --correction water-correction.tmace \
  --beads 32 --molecules 32 --omega 40000 --dt 0.05 0.25 --timing-steps 8
```
