# Centroid force matching for water

Train a correction to a classical potential from ring-polymer trajectories. At each saved centroid geometry, the Te-PIGS force target is the bead-average physical force minus the baseline force at that centroid. The fitted correction then runs alongside the same baseline in classical MD. [Te-PIGS method](https://arxiv.org/abs/2208.06205)

## Export training, validation and test trajectories

From the repository root, use independent seeds and the same model, isotope masses, density and sampling temperature. Splitting by trajectory keeps neighbouring frames together.

```bash
python examples/pimd/tepigs_water.py --model water.tmace --seed 17 --labels train.xyz
python examples/pimd/tepigs_water.py --model water.tmace --seed 81 --labels valid.xyz
python examples/pimd/tepigs_water.py --model water.tmace --seed 117 --labels test.xyz
```

For an existing run, use `export_centroid_forces(path, results, model, discard=...)` from `turbomace.pimd.coarse_graining`. See {py:func}`turbomace.pimd.coarse_graining.export_centroid_forces` for the accepted results and output fields. Set `trajectory_interval` when sampling and give `discard` in fs. The extended XYZ file stores the residual in `REF_forces` in eV/Å. Use unconstrained bead coordinates and full forces for this export. A centroid bias changes the distribution of sampled geometries.

For either label route, pass the potential used for sampling, including the
same dispersion settings. Keep the walker's input features on `result.atoms`.
The functions check the saved program or custom model fingerprint, dispersion
and per-walker inputs where the result records them. They allow re-evaluation
on another device or with different numerical settings. For a legacy run or
a custom model without `checkpoint_fingerprint()`, check any unrecorded
settings yourself. Keep positions, steps, forces and any variable cells
aligned when selecting frames. An export error leaves an existing file intact.

## Labels at one bead

`replica_force_series(result, model, weights)` labels each saved frame at bead 0 instead of the centroid. It returns `replica_mean_force`, the scaled-gradient estimator of [Kapil](https://arxiv.org/abs/2610.32652): a weighted sum of the physical and spring forces on the beads. It needs `beads_in_trajectory=True` and unconstrained, unbiased Trotter sampling. Its conditional mean is the mean force of one bead's distribution, the quantum position density, not the centroid potential of mean force, so it fits a different correction from the Te-PIGS one above.

Every weight vector that starts with 1 gives the same mean, and the weights set the noise. For a harmonic potential of curvature `k`, with `omega_P = P kB T / hbar` and `alpha = arccosh(1 + k / (2 m omega_P**2))`, the weights `cosh((P/2 - p) alpha) / cosh(P alpha / 2)` for `p = 0, ..., P-1` cancel the noise exactly.

`turbomace bench mean-force-variance` compares the labels with `centroid_forces` on one hydrogen atom in a quartic trap, at 8–32 beads. See the [19 December baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/mean-force-variance-2026-12-19.md).

- **Fitted weights:** `fit_replica_weights(positions, forces, masses, temperature)` returns the weights with the smallest mean square of the label, which are the least noisy. It is a least-squares fit over the beads, needing no bins of the coordinate. Fit on other frames than you label, for example on one half of the walkers for the other. In the trap these gave 2–8% of the centroid label's noise, as did the harmonic weights for the run's mean curvature, `<-F . q> / <q . q>`.
- **Fixed weights:** the trap's harmonic part, bead 0 alone or all ones are noisier, and lose more as `P` grows.
- **Coupled modes.** A single weight vector treats stiff and soft modes alike. With a reference Hessian, `harmonic_replica_force` uses the harmonic weights separately in each mass-weighted normal mode. This cancels all noise for coupled stable harmonic vibrations. For a negative reference curvature it takes equal weights.
- **Choosing weights.** Compare the weightings on the system itself. Their differences in noise are the differences in the label's mean square. Use a fixed Hessian, or one computed from the selected bead alone. Dependence on the other beads can bias the mean.

### Measure noise at one geometry

For a molecule, binning by every Cartesian coordinate is impractical. Instead, hold one
bead or the centroid exactly at a chosen geometry. Two independent labels there have
mean squared difference twice the conditional variance. The example uses four disjoint
pairs so that neither a time average nor a fitted force field has to stand in for the mean.

```python
from ase.build import molecule
import numpy as np
from turbomace.pimd.coarse_graining import conditional_paths

water = molecule("H2O")
for anchor in (None, 0):  # centroid, then bead 0
    q, f, acceptance = conditional_paths(water, model, 8, 600, replica=anchor,
                                          walkers=8, steps=1500, refresh=0.4, seed=534)
    label = f[:, 300:].mean(axis=2)  # bead average, (chains, samples, atoms, 3)
    variance = ((label[:4] - label[4:])**2).mean(axis=(1, 2, 3)) / 2
    print(anchor, acceptance, variance.mean(), variance.std(ddof=1) / 2)
```

Use `replica_mean_force` with independent fitted weights to try other labels on the
**bead-conditioned** paths. The centroid and bead targets generally have different
means. The variance here is per Cartesian component, in (eV/Å)², at this geometry only.
Repeat at equilibrium geometries drawn separately from each target distribution for
an average over that distribution.

The sampler mixes the current path with a Gaussian ring of the same masses and
temperature, then accepts or rejects each whole ring using its change in mean
potential energy. This preserves the finite-bead equilibrium density without a
timestep. It stores repeated paths on rejection. Decrease `refresh` if acceptance
is low and check equilibration and mixing between chains. This is a small-system
diagnostic. An extended system may hardly ever accept a whole-ring proposal.

Apply a reference Hessian to the bead-0 paths from the last iteration. The
finite differences below cost 6N displaced force evaluations for N atoms, once
for a fixed reference. Keep atom order and axes consistent with the reference.

```python
from turbomace.pimd.coarse_graining import harmonic_replica_force
from turbomace.pimd.instanton import bead_hessians

H, _, _ = bead_hessians(model, water, water.positions[None])
label = harmonic_replica_force(q[:, 300:], f[:, 300:], water.get_masses(), 600, H[0])
```

Each mode has unit weight at the labelled bead. The other beads contribute
only their physical plus spring force, whose conditional mean is zero.
This leaves the target unchanged even with an approximate Hessian. Check the
variance on independent paths, especially for molecules that rotate relative
to a fixed reference.

## Measure label noise across geometries

Start from a multi-frame ASE file of independent, unconstrained structures
at the temperature and density of interest. Check that the equilibration is
long enough for the slow coordinates in your system.

```bash
turbomace bench conditional-force --model water.tmace --starts starts.xyz \
  --beads 8 --temperature 600 --walkers 4 --fit-walkers 2 \
  --equilibration 1024 --steps 600 --discard 200 \
  --centroid-refresh 0.24 --bead-refresh 0.16 --output conditional.json
```

Each frame starts an independent Trotter trajectory. The command uses its
last centroid and first bead as separate conditioning coordinates. Read
`centroid` as the noise of the centroid force. For labels of bead zero,
compare `bead`, `fitted` and `harmonic` with `average` on the same held-out
paths. Fitting uses separate chains. The harmonic weights use a dense
finite-difference Hessian at the fixed bead, once per target.

Check `complete` and look at each chain's acceptance and number of moves.
`pair_sem` uses disjoint walker pairs within one target. `target_sem` uses
the spread across independent starting frames. Repeating the run with a
different `--sampling-seed` and a new output file varies the conditional
chains at the same targets. Count each target only once in that comparison.
Increase the burn-in and chain lengths to test convergence. The
[small water example](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/conditional-force-2026-12-26.md)
includes a paired check of the mean forces.

## Fit and compare the spectrum

Fit the force residual with mace-torch, export the resulting checkpoint and evaluate it with the original potential. This example uses a small model for elemental water.

```bash
mace_run_train --name=water-correction --train_file=train.xyz --valid_file=valid.xyz \
  --loss=forces_only --forces_key=REF_forces --E0s='{1:0.0,8:0.0}' \
  --model=MACE --hidden_irreps='32x0e + 32x1o' --r_max=4.5
turbomace-export water-correction.model -o water-correction.tmace
python examples/pimd/tepigs_water.py --model water.tmace --correction water-correction.tmace \
  --check-labels valid.xyz test.xyz
python examples/pimd/tepigs_water.py --model water.tmace --correction water-correction.tmace \
  --compare-trpmd --beads 32 --trajectories 4 --spectrum water-comparison.txt
```

Reserve the test trajectories until the fit and all model choices are fixed.
`--check-labels` reads each file separately. It reports the root mean
square error per Cartesian component against the saved centroid forces
for the physical model and the sum, overall and for H and O. It also
checks how closely the original model evaluated on the saved coordinates
reproduces `centroid_forces - REF_forces`. Expect some roundoff from the
XYZ file. Investigate a large discrepancy before interpreting the errors.
The [small CPU fit](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/conditional-force-2026-12-26.md#a-small-centroid-fit-and-held-out-force-check)
shows why the overall error can hide a worse oxygen prediction.

Use the maximum correlation lag to assess the resolution. Zero padding
gives a finer grid without resolving closer peaks. The output contains hydrogen velocity power spectra on a common frequency grid. Use a dipole correlation for infrared intensities. Check the held-out force error, bead-count convergence and centroid distributions. A change of density, isotope mass or composition needs fresh validation. [Water example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/tepigs_water.py)

Time the fitted correction against on-the-fly bead forces on the same hardware from the repository root.

```bash
python -m bench.pimd_adiabatic_cost --water-model water.tmace --correction water-correction.tmace \
  --beads 32 --molecules 32 --omega 40000 --dt 0.05 0.25 --timing-steps 8
```
