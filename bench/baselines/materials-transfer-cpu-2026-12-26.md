# Small periodic fits with OMAT-0 medium, 26 December 2026

Ridge was the only cold fit to reach all three validation targets on both sets.
Its changes to forces on unrelated slabs were among the largest. On Ni/Cu,
per-atom energy weighting reached the targets in 3.9 s and changed those forces
by 4.7 meV/Å. It missed the targets on Si/Ge. These results support keeping
the choice of loss and optimizer explicit.

## Protocol

Use [mlearn](https://doi.org/10.6084/m9.figshare.22721047.v2), file 40424156
([source study](https://doi.org/10.1021/acs.jpca.9b08723)). The two tasks
use different elements. Both come from the same collection. The slabs are
small, the test sets have only two examples each and overlap with OMAT
pretraining is unknown. This is a check of the fitting procedure, with
too little data to rank general-purpose models.

| Family | Training | Validation | Test | Unrelated |
| --- | --- | --- | --- | --- |
| Ni/Cu | Ni-39, Ni-44, Cu-37, Cu-41 | Ni-41, Cu-45 | Ni-37, Cu-38 | Ge-165, Si-65 |
| Si/Ge | Si-64, Si-66, Ge-169, Ge-165 | Ge-171, Si-65 | Si-68, Ge-173 | Ni-37, Cu-38 |

Read the JSON rows by `jid`. Construct ASE atoms using `elements`, `lattice_mat`
and `coords` (fractional unless `cartesian` is true) with three periodic axes.
Set `sample_id` to the ID. Write `train.xyz`, `validation.xyz`, `test.xyz` and
`retention.xyz` as extended XYZ. Keep energy in eV and forces in eV/Å.
I interpreted the deposited stress as compression-positive kbar and multiplied
by `-0.1 * ase.units.GPa` to get ASE stress in eV/Å³. The sign agrees with the
base predictions on separate Cu and Ni examples, with correlations above
0.97. That check cannot establish the absolute stress scale. The slab
stresses use the entire cell volume, including vacuum.

Run the [medium checkpoint](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_omat_0)
(`mace-omat-0-medium.model`, SHA-256
`d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a`)
with exact radial networks in fp64 on Linux, PyTorch 2.8.0+cpu, AMD EPYC 9V74.
I pinned each case to one core in a separate process. Other work ran on the
machine. Times are single observations and small differences are inconclusive.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
turbomace bench materials-transfer omat-0-medium.tmace metals --loo --json metals.json
turbomace bench materials-transfer omat-0-medium.tmace semiconductors --loo --json semiconductors.json
```

Each full batch has four structures and two independent composition columns.
Calibrate the energy zeros on the training residuals before scoring each
candidate. For the centred loss, remove the component along the training
composition columns at every step. Other Adam controls keep the initial
calibration fixed during each fit. The joint control also adjusts elemental
zeros by gradient descent. Force-only omits stress and energy. Otherwise
multiply the stress residual by 10 and add the three block mean squares.
All matrix optimizers use the centred loss, keep Adam on the other weights
and hand matrices above dimension 512 to Adam. SOAP refreshes every two updates.

Before fitting I fixed the splits, learning rates, checkpoints and simultaneous
validation targets at **15 meV/atom, 80 meV/Å and 0.5 GPa** for energy, force
components and six stress components. Score by the sum of squared ratios of
the validation MAEs to those targets. Try 3e-5 and 1e-4 (SOAP 1e-5 and 3e-5),
checking after one and three updates at each rate. For ridge, try penalties
1e-4 and 1e-2. Always start the warm Adam fit from the first penalty.

## Results

First hit and total search times are seconds, including calibration, training,
validation and earlier candidates in that arm. Charge both ridge and the warm
start for extracting features and solving the path. Exclude common input and
graph construction, optional fold diagnostics and final testing. A dash
means the arm missed the simultaneous validation targets. The reported test
MAEs use the lowest validation score within each arm. Retention is the mean
absolute change of force components on the unrelated split, in meV/Å.
Inference is the median of three native CPU calls on the prepared test graph
after the first call, in milliseconds. See the [arm definitions](../README.md).

### Ni/Cu

| Fit | Rate or λ, step | First hit | Total | Test meV/atom | Test meV/Å | Test GPa | Retention | Inference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| offset | – | – | 0.16 | 2.00 | 15.54 | 0.602 | 0.00 | 96.9 |
| ridge | 1e-4 | 39.05 | 39.35 | 2.90 | 14.50 | 0.155 | 64.54 | 127.2 |
| readout | 1e-4, 3 | – | 21.82 | 2.00 | 15.72 | 0.592 | 0.32 | 82.1 |
| total | 3e-5, 3 | 3.98 | 21.06 | 2.89 | 25.34 | 0.224 | 6.91 | 80.9 |
| centred | 3e-5, 3 | 4.77 | 22.42 | 3.01 | 17.49 | 0.160 | 3.49 | 102.3 |
| per-atom | 3e-5, 3 | 3.93 | 19.91 | 2.14 | 17.94 | 0.145 | 4.73 | 78.2 |
| forces | 3e-5, 3 | 11.41 | 22.84 | 2.43 | 18.17 | 0.307 | 1.94 | 72.6 |
| weak | 3e-5, 3 | 4.30 | 23.65 | 2.10 | 17.72 | 0.155 | 4.57 | 87.1 |
| joint | 3e-5, 3 | 3.95 | 21.48 | 2.89 | 25.35 | 0.224 | 6.91 | 69.9 |
| warm | 3e-5, 3 | 43.08 | 60.99 | 2.88 | 17.87 | 0.176 | 65.66 | 72.3 |
| muon | 3e-5, 3 | 5.00 | 22.91 | 3.17 | 24.79 | 0.166 | 12.65 | 107.7 |
| channels | 3e-5, 3 | 4.68 | 22.62 | 3.41 | 23.61 | 0.121 | 7.73 | 78.2 |
| radial | 1e-4, 3 | 4.10 | 22.40 | 3.29 | 23.44 | 0.117 | 8.94 | 77.7 |
| rms | 3e-5, 3 | 4.14 | 22.64 | 3.07 | 23.50 | 0.110 | 10.06 | 82.8 |
| soap | 3e-5, 3 | 5.84 | 27.41 | 3.19 | 23.94 | 0.163 | 12.97 | 83.5 |

### Si/Ge

| Fit | Rate or λ, step | First hit | Total | Test meV/atom | Test meV/Å | Test GPa | Retention | Inference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| offset | – | – | 0.13 | 18.51 | 73.46 | 0.297 | 0.00 | 47.1 |
| ridge | 1e-4 | 50.13 | 50.64 | 14.98 | 56.19 | 0.275 | 67.77 | 46.3 |
| readout | 1e-4, 3 | – | 23.62 | 18.47 | 73.36 | 0.300 | 0.06 | 39.3 |
| total | 1e-4, 1 | – | 25.68 | 12.41 | 59.44 | 0.462 | 10.76 | 43.7 |
| centred | 1e-4, 1 | – | 24.85 | 12.41 | 59.44 | 0.462 | 10.76 | 45.3 |
| per-atom | 3e-5, 3 | – | 24.67 | 14.67 | 48.91 | 0.176 | 3.97 | 38.6 |
| forces | 3e-5, 3 | – | 28.89 | 18.37 | 44.75 | 0.145 | 4.72 | 44.3 |
| weak | 1e-4, 3 | – | 24.97 | 19.06 | 47.05 | 0.183 | 3.81 | 44.6 |
| joint | 1e-4, 1 | – | 25.06 | 12.41 | 59.44 | 0.462 | 10.76 | 47.0 |
| warm | 3e-5, 1 | 53.88 | 73.29 | 13.85 | 58.79 | 0.271 | 67.27 | 45.1 |
| muon | 1e-4, 3 | – | 26.48 | 12.21 | 61.74 | 0.581 | 23.34 | 40.8 |
| channels | 1e-4, 3 | – | 28.95 | 9.60 | 66.16 | 0.526 | 25.84 | 40.4 |
| radial | 1e-4, 3 | – | 32.54 | 14.16 | 63.80 | 0.332 | 6.21 | 56.2 |
| rms | 1e-4, 3 | – | 30.79 | 9.41 | 62.11 | 0.573 | 24.68 | 35.8 |
| soap | 3e-5, 3 | – | 25.18 | 16.83 | 69.02 | 0.400 | 8.01 | 48.1 |

## Costs, time budgets and sensitivity

| Family | Features, s | Two penalties, ms | Both penalties with four deletion folds, ms | Feature arrays, KiB | Process peak, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ni/Cu | 38.45 | 5.45 | 4.23 | 140.5 | 2269 |
| Si/Ge | 49.21 | 18.36 | 7.99 | 222.0 | 2564 |

The two solve timings are independent and noisy at millisecond scale.
Both reuse the same features. Fold residuals omit the entire structure,
including its force and stress rows. The RSS column is the high-water mark
for the whole experiment. Stored optimizer tensors were 9.98 MiB for full
Adam, 6.23 for Muon, 7.48 for shared channels only, 5.85 with radial
matrices and 24.98 for SOAP. Readout Adam used 2.3 KiB.

Here are the best validation scores reached at each cumulative search
budget, with no interpolation between measured checkpoints. Lower is better.
The budgets summarise the recorded curves after the run.

| Optimizer | Ni/Cu 10 s | 20 s | 35 s | Si/Ge 10 s | 20 s | 35 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| centred | 0.448 | 0.179 | 0.179 | 3.337 | 1.783 | 1.783 |
| muon | 0.373 | 0.209 | 0.209 | 4.877 | 4.400 | 3.070 |
| channels | 0.201 | 0.187 | 0.187 | 4.349 | 2.873 | 2.471 |
| radial | 0.986 | 0.335 | 0.188 | 4.922 | 4.464 | 3.211 |
| rms | 0.213 | 0.168 | 0.168 | 4.669 | 3.925 | 2.403 |
| soap | 0.983 | 0.401 | 0.209 | 5.084 | 4.922 | 4.551 |

For a separate check, repeat each command with `--arms weak --weak-weight 0.01`
and again with 0.3. Compare those with the original 0.1 and 1. For channel
scaling use `--arms centred muon soap --channel-fan-in`. The same starting
weights W are evaluated in both runs. In the scaled run take the optimizer
step in U with W = U / √(input channels). The extra runs leave the primary
selection unchanged.

| Alternative | Ni/Cu first hit, s | Test meV/atom | Test meV/Å | Test GPa | Si/Ge first hit, s | Test meV/atom | Test meV/Å | Test GPa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy × 0.01 | 8.79 | 2.54 | 17.42 | 0.163 | – | 18.34 | 46.18 | 0.179 |
| Energy × 0.3 | 7.21 | 2.65 | 23.48 | 0.166 | – | 13.55 | 50.01 | 0.236 |
| Scaled Adam | 7.73 | 3.22 | 24.89 | 0.170 | – | 11.02 | 61.00 | 0.591 |
| Scaled Muon | 5.10 | 3.12 | 24.88 | 0.175 | – | 14.00 | 63.10 | 0.579 |
| Scaled SOAP | 5.49 | 3.12 | 24.78 | 0.175 | – | 17.18 | 69.82 | 0.416 |

The Ni/Cu centred Adam fit moved from 17.49 to 24.89 meV/Å under the change
of coordinates. None of the matrix optimizer variants hit all three Si/Ge
targets. Ridge and the warm start moved the unrelated stress components by
1.95 and 1.91 GPa there, respectively. Avoid choosing a default on these
short runs.

## Early trajectory checks

All 60 primary held-out trajectories completed eight 0.25 fs NVE steps
from 300 K, seed 711. The largest range of total energy was below
0.00004 meV/atom. This checks the immediate response of each exported
fit. Longer stability, convergence and throughput on accelerators remain open.

I also reran the selected energy-loss controls with `--nve-steps 200`
(50 fs), keeping the same seed and temperature. These were the offset,
total, centred, per-atom, force-only, joint and three reduced energy
weights. The reproduced test MAEs agreed to 1e-8 in the reported units.
All 36 trajectories completed. The largest total energy range per atom
was 0.00038 meV for Ni/Cu and 0.00145 meV for Si/Ge. This would miss
slow instabilities and says little about the equilibrium distribution.
