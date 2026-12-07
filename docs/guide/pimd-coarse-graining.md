# Centroid force matching for water

A Te-PIGS fit learns a force correction at an elevated sampling temperature. At each
centroid geometry the target is the average physical force over the beads minus the
baseline potential's force evaluated at the centroid. These instantaneous targets
fluctuate around the gradient of the centroid free energy, with a minus sign.
For a harmonic potential the residual vanishes for every path. At a given physical
temperature classical trajectories on that harmonic potential therefore sample the
exact centroid distribution. [Musil et al. (2022)](https://arxiv.org/abs/2208.06205)

The harmonic regression in `tests/pimd/test_pimd_coarse_graining.py` exports
eight-bead labels at 600 K, fits a spring correction to the force column and runs
classical Langevin MD on the sum at 300 K. It checks the centroid mean-square
displacement per axis against $k_B T/k$ using 24 independent trajectories.

From the repository root, sample independent training and validation water trajectories
with the same baseline model, isotope masses, density and sampling temperature.

```sh
python examples/pimd/tepigs_water.py --seed 17 --labels train.xyz
python examples/pimd/tepigs_water.py --seed 81 --labels valid.xyz
```

For existing runs use `export_centroid_forces(path, results, baseline, discard=1000)`
from `turbomace.pimd.coarse_graining`. Times are in fs. Export works with centroid or
full-bead trajectories. Saved centroid forces have shape `(frames, atoms, 3)`. The baseline returns one
three-component force per atom across each chunk of frames. A shape error leaves the previous dataset intact.
Extended XYZ stores each frame's cell, periodicity, elements,
masses, walker ID, step, temperature and bead count. The force columns are
`centroid_forces` and `REF_forces` in eV/Å. The exporter preserves graph and
atom features such as charge, spin, applied electric field and local embeddings.
Use `REF_forces` for a correction conditioned on these same features. Centroid
bias forces are excluded from the labels. A bias changes the sampling weights
across centroid positions. Fixed bead coordinates and contracted forces are
unsupported for this export.
The examples use neutral, elemental water. Split by independent trajectory to keep
temporally adjacent frames together.

A force-only mace-torch fit can then be exported and added to the same physical model.
Choose the network size, training length and force tolerance using the validation trajectory.

```sh
mace_run_train --name=water-correction --train_file=train.xyz --valid_file=valid.xyz \
  --loss=forces_only --forces_key=REF_forces --E0s='{1:0.0,8:0.0}' \
  --model=MACE --hidden_irreps='32x0e + 32x1o' --r_max=4.5
turbomace-export water-correction.model -o water-correction.tmace
python examples/pimd/tepigs_water.py --correction water-correction.tmace \
  --compare-trpmd --beads 32 --trajectories 4 --spectrum water-comparison.txt
```

The production script equilibrates classical MD on the sum at the physical temperature,
then computes the hydrogen velocity spectrum in NVE. With `--compare-trpmd`, independent
TRPMD replicas equilibrate on the physical model in the same initial box. The output gives
both H velocity spectra on the same frequency grid, using identical position differences,
correlation times and windowing. Multiple replicas add pointwise standard errors across
trajectories. Each method also reports its O–H band maximum and intensity-weighted mean
from 2800 to 4200 cm⁻¹. Experimental IR intensities
require a dipole correlation. For a band-position comparison, liquid water has
a broad IR stretching band near 3400 cm⁻¹. Compare its location with the computed
power spectrum and use a dipole spectrum for intensity comparisons.
[Liquid-water infrared spectroscopy](https://www.mdpi.com/1422-0067/26/11/5187)

Check
convergence in bead count and sampling temperature. Validate a correction anew for changes
in composition, isotope masses, pressure or density. Compare centroid distributions at the
fitting temperature as a static check. Bead radial distributions and the centroid-virial kinetic
energy require information about internal modes. Absolute thermodynamic quantities also
require additional free-energy or entropy information. [Shen et al. (2026)](https://arxiv.org/abs/2602.18821)

The separate `replica_mean_force(q, f, masses, temperature, weights, replica=0)` in the
same module implements the scaled-gradient estimator for the conditional mean force at
one selected **bead position** of a Trotter path. Use continuous bead positions and the
unbiased physical forces on every bead. For a saved full-bead trajectory,
`replica_force_series(result, model, weights, replica=0)` evaluates these forces and
returns one force label per frame. The first weight (on the selected bead) is one.
Fit the remaining weights on independent samples, then evaluate their variance against
primitive weights `[1, 0, ...]` on held-out samples at that bead position. Harmonic
weights from equation 6 give a constant label at fixed bead position. This estimator
trains a single-replica PMF. The centroid export above uses the force conjugate to the
centroid coordinate. [Kapil (2026)](https://arxiv.org/html/2610.32652)

For an eight-bead harmonic oscillator at 260 K with mass 1.2 amu and force
constant 4 eV/Å², the exact force-label variance conditional on one replica
is 0.02745 (eV/Å)² with primitive weights and 0.05420 (eV/Å)² with equal
weights (the bead-averaged force). The harmonic weights give zero variance
to roundoff. These numbers use the Gaussian distribution of the remaining
seven beads at a fixed replica coordinate. At a fixed *centroid* coordinate
the bead-averaged force already has zero conditional variance for this oscillator.

## Cost of generating the centroid force on the fly

`python -m bench.pimd_adiabatic_cost` evaluates the harmonic test for the adiabatic
scheme proposed in issue #539. It propagates each mode's two-by-two position and
momentum covariance to the exact steady state of the *discrete* integrator. Its
reference includes both the physical harmonic curvature and the rescaled spring;
the fictitious mass and friction use the chosen separation frequency Ω. This test
covers the normal-mode splitting error without sampling or force timing.
[Zeng and Manolopoulos, Appendix A](https://arxiv.org/html/2607.06414)

For a 3600 cm⁻¹ stretch, 32 Eco beads, T = 100 K and Tₑ = 600 K, the following are the
largest internal-mode position variance errors across the beads' normal modes. Each
step counts one production force batch with all 32 beads. Startup, training and
equilibration are excluded.

| Ω (cm⁻¹) | dt (fs) | OBABO exact | BCOCB Cayley | Batches/ps | Bead evaluations/ps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40,000 | 0.01 | 1.68% | 0.033% | 100,000 | 3,200,000 |
| 40,000 | 0.05 | 70.4% | 0.82% | 20,000 | 640,000 |
| 40,000 | 0.10 | unstable | unstable | 10,000 | 320,000 |
| 20,000 | 0.10 | 70.4% | 0.82% | 10,000 | 320,000 |
| 10,000 | 0.25 | 182% | 1.29% | 4,000 | 128,000 |

At the paper's Ω the 0.05 fs BCOCB step still costs five times the bead evaluations
of 32-bead TRPMD at 0.25 fs. Production on a trained centroid potential at 0.25 fs
takes 4,000 baseline and 4,000 correction evaluations/ps, shared across no beads.
The one-time PIMD training and fitting costs and the cost per batched call determine
the wall-time crossover. At smaller Ω the harmonic centroid decouples identically,
so this test cannot establish adiabatic separation for anharmonic water. An
anharmonic, matched-accuracy spectrum and timing comparison remain necessary
before adding a production driver.


With `--beads 8 16 32 --omega 40000 --dt .01 .05 .1`, the maximum BCOCB
Cayley variance errors at 0.05 fs are 0.794%, 0.823% and 0.822% for 8, 16
and 32 beads. Each is relative to that bead count's modified Hamiltonian.
The harmonic centroid autocorrelation has amplitude `kBT/(m ω²)` and time
dependence `cos(ωt)`, independent of Ω and the internal-mode masses. At
finite step size its frequency is `2 asin(ω dt/2)/dt` under velocity Verlet.
For the 3600 cm⁻¹ stretch the predicted frequency shifts are +0.0069, +0.1725
and +0.6901 cm⁻¹ at 0.01, 0.05 and 0.10 fs respectively. Internal-mode
instability at 0.10 fs still rules out that step at Ω = 40,000 cm⁻¹.

### Anharmonic bias and the water cost decision

`python -m bench.pimd_adiabatic_anharmonic` uses two Trotter beads and a bounded asymmetric
stretch $V(q)/(k_BT)=q^2/2+q^3/6+0.04q^4$. Its harmonic wavenumber is 3,600 cm⁻¹ and $q$ is
in units of the harmonic thermal width at 100 K. With one internal coordinate, quadrature gives
the centroid mean force in both the 600 K Te-PIGS ensemble and the modified on-the-fly ensemble.
Independent thermal initial states then give a spectral check without fitting a potential.
The reported quantity is the mean of each trajectory's velocity-power first moment over
1,000–6,500 cm⁻¹, using a Hann window on 200 fs and 256 replicas.

| Hamiltonian / dynamics | Timestep (fs) | Band moment (cm⁻¹) |
| --- | ---: | ---: |
| Exact two-bead Te-PIGS centroid PMF | 0.025 | 5,018 |
| Exact two-bead modified centroid PMF | 0.025 | 3,827 |
| On the fly, Ω = 40,000 cm⁻¹ | 0.01 | 3,852 |
| On the fly, Ω = 20,000 cm⁻¹ | 0.01 | 3,881 |
| On the fly, Ω = 10,000 cm⁻¹ | 0.01 | 3,915 |
| On the fly, Ω = 10,000 cm⁻¹ | 0.05 | 3,896 |
| On the fly, Ω = 10,000 cm⁻¹ | 0.25 | Unstable |

The modified centroid PMF shifts the band by −1,191 ± 11 cm⁻¹ relative to the exactly integrated
Te-PIGS PMF in this model. At 0.01 fs, reducing Ω from 40,000 to 10,000 cm⁻¹ changes the measured
band moment by another 62 cm⁻¹. This two-bead example isolates the approximation and the effect of
frequency separation. The shift is specific to this anharmonic potential.

A separate cost check used 32 waters and 32 beads on one CPU thread in fp64. With MACE-OFF23 small,
the baseline force batch on a fixed geometry and cached neighbours took 373 ms. The classical NVE
step on the baseline plus a trained two-interaction MACE correction took 18.6 ms. Timings were the
best of three warm eight-step measurements. At the stable 0.05 fs harmonic setting the on-the-fly
**forces alone** project to 7,462 wall seconds per ps of spectrum, versus 74 seconds for corrected
MD at 0.25 fs. This allows 7,387 seconds of one-time training-data generation and fitting per ps
of planned production before the two costs cross. Even if 0.25 fs were usable on the fly, the
corresponding allowance would be 1,418 seconds per ps.

The timing fit used `16x0e + 16x1o`, cutoff 4.5 Å, one epoch, and nine training and nine independent
validation frames from two-water eight-bead runs. Its held-out force error was 260 meV/Å. These
timings measure the cost of the two architectures, and the size and training budget of a
spectroscopically accurate correction may differ. To evaluate another correction or machine:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.pimd_adiabatic_cost \
  --water-model MACE-OFF23_small.tmace --correction water-correction.tmace --beads 32 \
  --molecules 32 --omega 40000 --dt 0.05 0.25 --timing-steps 8
# on a GPU (the A100 table below): add --device cuda --precision fp32 --timing-steps 50
```

On one A100-PCIE-40GB (ASU Phoenix, 29 November 2026) the same check used `--device cuda` and a stand-in
correction with the timing fit's architecture and random weights (`16x0e + 16x1o`, two interactions, 4.5 Å;
timing depends on the architecture only), 50 warm steps, best of three:

| Precision | 32-bead force batch | Corrected NVE step | On the fly, s/ps (0.05 / 0.1 fs) | Corrected MD, s/ps (0.25 fs) | Allowance, s per ps (0.05 / 0.1 fs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 2.60 ms | 0.99 ms | 52.0 / 26.0 | 3.95 | 48.1 / 22.1 |
| fp64 | 4.41 ms | 1.12 ms | 88.3 / 44.1 | 4.48 | 83.8 / 39.6 |

Batching the beads narrows the gap from about 100× on one CPU thread to 7–13× (fp32) per ps of spectrum,
for the forces alone. Corrected MD can then spend 22–48 GPU-seconds per ps of planned production on its
one-time PIMD data and fitting before the on-the-fly scheme catches up: about 7–16 minutes for a 20 ps
spectrum. The on-the-fly scheme also samples the modified centroid PMF, not the Te-PIGS one, which moved
the band by −1,191 cm⁻¹ in the anharmonic model above.

For this water workload (on one CPU thread and on an A100) the repeated force cost and the observed bias
at lower separation favour stopping at the issue's cost assessment. Reopening the production integrator would require
a target spectrum length and accuracy at which the measured training cost or force batching
changes the comparison.
