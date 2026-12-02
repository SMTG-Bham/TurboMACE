# Crystal free energies

Use a relaxed periodic supercell, its potential energy and the full Cartesian Hessian in atom-major order. The reference
checks the three rigid translations and the stability of every internal mode. The Hessian costs dense storage
proportional to the square of the atom count.

```python
from turbomace.vibrations import Vibrations
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy

vibrations = Vibrations(model).run(relaxed_supercell)
reference = HarmonicCrystal.from_vibrations(vibrations)
f = crystal_free_energy(reference, model, beads=16, temperature=300, run_dir="phase-I",
                        points=4, mass_points=6, replicas=2, checkpoint_interval=1000)
print(f.harmonic, f.anharmonic, f.quantum.delta_f, f.free_energy, f.error)  # eV per cell
```

The reference includes the classical free energy of the internal oscillators and a free centre of mass with partition
factor $V/\Lambda_M^3$, where $M$ is the cell's total mass and $\Lambda_M=\sqrt{2\pi\hbar^2/(M k_B T)}$.
The site energy sets the absolute potential energy origin. The first sampling stage uses one bead and fixes the
centre of mass. Gauss–Legendre walkers sample $(1-\lambda)V_{\rm harm}+\lambda V$ and integrate
$\langle V-V_{\rm harm}\rangle_\lambda$. The second stage integrates the quantum excess along the mass path on the
physical potential. Free translation has zero quantum excess in the Boltzmann path integral used here.

Each result refers to one labelled, localized crystal basin. Account for degeneracies of the phases being compared.
The calculation assumes translational invariance and sustained localization about the reference sites. Use a separate
run directory for each crystal and convergence setting. Repeating the same call restores the two stages. The reported
error combines their sampling errors. Check the bead count, quadrature nodes, sampling time, integration timestep,
supercell and the physical model when comparing polymorphs. The result is the Helmholtz free energy at the input
volume. A Gibbs free energy also requires treating the cell's volume distribution or its free-energy dependence on
volume. [Kapil and Engel (2022)](https://doi.org/10.1073/pnas.2111769119)

## Mapped energy and heat capacity

```python
from turbomace.pimd import pimd
from turbomace.pimd.hma import HMA

r = pimd(relaxed_supercell, model, beads=16, temperature=300, steps=5000,
         trajectory_interval=20, hma=HMA(reference, discard=500.0))
print(r.hma.energy_hma.mean(), r.hma.kinetic_hma.mean())  # eV per cell
print(r.hma.heat_capacity_hma)                            # eV/K per cell
```

The driver saves continuous bead positions and evaluates the estimators after sampling. To reuse a full-bead
trajectory, call `HMA(reference, discard=...).analyze(result, model)`. The harmonic map follows the Gaussian
width of each joint lattice and ring-polymer normal mode as temperature or mass changes. For a harmonic potential
the residual vanishes, giving the finite-bead energy, kinetic energy and heat capacity on every frame. The estimator
includes the free centre of mass when it is mobile. With `FixCom` it reports the internal result.

For a polar potential, keep the sampled walker's charge, spin multiplicity and external field on its returned
`Atoms` object. HMA checks these inputs by structure ID, together with the model's dispersion correction and
any head or embedding features. Version-1 results stored polar inputs for the whole batch. HMA can verify an
individual legacy walker when the batch shared those inputs, and checks its final mean bead energy against
the supplied model before analyzing the trajectory.

Heat capacity uses the variance of the mapped energy and the mean of `capacity_derivative`. The latter requires the
directional derivative of the physical forces. At each frame the model evaluates the original beads and two sets of
displaced beads. Vary `epsilon` to check the central finite difference, particularly with a single-precision model.
Choose equilibrated frames from a single crystal basin with consistent unwrapped sites. Diffusion, structural
transitions and strong anharmonicity degrade the reference and can increase the variance.
[Moustafa and Schultz (2024)](https://arxiv.org/abs/2408.11214)

In a four-atom fcc argon cell (5.3 Å, 20 K, four beads, fixed centre of mass), the shifted-force
Lennard-Jones model (`tests.support.mtk_helpers.FastLJ`, default parameters) gave the following one-cell energies.
The reference Hessian used central force differences of 0.001 Å. Six replicas ran 1,400 steps of 2 fs with
`PILE(tau=80)`, `init="free"`, seed 137, a frame every 15 steps and the first 1,000 fs discarded.

| Observable | Centroid virial (eV) | Harmonic mapping (eV) | Variance ratio, centroid virial / mapped |
| --- | ---: | ---: | ---: |
| Total energy | −0.12291 ± 0.00052 | −0.122994 ± 0.000033 | 205 |
| Kinetic energy | 0.01449 ± 0.00019 | 0.014111 ± 0.000032 | 31 |

The paired changes in the two means were −0.000081 ± 0.000505 eV and −0.000384 ± 0.000165 eV.
Errors combine the replicas' autocorrelation-adjusted standard errors.

A second run at the same state point used 12 new replicas, seed 1420, 4 ps per replica and a
1.2 ps equilibration. On the retained frames, the centroid-virial minus mapped energy was
0.082 ± 0.349 meV per cell for total energy and 0.155 ± 0.110 meV for kinetic energy.
The corresponding variance reductions were 207 and 40. The quoted error is the larger of
the between-replica and autocorrelation-based standard errors. Comparing the first and
second halves of production changed the paired total and kinetic differences by
1.106 ± 0.855 meV and 0.116 ± 0.312 meV, respectively.

For a four-bead anharmonic bond oscillator at 300 K, exact rejection sampling of its harmonic
ring-polymer distribution supplied 2,000 independent configurations of the quartic system.
Mapped minus centroid-virial energies were −0.184 ± 0.894 meV (total) and
0.330 ± 0.247 meV (kinetic), with variance reductions of 111 and 15. Both checks are
reproducible with `python -m pytest -q -s tests/pimd/test_pimd_hma.py`.

## Isotropic Gibbs free energy from a volume grid

Prepare a series of cells with the same shape, composition and phase. Relax the internal coordinates separately at
each volume and compute each cell's own Hessian and site energy. Supply references in increasing volume order.

```python
from turbomace.pimd.crystal import crystal_gibbs_free_energy, integrate_gibbs

g = crystal_gibbs_free_energy(references, model, beads=16, temperature=300, pressure=0.1,
                              run_dir="phase-I-volumes", reference_volume=1.0)
print(g.free_energy, g.error, g.mean_volume)  # eV, eV, Å³
other = integrate_gibbs(g.volumes, g.helmholtz, g.helmholtz_errors, 300, pressure=0.2)
```

Pressure is in GPa. The driver integrates $\exp[-(F(V)+pV)/(k_B T)]\,dV/V_0$ with the trapezoidal rule
between the smallest and largest supplied volumes. The reference measure $V_0$ is in Å³ and must be the same
when comparing phases. Each volume has independent quadrature walkers and checkpoints. `volume_weights` sums to
one and gives the sensitivities of the result to the tabulated energies. The propagated error includes the independent
sampling errors. Check that the integrand decays at both ends, extend the range and refine the grid to quantify
truncation and quadrature errors. Temperature must match the fixed-volume sampling. Pressure can be changed using
the same sampled grid. This isotropic treatment keeps the supercell shape fixed.

For a polymorph comparison, sample both volume grids using independent seeds and the same
model, temperature, pressure and reference measure. Supply the number of molecules in each cell.

```python
from turbomace.pimd.crystal import compare_crystal_phases

g_ii = crystal_gibbs_free_energy(references_ii, model, beads=16, temperature=300, pressure=0.1,
                                 run_dir="phase-II-volumes", reference_volume=1.0, seed=218)
change = compare_crystal_phases(g, g_ii, molecules_a=4, molecules_b=2)
print(change.delta_g, change.error)  # phase II minus phase I, eV per molecule
print(change.endpoint_density_ratios, change.coarsening_shifts)
```

The two rows of `endpoint_density_ratios` give each phase's Boltzmann density at the lower and
upper volume limits relative to its maximum on that grid. Extend the range if the density
is appreciable there. `coarsening_shifts` gives the change in each phase's Gibbs energy
per molecule when dropping alternate interior volumes while retaining both limits. Refine
the grid and compare again to establish quadrature convergence. The reported sampling error
combines the two independent phase errors after normalization. When cells contain different
numbers of molecules, finite-size and reference-measure terms per molecule can also differ.
Check convergence with supercell size.
