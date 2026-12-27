# Crystal free energies

Free energies decide which crystal phase is stable at a given temperature and pressure. This page computes anharmonic free energies, which go beyond the harmonic approximation of atoms vibrating on springs about their sites, and includes nuclear quantum effects. Use it to rank close polymorphs or for crystals of light atoms, when phonon free energies are not accurate enough. It applies to a localised crystal, where every atom stays near its own site.

## Helmholtz free energy at one volume

The Helmholtz free energy is the free energy at fixed volume. Start with a periodic supercell relaxed on the same potential, and calculate its full Cartesian Hessian (the matrix of second derivatives of the energy). The Hessian defines a harmonic reference. `crystal_free_energy` then integrates from that reference to the MACE potential with classical MD, and adds the nuclear quantum contribution with path-integral MD (PIMD).

```python
from ase.io import read
import turbomace as tm
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", device="cuda", radial="exact")
crystal = read("relaxed-supercell.extxyz")
vib = Vibrations(model).run(crystal)
if vib.failed:
    raise RuntimeError(vib.error)
reference = HarmonicCrystal.from_vibrations(vib)
result = crystal_free_energy(
    reference, model, beads=16, temperature=300, points=4, mass_points=6,
    replicas=2, run_dir="phase-I", checkpoint_interval=1000,
)
print(result.free_energy, result.error)  # eV per supercell
```

`radial="exact"` in fp64 gives the most accurate Hessian. The supercell must be fully periodic with at least two atoms. Its Hessian must have three translational zero modes and no unstable (imaginary) modes. The dense Hessian needs memory proportional to the square of the atom count.

For a symmetric cell with every atom free, [`Vibrations(model, symmetry=True)`](vibrations.md#all-atom-vibrations-of-one-crystal-cell) can reduce the number of force evaluations for either finite-difference stencil. Check the softest modes against all displacements before reusing the setting across a volume grid.

`beads` is the number of ring-polymer beads, the imaginary-time copies of each atom in the quantum stage. `points` and `mass_points` are the Gauss–Legendre quadrature orders of the two integrations. `replicas` sets the independent walkers at each quadrature point. Each walker runs 20000 steps of 0.5 fs by default, and the first 1000 fs are discarded (`steps`, `timestep` and `discard`, in fs). Temperature is in K.

Both integrations use multiples of `sample_interval` steps at or after `discard`. A final step between samples appears in the classical log and is excluded from the estimate. Keep the default PILE-L thermostat or supply a canonical sampler. Both crystal drivers reject PIGLET before creating a checkpoint because the mass integration requires a canonical distribution.

The result also holds the parts of the total: `harmonic`, `anharmonic` and `quantum.delta_f`, all in eV per supercell. `error` combines the sampling errors of the two integrations. Check bead count, quadrature, timestep and supercell size separately. Reuse a run directory to resume the same calculation. Use a separate directory for each phase and convergence setting. Each result describes one labelled basin, so include relevant degeneracies when comparing phases. For the method, see [Crystal free-energy method](https://pmc.ncbi.nlm.nih.gov/articles/PMC8832981/).

Before sampling, check whether the relaxed structure still belongs to the intended phase. The [benzene I and II reference checks](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/benzene-references-2026-12-26.md) show how a change of potential can alter the space group or produce an unstable mode even at a small residual force.

## Isotropic Gibbs free energy from a volume grid

The Gibbs free energy adds the pressure–volume term and lets the volume fluctuate. `crystal_gibbs_free_energy` runs the fixed-volume calculation at each volume of a grid and integrates over volume. Scale one cell isotropically to each volume, then relax the internal coordinates at fixed cell. Here `volume-grid.extxyz` contains the relaxed cells in increasing volume order, all with the same atoms in the same order. This continues the first example.

```python
from turbomace.pimd.crystal import crystal_gibbs_free_energy

cells = read("volume-grid.extxyz", index=":")
spectra = Vibrations(model).run(cells)
if any(vib.failed for vib in spectra):
    raise RuntimeError("A volume-grid vibration calculation failed")
references = [HarmonicCrystal.from_vibrations(vib) for vib in spectra]
gibbs = crystal_gibbs_free_energy(
    references, model, beads=16, temperature=300, pressure=0.1,
    run_dir="phase-I-volumes", reference_volume=1.0,
)
print(gibbs.free_energy, gibbs.mean_volume)  # eV per supercell, Å³
```

Pressure is in GPa and the reference volume is in Å³. Use the same reference volume for all phases. Other keyword arguments, such as `points` or `steps`, pass to each fixed-volume calculation. Extend both ends of the volume grid until their weights (`gibbs.volume_weights`) are negligible, and refine the spacing to check integration error.

To compare two phases at the same temperature and pressure, pass both results to `compare_crystal_phases(gibbs_a, gibbs_b, molecules_a=..., molecules_b=...)` from `turbomace.pimd.crystal`. It returns `delta_g` (B minus A) and `error` in eV per molecule, with diagnostics for the volume grids. If you already have Helmholtz free energies on a grid, `integrate_gibbs` performs the volume integration alone. See the [analysis API](../reference/modules/pimd-analysis.rst).

## Mapped energy and heat capacity

Harmonically mapped averaging (HMA) subtracts the known harmonic motion from each sample. For a crystal, its energy and heat-capacity averages then converge with fewer samples than direct averages. Reuse the harmonic reference from the first example with a fixed-cell PIMD run. Values are per supercell, in eV for energy and eV/K for heat capacity.

```python
from turbomace.pimd import pimd
from turbomace.pimd.hma import HMA

run = pimd(
    crystal, model, beads=16, temperature=300, steps=5000,
    trajectory_interval=20, hma=HMA(reference, discard=500.0),
)
print(run.hma.energy_hma.mean(), run.hma.heat_capacity_hma)
```

`discard=500.0` omits the first 500 fs. `run.hma` also holds the mapped kinetic energy, `kinetic_hma`. The heat capacity uses a finite-difference step, `HMA(..., epsilon=1e-3)`. Check its convergence at the model's precision. The run must be unbiased, at fixed cell and with a PILE thermostat (the default).

For classical MD, pass `hma=turbomace.md.HMA(crystal)` to `MD` with a fixed-cell `NVT` ensemble. Use the relaxed structure as the reference. The log then gains `energy_hma` (eV) and `pressure_hma` (GPa). See [Molecular dynamics](md.md).

In both cases, the reference sites must remain meaningful throughout sampling. Diffusion, melting or a phase transition breaks that assumption.

## Variational free energy with SSCHA

The stochastic self-consistent harmonic approximation (SSCHA) finds the harmonic crystal that best describes the quantum, anharmonic crystal at temperature T. It samples random supercell configurations instead of running MD. It returns a variational free energy, which is an upper bound on the true value apart from sampling error, and temperature-dependent auxiliary phonons. It is approximate, because it treats the atomic distribution as a Gaussian. This continues the first example.

```python
from turbomace.sscha import sscha

result = sscha(reference, model, temperature=300, population=128, iterations=20,
               average=True, run_dir="phase-I-sscha")
if not result.converged:
    raise RuntimeError("SSCHA did not converge")
print(result.free_energy, result.error)  # eV per supercell
auxiliary = result.auxiliary  # a HarmonicCrystal with the self-consistent force constants
```

With `average=True`, each population contains opposite displacements in pairs. Use an even size of at least four. A run of 20 iterations with 128 configurations evaluates 20 fresh populations and one final population, or 2,688 configurations, unless the starting crystal is already stationary to roundoff. The trial averages the undamped proposals from iterations 11–20. All ten of those populations and the final one contribute to the reported free energy and stress, weighted by the ratio of the final Gaussian density to the mixture density. The error estimates combine the two members of each pair before measuring scatter.

Check `result.pooled_samples` against the 1,408 configurations used in that estimate. A low effective count indicates little overlap. The convergence check allows two standard errors of the averaged proposals above each tolerance. Inspect `result.centroid_error` (Å) and `result.curvature_error` (relative) to see how well the update is resolved. Repeat with another seed and a fresh directory to check the remaining scatter of the fitted crystal. Increase the population if the noise is too large.

The default `average=False` can save model evaluations by reusing a population while it overlaps the current trial. Its error estimate uses only a fresh final population. Use a separate `run_dir` for each mode.

`population` is the number of configurations per iteration. `temperature=0` gives the quantum ground state. `symprec` (Å) enforces the starting space group. `stress=True` also returns the stress. `relax_sscha_volume` finds the volume at a target pressure at fixed cell shape, and `relax_sscha_cell` relaxes all six cell strains. Both are in `turbomace.sscha`, with pressures in GPa. See the [SSCHA API](../reference/modules/sscha.rst).
