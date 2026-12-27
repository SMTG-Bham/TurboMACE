# Checking harmonic references for benzene I and II

For [#535](https://github.com/SMTG-Bham/TurboMACE/issues/535), MACE-MP-0b2
small with pairwise PBE D3(BJ) kept both starting space groups and gave
positive internal modes at the measured cells. MACE-OFF23 small changed
the symmetry of I and left an unstable mode in II. **Check each proposed
cell before starting thermodynamic integration.** These results establish
neither a phase ordering nor the accuracy of the potential for benzene.

## Cells and results

Use the public CIFs from [Katrusiak, Podsiadło and Budzianowski
(2010)](https://doi.org/10.1021/cg1002594). Both were measured near
295 K at **different pressures**. The table gives the input cell volume
and the lowest internal mode after fixed-cell relaxation. A trailing i
denotes an imaginary frequency. Energies are ℏω in meV.

| Phase | COD record | Molecules | Å³ | Measured GPa | OFF23 small | MP-0b2 small + D3 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| I | [4501702](https://www.crystallography.net/cod/4501702.html) | 4 | 484.7534 | 0.15 | 4.433, group 64 | 5.350, group 61 |
| II | [4501703](https://www.crystallography.net/cod/4501703.html) | 2 | 217.1138 | 0.91 | 7.705i, group 14 | 10.265, group 14 |

The input groups were 61 (Pbca) and 14 (P2₁/c). The assignments after
relaxation agreed at spglib tolerances 0.001, 0.01 and 0.1 Å. For MP-0b2
with D3 the final maximum force norms were 3.02 × 10⁻⁶ and 2.32 × 10⁻⁶
eV/Å. The corresponding static pressures were −0.509 and 0.662 GPa.
Those are model stresses at the relaxed sites, without thermal motion.

### Check the unstable mode in II

Project out the three translations in mass-weighted coordinates. Convert
the softest internal eigenvector back to Cartesian displacements and
scale it so the longest atomic displacement has unit norm. For OFF23
small the Hessian curvature along this vector was −0.766747 eV/Å².
Central differences of projected reference forces at ±0.001 Å gave
−0.766712 eV/Å². Either sign at 0.05 Å lowered the cell energy by
0.904 meV. Relaxing from either displacement gave group 2 (P−1) at
10.892 meV below the saddle per two-molecule cell. `HarmonicCrystal`
rejected the saddle. Do not replace the negative eigenvalue with its
absolute value.

## Reproduce the reference check

Use trusted local exports, one CPU thread, fp64 and exact radial weights.
This example takes the [MACE-MP-0b2 small checkpoint](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mp_0b2).
For [MACE-OFF23 small](https://github.com/ACEsuit/mace-off) change the
export and omit the dispersion correction. Use of the checkpoints is
subject to their respective licences.

```python
import numpy as np
from ase.io import read
from ase.optimize import BFGS
import turbomace as tm
from turbomace import units
from turbomace.ase import TurboMACECalculator
from turbomace.pimd.crystal import HarmonicCrystal
from turbomace.vibrations import Vibrations

model = tm.load("mp0b2-small.tmace", device="cpu", precision="fp64",
                radial="exact", num_threads=1,
                dispersion=tm.Dispersion(model="d3", method="pbe", atm=False))
for code in (4501702, 4501703):
    a = read(f"{code}.cif")
    a.calc = TurboMACECalculator(model)
    if not BFGS(a, logfile=None).run(fmax=1.e-5, steps=180):
        raise RuntimeError(f"failed to relax {code}")
    a.calc = None
    vib = Vibrations(model, delta=.003, nfree=4, max_batch=6).run(a)
    if vib.failed:
        raise RuntimeError(vib.error)
    ref = HarmonicCrystal.from_vibrations(vib)
    print(code, 1000 * units.hbar * np.sqrt(ref.omega2[3]))  # meV
```

The reference used MACE 0.3.16 in PyTorch 2.8.0 on CPU with the default
dtype set to float64 before loading any model. For MP-0b2 add the
independent simple-dftd3 1.7.0 PBE rational-damping result without ATM,
with real-space cutoffs of 60, 40 and 40 bohr for pairs, triples and
coordination. Compare the input, relaxed sites and both signs at
0.001, 0.003, 0.01, 0.02 and 0.05 Å along the softest mode. Each row
gives maximum absolute differences over both phases and all 24
configurations for that model.

| Model | Total energy (eV) | Force component (eV/Å) | Stress component (eV/Å³) |
| --- | ---: | ---: | ---: |
| OFF23 small | 1.46e-11 | 1.34e-14 | 5.83e-16 |
| MP-0b2 small + D3 | 1.71e-13 | 4.00e-14 | 1.54e-15 |

Checkpoint SHA-256 values in table order are
`165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f`
and `d5773bf9440e96d6eb8c598f84bd0e6369fcfa432f626a87f890e07da3c651c9`.

## Before comparing phases

A five-step restart check on each MP-0b2 + D3 reference used two beads,
one walker, one node per integral, 295 K, a 0.25 fs step and the COD
number as seed. With `discard=0` and both sampling and checkpoint
intervals set to two steps, the classical log ended at step 5 and both
estimates used steps 0, 2 and 4. Resuming reproduced the final beads,
total and error exactly. This checks the driver only.

At one common temperature and pressure, use a separate relaxed volume
grid for each phase. Check symmetry, forces, modes and localisation at
each volume. Refine the grid and extend its tails. Independently converge
bead count, the classical and mass quadratures, timestep, production
length, independent replicas and supercell size. Report statistical errors
and the sensitivity to each setting in energy per molecule. Include
appropriate basin multiplicities. For the two original cells use
`molecules_a=4` and `molecules_b=2` and scale these counts if replicating.
See the [crystal workflow](../../docs/guide/crystal-free-energy.md).

## Fixed-shape volume grids (27 December)

**A small tail does not guarantee a well-resolved integral.** At 295 K
and a trial pressure of 0.50 GPa both endpoints of phase II were below
0.01% of the peak density on the 2.5% grid. Halving the spacing still
changed its quantum harmonic estimate by 0.717 meV per molecule.

The following checks use MP-0b2 small with the pairwise PBE D3(BJ)
correction above. Relax each measured cell as before. For every other
volume, start afresh from that relaxed structure, multiply the lattice
and positions by the cube root of the volume ratio and relax the sites
again at fixed cell. All 98 structures kept their input groups at all
three tolerances. Maximum forces were below 1e-5 eV/Å. All internal
modes were positive in these cells.

| Phase | Volume relative to input | Finest spacing | Cells | Lowest ℏω (meV) | Volume at lowest ℏω |
| --- | ---: | ---: | ---: | ---: | ---: |
| I | 80–110% | 1.25% | 25 | 2.988 | 110% |
| II | 85–130% | 0.625% | 73 | 1.935 | 123.125% |

Use `Vibrations(model, delta=.003, nfree=4, max_batch=6, symmetry=True)`
with the default `symprec=1e-5` Å and no constraints. Including equilibrium,
the four-point stencil needed 73 force evaluations per volume instead of
577 for I and 289 for II. At each measured volume, compare with the full
stencil at the same relaxed positions. Maximum absolute Hessian differences
were 7.45e-8 and 1.44e-10 eV/Å². After removing translations, maximum
absolute differences in ℏω were 1.10e-10 and 2.70e-13 eV respectively.

### Grid sensitivity at 295 K and 0.50 GPa

For this diagnostic, replace the classical harmonic mode terms with
quantum harmonic ones. Keep the free translation of the entire cell.
For example, given `refs` in **increasing volume order** for one phase,
compute a harmonic integral with the following function.

```python
from turbomace.pimd.crystal import compare_crystal_phases, integrate_gibbs

def harmonic_grid(refs):
    kt = units.kB * 295.
    volumes, free = [], []
    for ref in refs:
        x = units.hbar * np.sqrt(ref.omega2[3:]) / kt
        excess = kt * np.sum(0.5 * x + np.log(-np.expm1(-x)) - np.log(x))
        volumes.append(ref.atoms.get_volume())
        free.append(ref.classical_free_energy(295.) + excess)
    return integrate_gibbs(volumes, free, np.zeros(len(free)), 295., 0.50)

grid = compare_crystal_phases(harmonic_grid(refs_I), harmonic_grid(refs_II),
                              molecules_a=4, molecules_b=2)
print(grid.endpoint_density_ratios)
print(np.multiply(grid.coarsening_shifts, 1000))  # meV per molecule
```

The zero errors here indicate deterministic inputs only. The density
ratios divide the endpoint density by the highest sampled density.
The shift is the result with every other point and both endpoints kept,
minus the original result, per molecule. All rows use the full ranges
above. Spacing is relative to the measured volume of the same phase.

| Phase | Spacing | Low end | High end | Shift (meV per molecule) |
| --- | ---: | ---: | ---: | ---: |
| I | 2.5% | 9.45e-9 | 2.72e-5 | +0.192 |
| I | 1.25% | 8.52e-9 | 2.45e-5 | +0.003 |
| II | 2.5% | 8.65e-8 | 8.11e-5 | −1.478 |
| II | 1.25% | 6.78e-8 | 6.36e-5 | +0.717 |
| II | 0.625% | 6.78e-8 | 6.36e-5 | −0.082 |

In II, watch the narrow peak near 111.25% volume, where the lowest
mode drops to 2.266 meV. Check that the structure stays localised
during sampling there. Repeat the tail check when changing pressure.
At 0.15 GPa the upper endpoints on the finest grids still have 0.49%
and 0.21% of the peak density. Neither the static checks nor the grid
shifts bound the error from anharmonicity, supercell size or constraining
the cell shape. The trial pressure serves only as a common control.

## Localisation near the soft mode of II

At a trial 0.50 GPa the quantum harmonic density peaks at 111.25% of the COD
volume, the classical one at 110.625%. A site check at 111.25% found two
ways back to the **same** crystal. In one case the atom labels were
unchanged. In the other, the six C and six H atoms of one molecule
occupied different reference sites. This is a static test. It gives no
transition rate or barrier.

At `d13aa3f1` on 27 December, use the four-point MP-0b2 small + D3(BJ)
references, fp64, exact radial evaluation and one CPU thread. Let
`V` contain the mass-weighted eigenvectors after removing the three
translations. At 295 K define a displacement matrix with one column per
mode, in Å. A unit change of any coordinate costs 0.5 kBT in the
classical harmonic approximation.

```python
kt = units.kB * 295.
B = (ref.modes[:, 3:] / ref.sqrt_mass[:, None]) * np.sqrt(kt / ref.omega2[3:])
q = ref.atoms.positions + (B @ z).reshape(-1, 3)
```

Start from zero on all coordinates except the softest. Use both signs
at 0.25, 0.50, 0.75 and 1.00, then also at 1.50 for the 111.25% cell.
For each start evaluate the displaced structure and use BFGS to relax
the other 68 coordinates at fixed cell and fixed soft coordinate. The
gradient in these units is `-B.T @ forces.ravel() / kt`. All transverse
components at convergence were below 5 × 10⁻⁶ in magnitude. Each pair
of signs gave energy differences within 2 × 10⁻⁸ kBT of each other.

The table shows the largest displacement after a unit move along the
softest coordinate and energy increases per two-molecule cell, before
and after transverse relaxation.

| COD volume | ℏω (meV) | Largest move (Å) | Initial (kBT) | Relaxed (kBT) |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 10.265 | 0.083 | 0.493 | 0.488 |
| 110.625% | 2.650 | 0.633 | 24.483 | 4.633 |
| 111.25% | 2.266 | 0.737 | 42.271 | 6.389 |
| 111.875% | 2.983 | 0.550 | 15.187 | 3.095 |

At 111.25%, release the soft coordinate from the relaxed points at
±1.00 and ±1.50 and minimise all internal coordinates. From ±1.00 the
largest labelled displacement ended below 4 × 10⁻⁶ Å. Both ±1.50 starts
ended with a largest labelled displacement of 2.506 Å. After matching
the sites of equal mass and element with `HarmonicCrystal.site_distances`,
the largest residual was below 1.6 × 10⁻⁶ Å. All four cell energies
returned to the reference within 2 × 10⁻¹¹ eV. The constrained
optimisations can reach different local minima. Interpolating their
energies would not give a continuous reaction path.

Across the four references, 34 displacements, 34 constrained relaxations
and four releases, the largest absolute differences from mace-torch
0.3.16 and simple-dftd3 1.7.0 were 8.53 × 10⁻¹⁴ eV per cell, 3.42 × 10⁻¹⁴
eV/Å in force and 9.32 × 10⁻¹⁶ eV/Å³ in stress. Use short runs on **both**
integration stages to check for persistent changes of site, repeat with
a shorter frame interval and inspect the structures before increasing
length or comparing the phases.

## Short trajectory checks in phase II

At `57b806d6`, I checked three nearby volumes using the same 24-atom
references and one CPU thread. For each cell, run

```python
result = crystal_free_energy(
    ref, model, beads=2, temperature=295., points=2, mass_points=2,
    replicas=1, steps=256, timestep=.5, discard=0., seed=4501703,
    sample_interval=1, save_classical_trajectory=True,
)
for walker in [*result.classical_results, *result.quantum.results]:
    sites = ref.site_distances(walker.trajectory)
```

Each path started at the reference centroid. The two classical coupling
nodes and two mass integration nodes were 0.211325 and 0.788675. The
same seed across volumes makes these **correlated** checks. Include all
frames, even the initial transient, to test the diagnostics.

The table lists the largest displacement of a labelled atom in each
stage, after removing centre-of-mass motion. The final column gives the
largest absolute projection of any centroid frame on the softest mode,
in the thermal widths defined above. For a displacement `d` the signed
projection is `B[:, 0] @ ref.hessian @ d.ravel() / kt`.

| COD volume | Harmonic period (fs) | Classical (Å) | Quantum (Å) | Largest projection |
| ---: | ---: | ---: | ---: | ---: |
| 110.625% | 1560 | 0.724 | 0.718 | 0.234 |
| 111.25% | 1825 | 0.732 | 0.725 | 0.199 |
| 111.875% | 1386 | 0.738 | 0.732 | 0.255 |

Repeat each volume in a fresh run directory with `sample_interval=4`
and `checkpoint_interval=125`. Interrupt immediately after the first
checkpoint of the classical stage, resume, then do the same in the
quantum stage. Across 780 shared frames the largest coordinate
difference from the uninterrupted runs was below 1.6 × 10⁻¹⁴ Å.
Sampling every fourth step missed up to 0.00050 Å of a walker's peak
displacement. No label changed in the 3,084 densely sampled frames
or the 780 coarser frames. An independent search over lattice images
and assignments of equal elements confirmed each match.

Even at the shortest harmonic period, 128 fs covers less than a tenth
of a cycle. These runs test trajectory output and recovery. Longer
independent pilots must check equilibration and site changes before
combining any free energies. The checks do not establish localisation,
a transition rate or a phase ordering.
