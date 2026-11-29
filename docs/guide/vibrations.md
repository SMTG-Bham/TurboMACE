# Vibrations, phonons and thermochemistry

`Vibrations(model, ...).run(structures)` calculates molecular and selected-atom vibrations;
`Phonons(model, ...).run(structures)` calculates periodic phonons. TurboMACE evaluates the displaced
structures in native batches. ASE assembles and analyses the Hessian or force constants, so its mode,
band, DOS and thermochemistry tools use the same numerical conventions.

Install ASE and PyTorch (`pip install ".[ase]" torch`). As with {doc}`relax` and {doc}`md`, the constructor
holds read-only settings and the model, and each `run()` creates independent results. Model paths load
lazily once. Calls sharing a native model must execute sequentially.

## Molecular vibrations

Start from an equilibrium geometry: the calculation does not relax its input. This example assumes
`water-relaxed.xyz` contains a water molecule relaxed with the same model.

`Vibrations` accepts a native HIP model loaded with `device="hip"` or `device="hip:N"`,
using `precision="fp64"` or `"fp32"` and spline or exact radial evaluation. Geometry, neighbour
construction and ASE analysis remain on the host; the HIP engine evaluates energies and forces
on the AMD GPU. A CPU-only PyTorch build is sufficient for this host workflow. MI210 checks of a
synthetic constrained-water model pass for Hessians, squared frequencies, modes, rebatching and
saved-force restart in all four precision/radial modes. Trained-model displacement convergence and
Radeon execution remain separate qualification. This support does not enable HIP MD or relaxation.

```python
import turbomace as tm
from ase.io import read
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", device="cpu", precision="fp64")
water = read("water-relaxed.xyz")

calculation = Vibrations(model, delta=0.01, nfree=2, max_batch=16)
result = calculation.run(water)
if result.failed:
    raise RuntimeError(result.error)

print(result.get_energies())       # eV, complex for imaginary modes
print(result.get_frequencies())   # cm^-1
modes = result.get_modes()
ase_data = result.to_ase()        # ase.vibrations.VibrationsData
```

The two-point stencil displaces each active atom by `+delta` and `-delta` in each Cartesian
direction. `nfree=4` also uses `+2*delta` and `-2*delta`. Energies and modes retain isotope masses
from the input. The complete spectrum includes translational, rotational and imaginary modes;
TurboMACE does not remove or replace them automatically.

Use `indices` to vibrate selected atoms while holding their environment fixed:

```python
# slab is already relaxed; atoms 24 and 25 are the adsorbate in this example.
adsorbate = Vibrations(model).run(slab, indices=[24, 25])
```

With no explicit `indices`, atoms fixed by ASE `FixAtoms` constraints are excluded. `FixCartesian`,
`FixedPlane` and `FixedLine` keep part of an atom free (#431): it is displaced only along its free directions (the
unfixed axes, two directions in the plane, or the line; several constraints on one atom intersect), and it
contributes one mode per free direction. The modes are those of the Hessian in the free directions, mass
weighted per atom; `get_modes()` gives them in Cartesian coordinates, moving each atom only along its free
directions. ASE's `VibrationsData` has no notion of partial constraints, so `to_ase()` returns the Hessian in
Cartesian coordinates with one extra zero-energy mode per constrained direction. Other constraints (bond lengths,
internal coordinates, springs) are rejected. A periodic input is also accepted for vibrations; that calculates the
finite cell's modes, rather than a wavevector-dependent phonon spectrum.

## Periodic phonons

Supply a relaxed input cell with periodicity in all three directions and an explicit positive
supercell repeat. Diagonal repeats only, and no constraints: phonons are the periodic crystal's modes, with every
atom free (as in ASE's `Phonons`).

`Phonons` also accepts a native HIP model through host batches, with both feature precisions and
radial modes. ASE performs the force-constant assembly, acoustic correction, bands and DOS analysis
on the host. MI210 checks of a synthetic carbon cell pass for force constants, bands, DOS normalization,
acoustic correction, rebatching and restart in all four precision/radial modes. The same cell, constraint
and embedding restrictions apply as on the other backends; Radeon execution remains unqualified.

```python
from ase.io import read
from turbomace.phonons import Phonons

crystal = read("crystal-relaxed.extxyz")
calculation = Phonons(model, supercell=(3, 3, 3), delta=0.01, max_batch=8)
result = calculation.run(crystal)
if result.failed:
    raise RuntimeError(result.error)

path = crystal.cell.bandpath(npoints=100)
bands = result.get_band_structure(path)   # ASE BandStructure
raw_dos = result.get_dos(kpts=(12, 12, 12))  # ASE RawDOSData
force_constants = result.get_force_constants()
```

Each input-cell atom is displaced along the six signed Cartesian directions in one reference cell
of the supercell. For a two-atom input and a `(3, 3, 3)` repeat, this requires 12 displaced
54-atom geometries plus the equilibrium supercell. The original input cell's energy is evaluated
separately and returned as `result.energy`.

ASE reads the saved forces, applies the requested corrections and performs the phonon analysis.
Defaults are `method="Frederiksen"`, `symmetrize=3` and `acoustic=True`, matching ASE's force correction,
symmetrization iterations and acoustic sum-rule correction. `band_structure(qpoints, modes=False)`
also accepts fractional reciprocal coordinates directly. Imaginary phonons retain ASE's signed
negative energy convention. New band paths and DOS meshes use the stored analysis without more
model evaluations.

`get_dos()` normalizes the total DOS weights to `3 * len(crystal)` across supported ASE versions.
On versions supporting `indices`, projected DOS uses that same total-mode normalization; a selected
subset is not renormalized to the full mode count. ASE 3.23 accepts `indices` but ignores the selection,
so requesting projected DOS there raises `NotImplementedError` rather than returning the total DOS.

`use_mean_minimum_images=False` is the default to keep the same image convention across supported ASE
versions, including ASE 3.23. On an ASE version that provides the option, set
`use_mean_minimum_images=True` to average phase factors over equivalent shortest images. This is useful
for interpolation away from the supercell's commensurate wavevectors; use matching settings in reference
comparisons. Requesting it on an older ASE version raises `NotImplementedError` before force evaluation.

This workflow does not use Phonopy or space-group reduction. Non-diagonal supercells,
domain decomposition and automatic structure relaxation are not included.
Both calculation classes take a `MultiGPU` model: each batch of displaced structures is split over its devices,
with `max_atoms` per device (#431). Under several ASE MPI ranks (`ase.parallel.world`), rank `r` evaluates
displacements `r, r + size, ...` and every rank gathers all the forces, so each returns the full result;
`checkpoint_dir` is not supported then, as every rank would write the same store.

Molecular vibrations preserve supported graph-level charge/spin inputs. A phonon supercell of N cells carries an
extensive total charge, N q, and the spin multiplicity of every cell's unpaired spins aligned, N (M - 1) + 1, for
the joint embedding and for D4 (#431); a neutral, closed-shell cell (q = 0, M = 1) is unchanged. Per-atom model
embeddings are not supported by this ASE-input workflow.

### Directional Γ limit and LO–TO splitting

For a neutral 3D insulator, `gamma_limit` adds the macroscopic electric-field contribution to
the analytic Γ dynamical matrix. Start with short-range force constants or force constants
whose Γ sum represents the short-circuit (zero macroscopic field) limit. Applying the correction
to a Γ matrix that already includes this directional contribution counts it twice.

```python
# becs and epsilon_inf describe the same equilibrium crystal, in its Cartesian frame.
q_cart = [1.0, 0.0, 0.0]
energies, modes = result.gamma_limit(q_cart, becs=becs, dielectric=epsilon_inf, modes=True)
# A direction given by fractional reciprocal coordinates [h, k, l]:
q_cart = [1, 1, 0] @ crystal.cell.reciprocal()
energies_110 = result.gamma_limit(q_cart, becs=becs, dielectric=epsilon_inf)
```

Supply `becs[i, a, b]` in elementary charges, with electric-field axis `a`, displacement axis `b`
and the input cell's atom order. The components must each sum to zero over atoms within
$10^{-5}$ e so a uniform translation carries no effective charge. Supply a symmetric positive-definite,
dimensionless clamped-ion *relative permittivity* $\epsilon_\infty$. A cell polarisability in
e Å²/V requires conversion to relative permittivity. For a thermodynamically consistent clamped-ion
response in these units, $\epsilon_\infty = I + (4\pi C/\Omega)\alpha$, where
$C=e^2/(4\pi\epsilon_0)\simeq14.3996$ eV Å and $\Omega$ is the input-cell volume in Å³.
The field and dipole derivative conventions for PolarMACE are described in {doc}`polar`.

At Γ all the real-space force-constant blocks add with unit phase. The calculation takes the
symmetric part of this sum and adds $4\pi C\,v v^T/(\Omega\,q^T\epsilon_\infty q)$ before
mass weighting, where $v_{ib}=\sum_a q_a Z^*_{iab}$. Changing the length or sign of the
Cartesian direction gives the same spectrum. Energies are in eV, with negative values for
unstable modes. The optional Cartesian displacements obey $\sum_i m_i |u_i|^2=1$.
Each call computes a single directional Γ limit. Band and DOS calculations continue to use the
stored force constants at their requested wavevectors. [Gonze and Lee (1997)](https://doi.org/10.1103/PhysRevB.55.10355)

## ASE thermochemistry

The result supplies spectra and the static potential energy; ASE calculates the thermodynamic
quantities. Supply the molecular geometry, symmetry number and spin appropriate to the system.
For the relaxed water result above:

```python
from ase.thermochemistry import IdealGasThermo

vib = Vibrations(model).run(water)
if vib.failed:
    raise RuntimeError(vib.error)

thermo = IdealGasThermo(
    vib_energies=vib.get_energies(),
    potentialenergy=vib.energy,
    atoms=vib.atoms,
    geometry="nonlinear",
    symmetrynumber=2,
    spin=0,
)
gibbs = thermo.get_gibbs_energy(temperature=298.15, pressure=101325)
```

For selected adsorbate vibrations, the harmonic approximation uses those modes directly:

```python
from ase.thermochemistry import HarmonicThermo

if adsorbate.failed:
    raise RuntimeError(adsorbate.error)
thermo = HarmonicThermo(
    vib_energies=adsorbate.get_energies(),
    potentialenergy=adsorbate.energy,
)
helmholtz = thermo.get_helmholtz_energy(temperature=298.15)
```

`adsorbate.energy` is the energy of the entire input slab and adsorbate. Form adsorption or reaction
energies using separately calculated references; selecting atoms does not change the potential-energy
reference.

For a stable crystal, sample the DOS and pass it to `CrystalThermo`:

```python
import numpy as np
from ase.thermochemistry import CrystalThermo

ph = Phonons(model, supercell=(3, 3, 3)).run(crystal)
if ph.failed:
    raise RuntimeError(ph.error)
raw_dos = ph.get_dos(kpts=(12, 12, 12))
if np.any(raw_dos.get_energies() < 0):
    raise ValueError("Inspect the imaginary phonons before using CrystalThermo")

dos = raw_dos.sample_grid(npts=2000, width=0.001, xmin=0.0)
thermo = CrystalThermo(
    phonon_energies=dos.get_energies(),
    phonon_DOS=dos.get_weights(),
    potentialenergy=ph.energy,
)
helmholtz = thermo.get_helmholtz_energy(temperature=298.15)
```

DOS energies are in eV; its integrated weight must approach `3 * len(crystal)` for this input cell.
The static energy must refer to that same cell. With no `formula_units`, ASE reports quantities per
input cell; specify the number of formula units in that cell to obtain quantities per formula unit.
The mesh, broadening width and sampling grid above are examples, not convergence criteria. Check
the DOS integral and thermodynamic quantities as these settings change. Do not hide unstable modes
by simply restricting the sampled energy range.

See ASE's [vibration documentation](https://ase.gitlab.io/ase/ase/vibrations/modes.html),
[phonon documentation](https://ase.gitlab.io/ase/ase/phonons.html) and
[thermochemistry documentation](https://ase.gitlab.io/ase/ase/thermochemistry/thermochemistry.html)
for its analysis conventions and thermodynamic assumptions.

## Batching, results and restart

`max_batch` caps the number of displaced structures submitted together, and `max_atoms` sets their
combined atom target; a geometry larger than that target runs alone. Both are positive integers or
`None`; use `max_batch=1` for serial force
submissions. There is no separate `skin` setting: the native `compute` path manages its neighbour
lists. Batching changes scheduling, not the displacement stencil or ASE analysis.

With `max_atoms=None`, HIP queries free memory through its native runtime to choose a conservative
initial atom target. The current heuristic reserves 20% of the free memory, uses four times the CUDA
per-atom estimate and caps the target at 131072 atoms; it is not a measured AMD working-set model.
An explicit `max_atoms` overrides that estimate. Typed HIP allocation failures release reusable
engine workspace and retry smaller batches without using PyTorch's CUDA allocator. Other runtime
errors propagate. A displaced geometry that still cannot fit alone fails its input calculation;
other inputs continue. The constraint and embedding restrictions above also apply to HIP.

Native batches first save the forces. ASE then reads copies directly through a read-only cache
adapter and performs its usual numerical analysis, without another displacement traversal or
temporary ASE JSON files. A bounded 64 MiB host cache retains recently used records, with larger
runs spilling to temporary disk storage. Persistent checkpoints always write completed records to
disk. Results retain the assembled analysis, independently of the raw force store and temporary
files. Speedup over ASE remains workload-dependent and must be measured with matching force settings.

A single `ase.Atoms` gives one result; an iterable gives a list in input order. Inputs are not
modified. Each result has `atoms`, `energy` (eV), `failed` and `error`. A non-finite force or energy,
or a displacement that cannot fit by itself, fails the corresponding input: no partial spectrum is
returned as successful. Invalid configuration and unsupported inputs raise errors.

```python
results, stats = calculation.run(structures, return_stats=True)
print(stats.batches, stats.evaluations, stats.wall)

# Explicit checkpoints retain completed force evaluations for a later invocation.
results = calculation.run(structures, checkpoint_dir="phonon-checkpoint")
```

`stats.batches` counts native `compute` submissions, and `stats.evaluations` counts the geometries
submitted to them, including retried submissions. These are not counts of GPU kernels or of the
engine's internal subdivisions and retries. `stats.wall` measures time in native force submissions.
`max_batch` always refers to displaced structures,
not the number of original inputs.

Checkpoints record model identity, input geometries and calculation settings alongside completed
forces. Restart requires compatible provenance; an incompatible checkpoint is rejected rather than
silently reused. The read-only adapter exposes those records to ASE's numerical readers; checkpoint
files do not depend on ASE's on-disk cache format. Batch limits may change between invocations;
physical settings, masses, active atoms and the
ASE version must match. Native model weights, load settings, live TF32 state, and backend/dispersion
configuration are fingerprinted;
custom models need a `checkpoint_fingerprint()` method returning a stable JSON-compatible identity to
use persistent checkpoints. Without `checkpoint_dir`, each run starts independently.
HIP checkpoints also fingerprint the loaded HIP extension's build metadata, so a native rebuild
requires a new checkpoint directory.

Persistent checkpoints require radial settings to remain as loaded. Directly calling
`model.engine.set_options()` is unsupported for checkpointed calculations: the native engine does not
expose those active settings for fingerprinting. To change radial mode or tolerance, load a new model
with the requested settings and use a new checkpoint directory.

## Choosing numerical settings

Converge the displacement size against the spectrum and the quantity of interest. A small `delta`
reduces finite-difference truncation error but amplifies force noise; four-point molecular differences
do not remove that noise. Check the phonon supercell and DOS mesh independently.

The loaded model retains its precision and radial settings. Force-accuracy tolerances do not establish
Hessian accuracy: the default splines are not twice continuously differentiable. Compare selected
calculations against fp64 `radial="exact"` on CPU or CUDA and sweep `delta` before using fine frequency
differences or soft modes. Metal uses fp32 (its `radial="exact"` is float32 too). See {doc}`../accuracy`.

From the source checkout, compare a trained checkpoint's native displacement batches and serial ASE
phonons on the same relaxed crystal. Both use Frederiksen forces, three symmetrizations and the
acoustic sum rule. The fp64 exact-radial reference defaults to CPU. Set `--reference-device cuda`
to calculate it on CUDA.

```sh
python -m bench.phonon_sweep --model model.tmace --structure relaxed.extxyz --supercell 2 2 2 \
    --delta 0.02 0.01 0.005 0.002 --device cpu --precision fp32 --samples 3 --out phonon-sweep.json
```

The report gives maximum and RMS differences in the corrected force constants (eV/Å²)
and signed squared band energies (eV²) at three recorded q-points. The same-displacement
comparison isolates changes in the force evaluation. Comparing all rows to the smallest fp64
exact displacement also reveals finite-difference drift within the reference itself. Converge
that reference before using it to set a tolerance. The sampled radial table error and backend
notices are included for each series.

Each frontend runs in its own process. Wall times include force evaluation, cache I/O,
force-constant assembly and band analysis. The first displacement includes first-use costs.
The report records the worker's peak host RSS across all displacements and the CUDA PyTorch
allocator peak where applicable. Total device-memory peaks require a separate measurement.

### Trained-checkpoint CPU displacement sweep

Two small crystals were relaxed with their respective fp64 exact models. Diamond Si used MACE-MP-0
small and a 2 × 2 × 2 primitive supercell (16 atoms). Cubic CO₂ used MACE-OFF23 small and one
12-atom primitive cell, which resolves only Γ. Si's lattice constant and CO₂'s lattice constant
and oxygen coordinate were varied within their crystal symmetries until the pressure and atomic
forces vanished. After writing and reading the inputs below, the maximum atomic force was
8.1 × 10⁻⁹ eV/Å for Si and 7.7 × 10⁻⁷ eV/Å for CO₂. The maximum absolute stress component
was below 3.3 × 10⁻⁹ eV/Å³ for both.

Each table entry is a maximum absolute force-constant difference in eV/Å². **fp32 error** compares
native fp32 spline with native fp64 exact at the same displacement. **fp64 drift** compares native
fp64 exact with its 0.00005 Å result. Halving that reference step again changed the force constants
by at most 2.93 × 10⁻⁸ eV/Å² for Si and 3.08 × 10⁻⁷ eV/Å² for CO₂.

| Displacement (Å) | Si fp32 error | Si fp64 drift | CO₂ fp32 error | CO₂ fp64 drift |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 2.48e-5 | 6.21e-3 | 8.03e-5 | 6.58e-2 |
| 0.01 | 9.68e-5 | 1.56e-3 | — | — |
| 0.005 | 9.01e-5 | 3.89e-4 | 3.27e-4 | 4.10e-3 |
| 0.002 | 1.95e-4 | 6.22e-5 | 1.00e-3 | 6.56e-4 |
| 0.001 | 3.84e-4 | 1.55e-5 | — | — |
| 0.0002 | 2.49e-3 | 5.84e-7 | 6.68e-3 | 6.15e-6 |
| 0.00005 | 6.20e-3 | 0 | 4.97e-2 | 0 |

Across the sampled steps, fp32 spline came closest to the finest fp64 force constants at 0.002 Å
for both crystals. At 0.002 and 0.00005 Å, the maximum same-step errors in signed squared band
energies were 7.46e-8 and 1.56e-6 eV² for Si, and 5.47e-7 and 3.02e-5 eV² for CO₂. At the smallest
Si step, switching to fp32 exact gave a force-constant error of 1.01e-2 eV/Å², while fp64 spline
gave 4.60e-5 eV/Å². The small-step error therefore persists with fp32 even when the radial network
is evaluated directly. The sampled fp32 table errors were 9.22e-8 for MP-0 and 1.10e-7 for OFF23.
OFF23 reported coefficient rounding above the requested 1e-7 tolerance and continued using its spline.
These finite-cell checks leave supercell convergence to separate measurements; the Metal floor follows.

Native and serial ASE fp32 spline gave identical corrected force constants and signed squared band
energies at every sampled step. On one i7-14700KF thread with ASE 3.29.0, the median wall times
after the first run were 20.6 ms native and 19.7 ms ASE for Si, and 40.9 ms native and 48.5 ms ASE
for CO₂ (two runs per displacement). Process peak RSS was 366 and 386 MiB for Si, and 298 and
323 MiB for CO₂, in the same frontend order.

To reproduce the inputs with ASE, export `2023-12-10-mace-128-L0_energy_epoch-249.model` and
`MACE-OFF23_small.model` as `mp0s.tmace` and `off23s.tmace`. The source checkpoint SHA-256
prefixes are `2ddb079cee0e131e` and `165cce4cfec5a34b`, respectively.

```python
from ase.build import bulk
from ase.io import write
from ase.spacegroup import crystal

write("Si.xyz", bulk("Si", "diamond", a=5.464663757524269))
a, u = 5.878499863956378, 0.11446243473689471
write("CO2.xyz", crystal(["C", "O"], [(0, 0, 0), (u, u, u)], spacegroup=205,
                         cellpar=[a, a, a, 90, 90, 90]))
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bench.phonon_sweep --model mp0s.tmace --structure Si.xyz --supercell 2 2 2 \
    --delta .02 .01 .005 .002 .001 .0002 .00005 --max-batch 4 --samples 2 --out Si.json
python -m bench.phonon_sweep --model off23s.tmace --structure CO2.xyz --supercell 1 1 1 \
    --delta .02 .005 .002 .0002 .00005 --max-batch 4 --samples 2 --out CO2.json
```

### Metal displacement sweep

The same Si input and MP-0 small export were run on an M1 Max (macOS 27.2) with `--device metal`.
The fp64 exact reference still ran on the CPU. Metal evaluates in fp32, and its
`radial="exact"` is fp32 as well. The sampled stored-table error was 9.22e-8, as on the CPU, so the
fp32 table rounding floor (E16) does not depend on the backend. Each entry is the maximum absolute
force-constant difference in eV/Å² from native fp64 exact at the same displacement.

| Displacement (Å) | Metal fp32 spline | Metal fp32 exact | CPU fp32 spline (above) |
| ---: | ---: | ---: | ---: |
| 0.02 | 1.97e-5 | 4.58e-5 | 2.48e-5 |
| 0.01 | 8.86e-5 | 3.75e-5 | 9.68e-5 |
| 0.005 | 1.01e-4 | 3.87e-4 | 9.01e-5 |
| 0.002 | 2.11e-4 | 2.82e-4 | 1.95e-4 |
| 0.001 | 3.42e-4 | 9.93e-4 | 3.84e-4 |
| 0.0002 | 2.79e-3 | 5.08e-3 | 2.49e-3 |
| 0.00005 | 5.29e-3 | 2.20e-2 | 6.20e-3 |

Metal fp32 spline follows the CPU fp32 floor at every step. It also came closest to the finest fp64 force constants at
0.002 Å (2.10e-4 eV/Å² against the 0.00005 Å reference), as the CPU did. The maximum same-step error in signed squared
band energies was 7.47e-8 eV² at 0.002 Å and 2.19e-6 eV² at 0.00005 Å. Without splines, Metal's fp32 exact radial
is no better at small steps (2.20e-2 at 0.00005 Å; the CPU in fp32 exact gave 1.01e-2). Native and serial ASE gave
identical corrected force constants and band energies at every step. With two samples per step, the second-sample wall
times were 19-41 ms native and 52-92 ms ASE for this 16-atom supercell, which is dispatch bound on the GPU. Process
peak RSS was 586 MiB native and 610 MiB ASE. Reports:
`bench/baselines/phonon-sweep-metal-2026-11-28/`.

```sh
python -m bench.phonon_sweep --model mp0s.tmace --structure Si.xyz --supercell 2 2 2 \
    --delta .02 .01 .005 .002 .001 .0002 .00005 --max-batch 4 --samples 2 \
    --device metal --precision fp32 --radial spline --out Si-metal-spline.json
```

### CUDA displacement sweep

The same inputs ran on an A100-PCIE-40GB (ASU Phoenix, CUDA 12.6 build for sm_80) with `--device cuda`. The model
and structure files had the SHA-256 recorded in the Metal reports. The fp64 exact reference ran on the CPU, an AMD
EPYC 7502 with the `v3` module. As a control, its drift column reproduced the CPU table above at every step. The
sampled stored-table error was 9.22e-8 in fp32 (9.18e-8 in fp64). Each entry is the maximum absolute force-constant
difference in eV/Å² from native fp64 exact at the same displacement.

| Displacement (Å) | CUDA fp32 spline | CUDA fp32 exact | CUDA fp64 spline | CPU fp32 spline (above) |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 2.64e-5 | 6.21e-5 | 6.02e-6 | 2.48e-5 |
| 0.01 | 4.90e-5 | 6.17e-5 | 4.67e-5 | 9.68e-5 |
| 0.005 | 9.39e-5 | 1.84e-4 | 7.44e-5 | 9.01e-5 |
| 0.002 | 1.44e-4 | 1.61e-4 | 7.60e-5 | 1.95e-4 |
| 0.001 | 2.59e-4 | 3.52e-4 | 5.49e-5 | 3.84e-4 |
| 0.0002 | 1.18e-3 | 4.76e-3 | 4.63e-5 | 2.49e-3 |
| 0.00005 | 4.48e-3 | 5.22e-3 | 4.60e-5 | 6.20e-3 |

CUDA fp32 spline follows the same fp32 floor as the CPU and Metal. It came closest to the finest fp64 force constants
at 0.002 Å (1.06e-4 eV/Å² against the 0.00005 Å reference), as they did. The maximum same-step error in signed squared
band energies was 6.55e-8 eV² at 0.002 Å and 1.29e-6 eV² at 0.00005 Å. CUDA fp64 spline stays at the spline floor
(4.60e-5 eV/Å² at the smallest step, as the CPU's fp64 spline). Unlike the CPU and Metal, native and serial ASE
fp32 force constants on CUDA are not identical. Each is within the same floor, for example 2.64e-5 and 2.42e-5 at
0.02 Å, and 4.48e-3 and 4.56e-3 at 0.00005 Å. The likely reason is that native batches four displaced cells per
call and ASE evaluates one, so the GPU sums in another order. In fp64 they agree to the digits shown. The
second-sample wall times were 9-16 ms native and 18-24 ms ASE for this 16-atom supercell. They are indicative only,
because the host was shared with other jobs. Reports: `bench/baselines/phonon-sweep-a100-2026-11-28/`.

## Auxiliary phonons with SSCHA

For a localized crystal, the stochastic self-consistent harmonic approximation optimizes a quantum Gaussian trial
density at fixed cell. Supply an all-atom harmonic reference with three free translations and stable internal modes.
At `temperature=0` the trial samples the harmonic ground-state position distribution. Its internal modes
contribute their zero-point energies and the free centre of mass contributes zero energy and pressure.

```python
from turbomace import Vibrations
from turbomace.pimd.crystal import HarmonicCrystal
from turbomace.sscha import sscha
from turbomace import units

ref = HarmonicCrystal.from_vibrations(Vibrations(model).run(relaxed_supercell))
r = sscha(ref, model, temperature=300, population=256, iterations=20,
          seed=2026, run_dir="sscha-phase-I")
print(r.converged, r.centroid_residual, r.curvature_residual)
print(r.free_energy, r.error)                        # eV per cell
mode_energies = units.hbar * r.auxiliary.omega2**0.5  # eV
centroids = r.auxiliary.atoms.positions              # Å
```

Each fresh population evaluates energies and forces in a batch. Gaussian likelihood ratios reuse those evaluations
while their effective sample size exceeds the requested fraction. The trial update enforces a positive dynamical
matrix and the acoustic sum rule. Supply `symprec` in Å to enforce the isotope-preserving space group of the starting
structure using ASE and spglib. A run directory caches completed populations. Repeating the call or increasing
`iterations` replays them.

The result includes the variational free energy and auxiliary frequencies of the finite cell. The optimized trial's
sampling error comes from an independent final population. Check convergence in population size, relaxation tolerances
and supercell size. The variational approximation has a separate error. Computing the free-energy Hessian requires
further derivatives. [Monacelli et al. (2021)](https://arxiv.org/abs/2103.03973)

With `stress=True`, `r.stress` and `r.stress_error` give the symmetric tension-positive stress and its componentwise
standard errors in eV/Å³. The hydrostatic pressure is `-r.stress.trace() / 3`. The model supplies its affine
energy derivative $W$ on the final Gaussian population. Holding the Cartesian displacements $u_i$ fixed during
strain gives $V\\sigma=\\langle W+\\mathrm{sym}\\sum_i F_i\\otimes u_i\\rangle-k_BT I$. The last term is the freely
translating centre of mass included in this finite cell's partition function. At a converged variational minimum,
this tensor differentiates the optimized free energy. The call evaluates stress at the supplied cell.
[Monacelli et al. (2018)](https://doi.org/10.1103/PhysRevB.98.024106)

To relax the volume along a fixed cell shape, bracket the equilibrium volume in Å³ on a stable branch.
Each trial volume reoptimizes the internal centroids and force constants. A converged result satisfies the
requested pressure tolerance including two standard errors. Inspect `pressures` and `pressure_errors`
in GPa. Increase the population if the uncertainty obscures the sign of the pressure difference.

```python
from turbomace.sscha import relax_sscha_volume

volume = ref.atoms.get_volume()
relaxed = relax_sscha_volume(ref, model, [0.95 * volume, 1.05 * volume], temperature=300,
                             pressure=0.1, pressure_tol=0.02, run_dir="sscha-volume")
print(relaxed.converged, relaxed.volumes[-1], relaxed.pressures[-1])
```

To relax the cell shape as well as the volume, call
`relax_sscha_cell(ref, model, temperature=300, pressure=0.1, elastic_scale=100, run_dir="sscha-cell")`
from the same module. The six independent strain components respond to the difference between the
sampled stress and the target hydrostatic stress. `elastic_scale` is a stiffness estimate in GPa.
Each trial reoptimizes the internal centroids and force constants. An enthalpy rise larger than
the sampling uncertainty reduces the strain step. Inspect `converged`, the accepted `cells` (Å),
`stresses` and `stress_errors` (GPa). The elastic-crystal regression starts from a sheared,
unequally stretched cell and recovers its independently known cubic metric.

For the periodic two-atom quartic bond in the tests at 300 K (relative potential
$|d|^2/2+d_x^4$ in eV with $d$ in Å), 1,400 stochastic configurations per population, seed 3,
gave $-1.10097 \pm 0.00018$ eV per cell in six iterations. An independent short eight-bead integration
gave $-1.10069 \pm 0.00082$ eV (three classical nodes, four mass nodes, four replicas, 350 steps
of 0.7 fs, 35 fs discarded, seed 5). The test also checks the Gaussian variational value against a scalar
solution for the optimum quartic force constant. These uncertainties describe sampling in this finite model.

A two-site periodic soft-mode example tests quantum restoration of a symmetric structure at 40 K.
For the relative displacement $x$ (Å) the potential is $4(x^2-0.18^2)^2$ eV, with harmonic transverse
displacements and reduced mass 2/3 amu. The classical position density at either distorted minimum is
3.38 times its value at the centre. A harmonic expansion about the centre gives an imaginary frequency
(curvature −0.5184 eV/Å²). Independent grid diagonalization instead gives a single quantum density
maximum at the centre, with 1.35 times the density at either classical minimum. Starting SSCHA
in each distorted well, 2,048 configurations per population gave final relative centroid offsets
of −0.0040 and +0.0041 Å, both with stable auxiliary phonons. The test compares the shape of the
finite-cell distribution as well as the centroids, since averaging two equally occupied distorted
wells would also give zero displacement. Run `tests/vibrations/test_sscha.py -k symmetric_soft_mode`.
