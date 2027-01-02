# Options and environment variables

## Loading a model

```python
from turbomace import load

model = load("model.tmace", device="cpu", precision="fp64")
```

[Symmetric contraction compaction](../guide/export.md#compact-symmetric-contractions)
runs automatically at export and has no loader setting.
The additional [`--merge-symcon`](../guide/export.md#merge-duplicate-contraction-paths)
flag is off by default. Choose `exact` for representable weight sums or
`fp64` to allow rounded sums. The Python helper `merge_symcon(program)`
uses `mode="exact"` when called without a mode.
[`--factor-symcon`](../guide/export.md#factor-cubic-moment-products) is also
off by default. It runs after any column merge and shares quadratic
products across cubic terms. Its Python equivalent is `factor_symcon(program)`.

[`--elements Z [Z ...]`](../guide/export.md#export-for-a-subset-of-elements)
keeps a nonempty subset in model order. The Python equivalent is
`restrict_elements(program, atomic_numbers)`. Omit it to keep all
elements. One number is equivalent to `--single-element Z`. The switches
are mutually exclusive. With two numbers the Python CUDA loader can
factor the first convolution in exact fp32 or fp64 mode.

[`--single-element Z`](../guide/export.md#export-for-one-element) is off by
default and runs after the contraction options. Its Python equivalent is
`single_element(program, Z)`. This permanently restricts the resulting file
to Z. The load-time `elements=` hint does not impose this restriction.
On CUDA the Python loader factors the first convolution for compatible
restricted files only with `radial="exact"` and fp32 or fp64 precision.
This uses the same rule on every CUDA device.
Setting `TM_LIN_FOLD=0` disables both the Python CPU radial rewrite and
the usual CPU linear compositions. It cannot restore removed element rows.

The loader automatically checks models on the CPU and on CUDA for
[zero angular projections](../guide/compute.md#choose-an-engine).
In fp64 on the CPU, it also sets weights of at most 2⁻¹⁵⁰ to zero, unless
`TM_FLUSH_SUBNORMAL=0` is set.
In fp64 the loader keeps both the angular channels and the individual
weights when the parameter scale check in the linked guide fails.
`TM_ZERO_PROJECTION=0` disables both optimisations.
The LAMMPS pair style makes the same checks.
With `precision="fp32"` and `radial="exact"`, this check can also remove
unused trailing columns of the final radial projection at load time.
With `precision="fp32"` and `radial="spline"`, CUDA can pack eligible
device-built cubic rows after grid selection. The temporary copy counts
towards `spline_mem_budget`. Host-built tables and per-pair grids keep
their original layout.
There is no magnitude threshold or additional setting. CUDA fp64 and
the other backends keep all paths.

The CUDA fp32 spline backward pass automatically shares the angular
projection on eligible three-species graphs with 216–1,000 atoms.
`TM_DEBUG=1` reports `shared angular projection` when selected.
`TM_DETERMINISTIC=1`, an explicit nonzero `TM_CONV_BASIS_J` or
`TM_TAIL_FOLD=0` keeps the separate projections.

Set `TM_PACK_ANGULAR=1` before model loading to enable CUDA angular
packing on SM100 for fp32 and mixed precision. It is off by default. For eligible 128-channel
convolution and symmetric contraction chains, up to 40 live angular channels
are grouped first. The shortened basis products require zero weights in
columns 40 through 127 (zero-based) in every angular block. Other shapes
use regular products. The mixed kernel preserves complete 32-channel
chunks, so it evaluates the first 64 channels in the backward product.
Eligible symmetric contractions check the angular inputs for zero before
taking their shorter path. Packing can change reduction order.

| Option | Default | What to set |
| --- | --- | --- |
| `device` | `"cpu"` | Choose `"cpu"`, `"cuda"`, `"hip"`, `"metal"` or `"hpu"`. CUDA, HIP and Gaudi2 accept an index such as `"cuda:1"`, defaulting to 0. `"hpu"` (Intel Gaudi2, in development) returns a `turbomace.gaudi.GaudiModel`; it needs `precision="fp32"`, the default spline options and no `spline_mem_budget`, and raises `NotImplementedError` at load for unsupported programs. See [Run on Intel Gaudi2](../guide/gaudi.md). |
| `precision` | `"fp64"` | `"fp32"` or `"fp64"` network values. Metal requires fp32. `"mixed"` (CUDA only) is fp32 with faster, compensated half-precision linears and a float64 energy sum; see [Accuracy and validation](../accuracy.md#mixed-precision-cuda). |
| `radial` | `"spline"` | Use `"exact"` to evaluate the radial network directly. |
| `spline_tol` | `1e-7` | Relative interpolation target for each spline column. For eligible Bessel tables in fp64 or in CUDA mixed precision, the default also permits up to 1% more intervals within the table budget. See [Bessel tables](../accuracy.md#bessel-tables). |
| `spline_mem_budget` | Device dependent | Table budget in bytes. CPU uses 4 GiB. [Metal](#metal-spline-memory) tries cubic tables up to 512 MiB, then quintic up to 1/16 of unified memory, bounded to 512 MiB–4 GiB. CUDA and HIP use 1/16 of device memory, bounded to 512 MiB–4 GiB. The optional B200 density copy must fit with the padded table and is capped at 1 MiB. Each interval takes 32 bytes in fp32 and mixed precision or 64 bytes in fp64. |
| `elements` | `None` | Atomic numbers to prepare in advance. Otherwise the model prepares tables as elements appear. |
| `head` | `None` | Select a head by name or index. With multiple heads, CPU can read each structure's `atoms.info["head"]`. Other engines use the file's default head and warn unless you select one. |
| `num_threads` | `None` | Set a positive CPU thread count. `0` or `None` takes as many of the `OMP_NUM_THREADS` threads as are [fastest](#threads). |
| `dispersion` | `None` | Add a `Dispersion` or `FourierD3` correction. Gaudi2 takes only `Dispersion`: D3(BJ) runs on the card and D4 or the three-body term on the host. See [Dispersion corrections](../guide/dispersion.md). |
| `polar_open_cell` | `None` | Override the exported open-cell convention with `"box"` (box around atoms) or `"given"` (supplied cell). See [Run a MACE-POLAR model](../guide/polar.md). |

## Per call

`compute` accepts ASE structures. `compute_graph` and `compute_torch` accept an explicit
graph. See [Calculate energies, forces and stress](../guide/compute.md) for array layouts and [turbomace](modules/turbomace.rst) for the
full signatures.

| Option | Behaviour |
| --- | --- |
| `forces`, `stress` | Both default to `True` in `compute`. Disable unneeded outputs. Graph interfaces call the strain output `virial`. |
| `node_energy=True` | Return per-atom energies in input order. |
| `atom_virial=True` | Return per-atom strain derivatives in eV, shape `(N, 3, 3)`, on CPU, CUDA or Metal. Unavailable on polar or MACELES models, with dispersion, or with reusable `out=` buffers. |
| `max_atoms` | Target atom count for CUDA GPU-neighbour batches and HIP host-input batches. Smaller CUDA host-neighbour calls do not use it. The automatic target depends on memory. A single larger structure runs alone. |
| `model.bricks` | Cut one structure into boxes that are evaluated one after another, with the rest in host memory. `"auto"` (the default) does so for CUDA calls of 131,072 atoms or more that do not fit in tiles, `0` never, and a positive number always, with at most this many atoms in a box with its surroundings (CPU and CUDA). See [Simulate very large systems](../guide/large-systems.md#cells-that-do-not-fit-in-tiles). |
| `skin` | Single-structure CPU and CUDA `compute` accepts a positive neighbour-list skin in Å. The default (`None`) enables [automatic reuse](../guide/compute.md#automatic-neighbour-list-reuse) on eligible CUDA fp32 spline force calls with MP-0 or MPA-0 layouts (including OMAT-0 medium) and 8–32,768 atoms, including one-item sequences. SM80 extends the same policy to mixed precision at 64–32,768 atoms. At 32,769–65,536 atoms SM80 fp32 can reuse a device list for a fully periodic structure passed directly, subject to the previous edge count and available memory. SM100 also supports bare MP-0 and MPA-0 structures with 8–131,072 atoms. On SM80 and SM100 the automatic list can use up to 2 Å [where MD uses that width](../guide/compute.md#automatic-neighbour-list-reuse). Elsewhere automatic padding can grow to 1 Å for eligible 128–1,024 atom fixed cells. The portable policy can try 0.8 Å for bounded motion in fully periodic 216–1,024 atom cells or after 12–19 hits on a wide list. On hit 32 a fixed periodic 0.8 Å list with at least 128 stored edges per atom on average can switch to a centred 0.48 Å search. On 512–1,024 atom orthorhombic cells this search can apply individual motion bounds and discard additional pairs. Rebuilds on fully periodic fixed cells of up to 1,024 atoms can reuse device metadata with unchanged species. Eligible fixed-cell fp32 calls, and mixed calls at 64–1,023 atoms, combine the displacement check and CUDA submission while the pinned buffers, topology and output layout match. With a changed cell, automatic calls can keep the device labels while recomputing image shifts and volume. Zero disables list reuse and the static defect classifier. Complete basis recognition is independent. |
| `response=True` | Request field-response properties for polar and MACEField models. This requires six additional field evaluations. |
| `features` | Pass model-specific graph features explicitly. `compute` reads features from the structures. |
| `check_geometry=True` | Synchronise the CUDA or resident HIP tensor call to check geometry. The default trusts the supplied geometry. |
| `host_cells` | Supply a matching float64 host copy of tensor cells to avoid a readback for polar or dispersion calculations. |

The ASE calculator accepts [`energy_only=True`](../guide/interfaces.md#scan-energies-without-derivatives)
for scans. The default (`False`) caches forces and, where defined, stress with
the energy. The option leaves derivative requests available on demand.

The CUDA ASE calculator uses `skin="auto"` by default. On SM80 and SM100 this is
up to 2 Å [where MD uses that width](../guide/compute.md#ase-calculator-lists). On a dense fixed cell it
can try a [shorter list](../guide/compute.md#ase-calculator-lists) after repeated
calls. SM80 starts on call 16 from 64 atoms. SM100 uses call 256 at
64 to 1,023 atoms. Other eligible CUDA lists below 2,048 atoms start
on call 128 from 384 atoms. All CUDA devices use call 16 at 2,048 to
65,536 atoms. An immediate miss on a 0.5 Å list can trigger a wider
search at the original positions. A numeric skin disables these trials.

On SM80, `TM_SM80_ASE_SHELL=1` lets the calculator keep the original
0.5 Å list after widening if it saves at least 20% of the edges. This
is an opt-in for long, fixed-cell trajectories in fully periodic,
axis-aligned orthorhombic cells with 1,024–8,192 atoms and at most 128
edges per atom on average in the wider list. The calculator copies the
wider list to the host once and [checks the omitted pairs](../guide/compute.md#ase-calculator-lists)
on later calls. The trial is disabled in deterministic mode and when
rounding the model cutoff to FP32 would increase it.

`device_graph(graph, repeated=None)` selects automatic
[environment grouping](../guide/compute.md#repeated-crystals) on SM100.
From 4,096 atoms a verified regular lattice with a short species motif
can group on the first call. Other eligible graphs wait for reuse.
`False` always uses the full graph. `True` tries eligible CUDA calls immediately.
Automatic grouping is disabled with `TM_DETERMINISTIC=1`. If the graph has
more than 511 distinct nonzero absolute edge components on any one axis, the
engine uses the full graph.

`model.prepare_crystal_strain(atoms, max_strain=0.02)` opts into
[homogeneous strain](../guide/compute.md#homogeneous-strain) on CUDA.
The bound is in [0, 0.1] and limits the spectral norm of `F - I`.
On SM100, eligible periodic repeats of 4,096–131,072 atoms use a
verified periodic basis. Other cases use resident graph classification.
The returned callable takes a real host matrix of shape (3, 3) and
accepts `forces=True`, `virial=True` and `node_energy=False` as keyword options.

`TM_CRYSTAL_AUTO=0` disables automatic basis recognition and static
defect grouping in `compute(atoms)`. The default on SM100 checks one
ASE object with 4,096–131,072 atoms using supported 6 Å MP-0 and MPA-0
programs. Equal repeats can use a basis of 1–32 sites. Additional layouts
permit 32 or more copies of up to 128 sites, or at least eight copies of
129–1,024 sites. Only periodic axes may repeat. Open axes stay inside
the basis. A stationary lattice of at least 24,576
atoms can also qualify for local grouping with automatic list reuse.
Batches, explicit atom budgets, positive skin,
per-atom virials, deterministic mode, unsupported model options and
failed geometry checks use the ordinary path. This setting is separate
from `device_graph(repeated=...)` and explicit strain preparation.

`prepare_local_updates(atoms, mobile, *, max_displacement=0.16)` accepts
unique, zero-based integer indices and a positive bound in Å up to the
6 Å cutoff. It requires a supported two-interaction CUDA MP-0 or MPA-0
program without dispersion or extra inputs. Supply a real host array of
shape `(len(mobile), 3)` to the [prepared evaluator](../guide/compute.md#fixed-background-updates).
It uses a fixed cell and ignores subsequent changes to the original atoms.

## Static scans

[Scans](../guide/scans.md) default to at most 32 frames and 4096 atoms per
call. A single CPU thread takes frames of at least 24 atoms individually.
An explicit `batch_size` overrides this policy. Set `max_atoms` for an
independent atom budget. A positive `skin` on frame or stress scans selects
one structure per call with neighbour reuse. It defaults to zero.

Volume, elastic and surface scans use `reduce_repeats=True` for exactly
verified repeats on supported local FP64 CPU models. A rigid grid also
requires the moving selection to repeat. Elastic scans use `h=0.001`
and 18 ordered probes. `symmetric=True` selects 12 probes with symmetric
shears. The separate `symmetry=True` option on elastic, adsorption and
fault scans identifies equivalent probes, with `symprec=1e-8` Å.
It is off by default. Both surface grids default to 8 × 8 shifts.

Cell probes hold fractional coordinates fixed by default. Pass
[`relax=IonicRelaxation()`](../guide/scans.md#relax-internal-coordinates)
for independent full-cell L-BFGS relaxations with `fmax=0.0001` eV/Å and
`steps=300`. Set `optimizer` on `IonicRelaxation` to change the optimiser.
The same `relax` option applies to surface energies. For adsorption and
stacking faults set `relax_normal=IonicRelaxation()` to allow only
normal displacements after imposing each shift.

## Adaptive bands

[`AutoNEB`](../guide/neb.md#grow-a-path-with-autoneb) defaults to nine images
including the endpoints, three moving images per insertion window, linear
minimum-image interpolation, `space_energy_ratio=0.5`, final spring stiffness
0.1 eV/Å² and a climbing image. By default Anderson gets 200 steps per stage
with a final tolerance of 0.05 eV/Å. The default insertion tolerance is
twice that value. `run(resume=path)` accepts a trusted checkpoint and
restores physical forces and energies. Passing `images` and a `BandStage`
re-evaluates the supplied geometry.

## Dimer searches

[`Dimer`](../guide/dimer.md) uses a 0.001 Å separation, a mode residual
target of 0.02 eV/Å² and up to two rotations per iteration. The default
uses the centre and one displaced end during search, both ends for final
verification, and refreshes every iteration. The default translation scale
is 0.05 Å²/eV with a 0.15 Å per-atom limit and eight secant pairs.
`MinimumModeFollowing` uses up to five basis vectors per iteration, both
ends at every probe and a local seed of zero for the extra direction
when a positive mode has a small residual. Both solvers save nothing by
default. Pass `checkpoint` to save after each block of `checkpoint_interval`
iterations (ten by default) and at completion. [Resuming a batch](../guide/dimer.md#resume-an-interrupted-batch)
retains the force target and iteration limit.

## Global optimisation

[`BasinHopping`](../guide/hopping.md) defaults to 300 K, a displacement
of 0.5 Å per component, seed zero and no adaptation. The default run
tries 20 proposals after an initial fixed-cell L-BFGS quench. Each
quench has 300 steps and a tolerance of 0.01 eV/Å. The batch limits and
neighbour skin follow the relaxation driver.

[`MinimaHopping`](../guide/hopping.md#minima-hopping) starts at 1000 K
with a maximum of 10000 K, a 0.5 eV window, temperature factor 1.1 and
window factor 1.02. It looks for the second strict potential-energy
minimum within 320 steps of 1 fs. CPU TurboMACE stops each escape
immediately after a confirmed minimum. The general MD path computes
chunks of 32 steps. The energy and
pair-distance tolerances are 0.005 eV and 0.05 Å. Quench defaults match
basin hopping.

## Thermochemistry

[Harmonic thermochemistry](../guide/thermochemistry.md) defaults to zero
static energy for explicit spectra and the equilibrium energy for a
vibration result. It omits exact zeros, rejects imaginary modes and
applies no frequency floor. All energy tolerances are in eV.

[`harmonic_tst`](../guide/thermochemistry.md#from-a-saddle-to-a-hopping-rate)
uses one equivalent path and a zero-mode cutoff of zero eV. It requires
positive temperatures, a stable minimum and exactly one unstable saddle
mode above the cutoff. Both rate estimates use inverse seconds.

[`ideal_gas_thermo`](../guide/thermochemistry.md#an-isolated-molecule)
determines the geometry from the independent rotation axes and uses
100000 Pa, rotational symmetry number 1 and electronic spin 0 by default.
Temperatures and pressures must be positive.

[`crystal_thermo`](../guide/thermochemistry.md#crystal-thermodynamics)
uses one formula unit per input cell and a 1e-7 eV zero-mode tolerance.
Phonon results use a 10 × 10 × 10 mesh and include the static energy.
The default mesh method shares opposite wave vectors and switches to
panels above 64 MiB of estimated FFT storage. Polar corrections and
averaged minimum images use the full band calculation.
Commensurate results use the requested q-points with equal weights and
give the vibrational contribution unless a static energy is supplied.

[`quasiharmonic_thermo`](../guide/thermochemistry.md#thermal-expansion-from-a-volume-series)
uses third-order Birch–Murnaghan and zero external pressure. Its
`pressure_gpa` parameter takes GPa, positive in compression. The
isothermal bulk modulus is in eV/Å³ and the expansion coefficient is
volumetric, in K⁻¹.

## Variable-cell relaxation

[`ExpCell`, `FrechetCell`, `UnitCell` and `StrainCell`](../guide/relax.md#scale-the-cell-for-supercells)
accept two scaling options.

| Option | Default | Meaning |
| --- | --- | --- |
| `cell_factor` | `None` | Multiply the cell variable by the atom count N, by a given positive number or by 2√N with `"sqrt"`. Only `"sqrt"` rescales the stopping test back to the default per-atom units. |
| `max_strain` | `None` | Positive dimensionless limit on a trial change in log strain or linear deformation, in the optimiser's norm. When omitted, `"sqrt"` uses 0.05 and other factors retain the optimiser's limit on scaled rows. |

## Finite-displacement symmetry

`Vibrations` and `Phonons` both default to `symmetry=False` and
`symprec=1e-5` Å. `Vibrations` supports symmetry for both `nfree=2`
(default) and `nfree=4` with unconstrained all-atom inputs. It uses
[point operations](../guide/vibrations.md#use-molecular-symmetry)
for isolated molecules and [space-group operations](../guide/vibrations.md#use-crystal-symmetry)
for fully periodic cells. `Phonons` requires a fully periodic crystal.
Check the tolerance against the coordinate precision and displacement.

## Umbrella analysis

`free_energy_profile` and `umbrella_pmf` default to `n_bootstrap=None`
for [uncertainty from fitted weights](../guide/pimd.md#read-an-umbrella-profile-and-its-uncertainty).
Set `n_bootstrap=100` to request the previous resampling default or zero to skip errors.

## Heat in stochastic dynamics

`Langevin`, `GJF`, `VECLangevin`, `Andersen` and `Bussi` accept `track_heat=True`
to include energy transferred to the thermostat in the MD log's `conserved`
column. The default is `False`. See [heat accounting](../guide/md.md#track-heat-exchanged-with-the-bath).

`LangevinPiston` also accepts `track_heat=False` by default. For [NpT timestep
diagnostics](../guide/md.md#include-a-langevin-piston), set `track_heat=True`
on both the piston and `GJF`.

## Quantum thermal baths

`QTB` and `AdaptiveQTB` use `smooth=True` by default. The noise amplitude rolls off from
0.8 times `cutoff` to `cutoff` (default 5000 cm⁻¹). `segment` is an even step count
(default 256). [Choose the block length and cutoff](../guide/quantum-thermal-bath.md#choose-the-noise-filter)
for the temperature and timestep. Use `smooth=False` for trajectories saved before this option.

## Full model every few steps

`MD(model, fast_model=fast, full_every=K)` evaluates `model` at every `K`-th step
and `fast` at every step. [Fit and test the fast model](../guide/md.md#call-the-model-every-few-steps)
first. The default `fast_model=None` leaves ordinary MD unchanged. `fit_fast_model`
takes `cutoff=6.0` (Å), `radial` (functions per element, at most 11),
`difference_weight=1.0`, `ridge=1e-7` and `contacts=8`.

## Quartic NVE

Construct {py:class}`turbomace.md.QuarticNVE` explicitly to enable the
[diamond-crystal integration protocol](../guide/md.md#opt-in-quartic-nve).
The 8 fs outer and 1 fs inner intervals are fixed. No environment variable
or ordinary `MD` option enables this method.

## Domain partitions

`DomainSystem.rebalance(staggered="auto")` compares both split orders with
shared cuts for imbalanced CUDA grids with four ranks, two split axes and
at least 16,384 atoms. The lower-level `Grid.balance` defaults to shared
cuts and accepts `"auto"` to compare both orders on a 2 × 2 grid without
the device, imbalance and size checks. Pass `staggered=False` for shared
planes or `True` to allow a separate row of cuts per slab on the second
split axis. See [large systems](../guide/large-systems.md#checkpoint-and-balance-long-runs).

On Gaudi2, `DomainSystem(..., halo_transport="host")` stages feature rows through Gloo (the default).
With `TURBOMACE_GAUDI_HCCL=ON` at build time, `halo_transport="hccl"` opts into experimental device
exchange. Every rank must choose the same transport. See [Gaudi2 domain exchange](../guide/gaudi.md#direct-domain-exchange).

## CUDA forward calibration

`TurboMACECalculator.autotune(atoms, *, cache_dir=None, refresh=False)` is opt-in.
It requires a nonempty ASE structure and a CUDA fp32 spline model without TF32,
dispersion or system inputs. Incompatible inputs raise `ValueError`.
Only eligible ordered convolutions with 128 channels, ten paths and 40 output
components per channel have alternatives. Explicit forward overrides and
deterministic mode preserve the ordinary schedule.

`linear` walks receivers in order. `slab` groups 32 channels at a time.
`reuse` keeps spline coefficients across adjacent edges and uses 512-row
tiles. `pair` processes two channels per thread and `four` splits their
edge list across four warps. A kernel that spills registers can be
unavailable. These names appear in the report and cache.

The model remembers one choice per calibrated list. The probe measures
the original list first. If it can build the automatic shorter list, it
also measures that list independently, including trials on calls 16 and 256. Each choice applies to single
systems with the same atom count and prepared element set, and an edge
count within one sixteenth of the calibration count. Other shapes, tiled graphs, halos, checkpointing and
unavailable kernels use the existing path. Loading a new model starts with
the usual defaults. Only an explicit call to `autotune` reads the cache.

Choices are JSON files in `cache_dir` or `$XDG_CACHE_HOME/turbomace/forward`
(default `~/.cache/turbomace/forward`). Keys include the GPU configuration,
CUDA driver API and runtime versions, native binary, model parameters, skin,
neighbour backend, composition, approximate edge count and `TM_*` environment.
The process reuses the native binary digest if the path, file identity,
size and timestamps are unchanged. It hashes the model tensors once per
calibration call, even when checking two lists.
The report gives completed screening medians (`timings_ms`), their sample
counts (`screen_calls`, 16 or 32) and counts for eliminated candidates
(`pruned_calls`). A cache hit leaves all three empty. Previously saved choices
remain valid. `confirmation_ms` omits a second comparison if the candidate
can no longer meet the median saving. The calculator checks a cached alternative on the
current structure before using it. Pass `refresh=True` to measure again,
for example after a clock or power limit change. Failure to save a file
issues a warning and leaves the in-memory choice in use.

`model.autotune(atoms, *, cache_dir=None, refresh=False)` calibrates native
[`compute` calls](../guide/compute.md) instead. It takes one fully periodic
structure of 128–300 atoms and a CUDA fp32 or mixed spline model without
TF32, dispersion or system inputs. A full A100, and a B200 in mixed
precision, have alternatives. Other GPUs report `auto`. The report gives
`schedule`, `cached`, `samples_us` and `seconds`. Choices are cached in
`$XDG_CACHE_HOME/turbomace/short` (default `~/.cache/turbomace/short`).

## Engine settings

Change settings on `model.engine`. Inspect [Capability matrix](capabilities.md) for backend support.

| Setting | Default | Effect |
| --- | --- | --- |
| `tf32` | `False` | Enable TF32 dense products on CUDA fp32 models. See [Accuracy and validation](../accuracy.md). |
| `mixed` | `False` | Mixed precision on a CUDA fp32 model: what `precision="mixed"` sets. Setting it rebuilds the engine's preparation. |
| `checkpointing` | `False` | Recompute interaction-layer values during backward on CUDA or HIP. |
| `auto_checkpoint` | CUDA `-1`, HIP `0` | Choose automatically (−1), never (0), or whenever eligible (1). `checkpoint_active` reports the last decision. |
| `auto_tile`, `tile_rows` | CUDA `True`, `0` | Tile CUDA interactions when needed, or set a positive row count. On HIP, `auto_tile` is experimental and defaults to `False`. Fixed rows take precedence. |
| `reserve_external` | `0` | Budget this many additional bytes for the caller outside the GPU engine. |
| `regrow_tiles` | CUDA `True`, HIP `False` | Revisit automatic tile sizes using the memory left after a previous tiled call. |
| `sender_chunk_rows` | `0` | Split an untiled CUDA or HIP convolution sender pass into receiver chunks of this many rows. Zero selects one pass. |
| `tile_geometry` | CUDA `-1`, HIP `0` | Store geometry for the whole graph (0) or recompute it per tile if eligible (1). Automatic (−1): per tile. For the owned atoms of a domain in one tile, available memory decides. |
| `node_virial` | CUDA `-1`, HIP `1` | With tiled geometry, keep a virial per atom (1), reduce per system up to 64 systems (0), or reduce per system with lazy lists (−1). |
| `keep_narrow` | CUDA `64`, HIP `0` | Retain local values with at most this many columns while replaying a tiled layer. Zero replays all widths. |
| `recompute_inputs` | CUDA `True`, HIP `False` | Rebuild graph-derived inputs just before a replaying tiled layer's backward pass. |
| `keep_tiles` | Automatic | Keep (1) or recompute (0) intermediate values in tiled CUDA or HIP runs. |
| `tile_host_keep` | HIP `0` | Copy replayable tile intermediates to host memory automatically (−1), never (0) or whenever eligible (1). |
| `host_offload` | CUDA `-1`, HIP `0` | Move eligible tiled inputs to pinned host memory automatically (−1), never (0) or whenever eligible (1). |
| `memory_report()` | — | Inspect engine allocations by category. Some diagnostics overlap. |
| `release_workspace()` | — | Release per-call buffers. The next evaluation allocates the buffers it needs. |
| `set_options(spline, tol, budget, rmin=0.4)` | — | Change radial mode and table options after loading. |

For ROCm tensor requirements, HIP build options and MI210-tested workflows, see [Run on AMD GPUs with HIP](../guide/hip.md).

A Gaudi2 model (`turbomace.gaudi.GaudiModel`) also has `memory_report()` and `release_workspace()`; releasing the workspace also drops its launch plans, and `MultiHPU.release_workspace()` frees every worker's. See [Run on Intel Gaudi2](../guide/gaudi.md).

## Metal spline memory

With `spline_mem_budget=None`, each radial operator tries cubic tables up to
512 MiB. If they exceed that limit, it tries quintic tables up to 1/16 of the
Mac's total physical memory, with a 512 MiB minimum and a 4 GiB maximum.
The capacity comes from `NSProcessInfo.physicalMemory` and stays independent of
current memory pressure. If capacity is unknown, both limits are 512 MiB.
If neither table fits, the engine warns and evaluates the exact radial MLP.

`default_spline_budget("metal")` and an automatically configured model's
`spline_mem_budget` give the **quintic** limit in bytes. For example, on a
32 GiB Mac this is 2 GiB. Passing that integer explicitly also permits a 2 GiB
cubic table. Any explicit byte limit applies to both types, including zero
(which prevents either table) and values above 4 GiB. To restore the automatic
limits on an existing Metal engine, call
`model.engine.set_options(True, model.spline_tol, None)`.
`radial="exact"` bypasses both tables regardless of the budget or environment.

After a call, read `model.engine.memory_report()` in bytes.

- `spline_tables` counts live coefficient storage. It includes each Metal buffer's
  length and any retained host coefficient capacity once. The shared float32
  rows have no separate host copy. Keys such as `radial 7 quintic` split this
  total by output and path. An exact radial contributes zero.
- `spline_tables_peak` counts the largest combined coefficient allocation during
  the last preparation, including the previous table while its replacement is
  filled. Providers rebuild in sequence. This diagnostic overlaps `spline_tables`.
- `op_workspaces` includes exact-mode per-edge rows, activations and lookup
  scratch. `release_workspace()` releases these buffers and preserves live
  spline tables.

The coefficient limit applies to one finished table. Process memory also
includes temporary build storage, graph and model data, allocator overhead and
the rest of the runtime. The
[Metal spline benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/metal_splines.py)
samples process peaks separately. It also compares the outputs of a grown
engine with a fresh engine and repeats the check after workspace release.

## Threads

By default a CPU model uses `OMP_NUM_THREADS` threads, and in a long run on one structure it
finds out whether fewer are faster. Waking the threads takes longer with each of them, so a
cell of 24 atoms can run more than twice as fast on 8 threads as on all 112 cores of a node.
The search starts after 100 calls of one model on graphs of about the same size, as in MD,
and a new neighbour list counts like 8 calls less. It starts from one thread per atom where
there are fewer atoms than threads, as each thread takes whole atoms. Then it times half of
these threads, a quarter and so on, for up to three calls each, as long as that saves at least
5% of the time.
The run then keeps the best count, and the counts next to it are tried again after 1,024
calls and then less and less often. All other calls use all threads, because ending and
starting threads takes longer than it saves: a program that goes back and forth between
structures or between two models, calls that take longer than 150 empty loops (about 3 ms
with 96 threads), models with long-range terms, domains of a decomposition, D4, and D3 with
the three-body term. `model.engine.host_threads` gives the count of the last call.
Energies, forces and stress have the same bits with any number of threads, apart from the
last digits of D4 and the three-body term with a neighbour list (`TM_D3_LIST=1`, `TM_ATM_SIMD`).

`model.num_threads = 8` sets a fixed OpenMP count for inference, host neighbour search and
host dispersion. `0` returns to the default, and `TM_AUTO_THREADS=0` turns the search off
for all models. The calling thread's previous OpenMP settings are restored afterwards.

On Linux the engine also looks where its threads run after their number has changed, after a
slow call and once in 64 calls, and so do D3 and D4 without a model. Two threads on one
core are separated, as the wait for the second one can make a call take a hundred times as
long, and the kernel may need seconds to move it. No thread is bound to a core by this, and threads that you bind, as with
`OMP_PROC_BIND=close`, stay where they are. D3 and D4 with as many threads as cores
also keep each thread on its core until the end of a call that takes more than 5 ms, because
their many short loops suffer most when the kernel moves one. `TM_SEPARATE_THREADS=0` turns both off.

## Warnings and fallbacks

TurboMACE emits a `TurboMACEWarning` when, for example, a spline misses its tolerance,
tables exceed the memory budget, or specialised GPU kernels are unavailable. Inspect
`model.notices` for the model's recorded runtime notices. To turn warnings into errors:

```python
import warnings
from turbomace import TurboMACEWarning

warnings.simplefilter("error", TurboMACEWarning)
```

CUDA and Metal try quintic tables if the cubic tables exceed the byte budget. If neither fits, they use the exact radial network. Eligible CPU models first
try a shared table in transformed distance. A table that misses its tolerance may still
be used with its measured error reported. A failed CUDA or Metal kernel specialisation
selects generic kernels. See [Performance](../performance.md) for measurement guidance.

On Gaudi2, when a call runs out of device memory and releasing the workspace frees memory held before the call, the workspace and launch plans are released and the call is repeated once; later calls record their plans again. `oom_retry = False` turns this off (#403, [Run on Intel Gaudi2](../guide/gaudi.md)).

## Environment variables

Set these before launching Python. The timing of reads varies by switch. This list covers user-facing controls. The source also contains internal test and benchmarking switches.

| Setting | Effect |
| --- | --- |
| `OMP_NUM_THREADS` | Use at most this many OpenMP threads unless a model sets its own count. See [Threads](#threads). |
| `TM_AUTO_THREADS=0` | Run every CPU call with all `OMP_NUM_THREADS` threads instead of the [number that is fastest](#threads). |
| `TM_BATCH_SCHEDULES=0` | On SM100, use the CUDA schedules below that need a single system only for calls with one structure. By default, batches with as many atoms in total use them too. They change results by rounding only. |
| `TM_BSPLINE=0` / `=1` | Radial tables as [quintic B-splines](../accuracy.md#b-spline-tables). The CPU uses them by default and `0` returns to cubic tables. On CUDA they replace cubic tables that exceed `spline_mem_budget`, `1` uses them at any size and `0` never. Read at every table build. HIP and Metal have none. |
| `TM_CG_REUSE=1` | Experimental CUDA convolution shortcut for vector inputs. Reuse lower angular projections for L = 1 and 2 when the harmonic convention and all coefficients match. Off by default. |
| `TM_CONV_BASIS_ZMAX=n` | Maximum number of active elements in the graph for the CUDA first-layer basis (default 8). The cache retains products for up to three previous element sets. |
| `TM_CONV_BASIS=0` | Turn off the CUDA first-layer basis path (including checked rank reduction), which sums the radial MLP's hidden layer over each atom's edges and finishes with dense products. Eligible fp64 graphs have no size floor. The fp32 floor is 200 atoms, or 64 for automatically tuned dense binary 128-channel single systems with 80–128 stored edges per atom. An explicit `TM_CONV_BASIS_MIN` sets the floor and disables the exception. Results can differ by rounding. |
| `TM_CUDA_ALLOCATOR=torch` | Use the PyTorch caching allocator for CUDA engine buffers. Set before loading the first CUDA model. |
| `TM_CUDA_STACK=0` | Start with smaller stacks for the threads of the GPU, in bytes, and let CUDA raise them for the kernels that need more. CUDA reserves 1,024 bytes for every thread that the GPU can hold, which is 296 MiB on a B200 and 216 MiB on an A100. The limit belongs to the whole process, and CUDA cannot raise it for kernels with recursion or function pointers, so use it only if no other library in the process runs such kernels. A limit that the program has set itself stays. Set before loading the first CUDA model. See [GPU memory of small systems](../faq.md#how-much-gpu-memory-does-a-small-system-need). |
| `TM_DEBUG=1` | Print spline table sizes, kernel choices and memory plans. Unset the variable to disable all debug output. Even `TM_DEBUG=0` enables Python debug messages. |
| `TM_DETERMINISTIC=1` | Make CUDA model evaluations identical bit for bit between runs. By default the backward adds some gradients with atomic operations, whose order varies, so forces and stress differ in the last bits between runs, in fp32 and fp64 (about 2 ms faster per call in fp32 and 3 ms in fp64 at 20,000 atoms, and 13 to 37% less time in tiles). `TM_CONV_ATOMIC=0` or `1` overrides the choice. |
| `TM_GRAPH=0` / `TM_GRAPH=1` | Disable (0) or request (1) CUDA graph replay for eligible schedules. The default depends on atom count. |
| `TM_GRAPH_OVERLAP=0` | Disable overlapping an SM80 graph replacement with the current call. By default this applies to eligible untiled fp32 spline force and virial calls with static I/O in the automatic 2,048–4,096 atom window. Staged data, checkpointing and forced graph modes retain their original schedule. |
| `TM_GRAPH_RESIZE=0` | Keep the earlier CUDA graph update policy. With default settings, fp32 and mixed single-system calls on a full A100 or B200 re-instantiate the executable on a change to 128–768 atoms. Fixed-size trajectories still use in-place updates. Explicit `TM_GRAPH_UPDATE` takes precedence. |
| `TM_GRAPH_USER_STREAM=0` | Replay CUDA graphs on the engine's stream instead of the caller's. |
| `TM_SHARE_WORKSPACE=0` | Give each model of a `Committee` or `SumModel` on CUDA a workspace of its own. By default the models keep one between them, as they run one after the other. |
| `TM_SEPARATE_THREADS=0` | Leave it to the kernel to move a CPU thread away from a core that it shares with another one. See [Threads](#threads). |
| `TM_SHORT_CONV=0` | Disable the short basis and compact receiver extensions, retaining the earlier A100 mixed schedule at 192–288 atoms. |
| `TM_FORCE_PREFETCH=0` | Disable early loads of the force gather indices on eligible degree-three graphs at 128–512 atoms on A100 and 208–296 atoms in mixed precision on B200. |
| `TM_SM80_REBUILD=0` | Restore the previous native fp32 search on SM80. By default a fixed-cell rebuild at 8,193–65,536 atoms can use a stable radix sort and defer fractional coordinates until the cell changes. |
| `TM_GRID_STEPS` | Set `0` to keep power-of-two interval counts during adaptive radial spline fitting. By default per-pair grids can test intermediate counts. On SM80 and SM86, an unset value or `3` tries 1,792 intervals for a single 1,794-column fp32 Agnesi table with a 6 Å cutoff, 0.4 Å minimum and 1e-7 tolerance. Set `1` to skip this trial. Mixed and fp64 retain the ordinary search on SM80 and SM86. Set `TM_GRID_STEPS=2` to let the SM100 fp64 device builder also test an intermediate count for a single 1,794-column Agnesi table, as in single-element MPA-0 medium. Set `TM_GRID_STEPS=3` to try 1,792 intervals for the same SM100 table in fp32, mixed or fp64 at the default tolerance (1e-7), 0.4 Å minimum and 6 Å cutoff. The ordinary search remains the fallback. With `TM_GRID_STEPS=3` and a separate split export on B200 in any of these three precisions, the single-pair search tries 1,792 intervals for the 514-column table and 1,536 for the 1,280-column final convolution. Each table retains the ordinary fallback. Eligible density passes can prepare the final convolution indices from 64 atoms in fp32 and mixed or 512 atoms in fp64. Set before preparing the tables. |
| `TM_GRID_NEIGHBOUR=0` | Search the CPU's cubic per-pair grids level by level. By default the search of a segment starts from the interval count of its neighbour, which takes about half the radial MLP rows for the same tolerance. |
| `TM_GRID_PROBE=0` | Turn off early rejection in the CPU's level by level cubic grid search. By default a trial grid is first checked on two of its sampled intervals and dropped when they already miss the tolerance, so fewer radial MLP rows are evaluated; the tables are the same bits (MACE-OMAT-0 medium first call 11-17% faster). |
| `TM_ISA=base/v3/v4` | Request the base, AVX2 (v3) or AVX-512 (v4) CPU module. A missing or unsupported variant falls back to base. A native build can include vector instructions in base. By default the best supported module loads. |
| `TM_JIT=0` | Disable model-specialised CUDA or Metal kernels. |
| `TM_BASIS_CHECK_DEVICE=0` | Run the hidden-basis reconstruction check on the host and disable projection reuse. The default SM80 and SM100 paths can retain one 512 KiB host entry per thread and feature precision for byte-identical projection inputs. By default both use the GPU for 64 hidden channels, 512 columns and up to 2,048 held-out rows. Debug mode uses the host for extra diagnostics. |
| `TM_TABLE_CACHE=0` | Disable spline interval-count caching. By default eligible SM80 and SM100 cubic and quintic device tables with 1,794 columns, the Agnesi transform, per-pair refinement and at least eight distinct pair tables reuse checked `.grid` hints in the kernel cache. The hints hold interval counts only and are separate for each architecture and polynomial order. This also applies to six pair tables with 16-byte fp64 angular records. `TM_KERNEL_CACHE=0` disables both disk caches. |
| `TM_KERNEL_CACHE=dir` | Set the CUDA kernel cache directory. The default is $XDG_CACHE_HOME/turbomace/kernels or ~/.cache/turbomace/kernels. Use 0 to disable disk caching. |
| `TM_METAL_STATE=cpu/mps` | Choose host or resident MPS integrator state for Metal MD and relaxation. The default auto selects by run type and size. |
| `TM_PROFILE=1` | Print per-operation timings and stages of host dispersion. CUDA profiling reports host time spent preparing each operation and the basis reconstruction error. It disables graph replay. |

<details>
<summary>Data transfer and neighbour lists</summary>

| Setting | Effect |
| --- | --- |
| `TM_ASE_CHECK=0` | Use ASE's check_state implementation for calculator change detection. |
| `TM_ASE_SHORT_IO=0` | Disable direct collection of packed energy, forces and stress from a checked fixed-cell list on SM80 and SM100 at 64–1,023 atoms. The automatic list policy stays active. |
| `TM_ASE_MIDPOINT=0` | Disable the one-time [restart search](../guide/compute.md#ase-calculator-lists) around interpolated positions on SM80 and SM100. |
| `TM_MIXED_MD_SKIN=0` | Disable motion-based padding, search metadata reuse and predictive centring for mixed spline calls at 2,048–8,192 atoms on SM80 and 2,048–65,536 on SM100. This also applies to FP32 spline calls on SM100, except for sequences of one structure through 32,768 atoms. |
| `TM_SM80_MD_SKIN=0` | Disable motion-based padding and the projected search centre for fixed-cell SM80 fp32 spline trajectories. Ordinary automatic neighbour reuse stays enabled. |
| `TM_SM80_AUTO_SKIN=0` | Disable mixed-precision automatic reuse on SM80, fp32 automatic reuse above 32,768 atoms and both fp32 search table reuse and predictive centring from 2,048 atoms. A positive `skin` still requests explicit reuse. |
| `TM_ASE_LAUNCH_FIRST=0` | CUDA ASE fast path: copy the Atoms snapshot before the launch, not while the device runs. |
| `TM_ASE_SNAPSHOT=0` | Copy the ASE Atoms snapshot afresh on each calculation. |
| `TM_DEVICE_GRAPH_EDGES=n` | Build the CUDA engine graph on device from n edges (default 1). Smaller graphs use the host. |
| `TM_GRAPH_CHECK=0` | Read CUDA graph validation flags in a separate synchronisation. |
| `TM_GRAPH_PREP=0` | Read image-index width in a separate synchronisation during CUDA graph preparation. |
| `TM_GRAPH_SCRATCH=0` | Reallocate CUDA graph-build scratch on each rebuild. By default SM80 and SM100 also retain sort and scan storage for single-system FP32 and mixed graphs with 2,048–65,536 atoms and 524,289–8,388,608 directed edges. The free memory at rebuild, after subtracting `reserve_external`, must cover 2 GiB plus 64 bytes per edge. Counts-only and split-row graphs are excluded from this extension. Lists of more than 524,288 edges use the memory of dE/dvec first (`TM_EDGE_SHARE`). |
| `TM_IO_VIEWS=0` | Recreate staging views for packed CUDA transfers on every call. |
| `TM_MORTON=0/1`, `TM_MORTON_MIN=n` | Control Morton ordering of CPU and CUDA graphs without a halo. By default ordering starts at 3,072 atoms on the CPU and 16,384 on CUDA, counted over the whole batch. `TM_MORTON_MIN` changes that number for both. A value of 1 forces ordering and 0 keeps input order, which a continued CPU MD run needs to repeat an unbroken one bit for bit. Per-atom outputs still follow caller order. |
| `TM_NL_ENGINE=0` | Search the neighbours of CUDA `compute` calls and fixed-cell MD rebuilds with up to 4,096 atoms outside the engine, then sort the edges into its graph. By default the engine does both in one step, on SM100 also in place of the host list below 128 atoms (with a non-periodic axis, from 64 to 255 atoms). The results are the same bits as the GPU list's. |
| `TM_NL_EXTENT_KERNEL=0` | Use torch operations to measure open-axis extents of device-only batches up to 4096 atoms. |
| `TM_NL_EXTENT_MB=0` | Use torch operations for open-axis extents of larger device-only batches. |
| `TM_NL_FUSE_SMALL=0` | Disable the fused small-system CUDA neighbour search and the stable GPU bin sort for eligible single-system searches at 4,097 to 8,192 atoms on SM80 and 4,097 to 131,072 on SM100. Also disable buffered edge writes at 1,536–8,192 atoms on SM80 and 1,536–131,072 on SM100. |
| `TM_NL_HOST_EXTENT=0` | Compute open-axis extents on the GPU even when host coordinates are available. |
| `TM_NL_IMAGES=0` | Materialise Cartesian shifts in the CPU compute path. |
| `TM_NL_MAX_POINTS=n` | Raise the limit on CPU neighbour-search candidate points per structure, also for CPU dispersion. The default is 2³¹ − 1, or 2²⁸ for cells thinner than the cutoff. Smaller values are ignored. |
| `TM_NL_PAR=0` | Disable parallel CPU neighbour-list construction. |
| `TM_NL_PREP=0` | Prepare each CUDA neighbour and skin cell separately. |
| `TM_NL_TABLE=0` | Build CUDA neighbour-search bin tables using NumPy. |
| `TM_NL_TRUSTED=0` | Revalidate CUDA system indices on driver-generated neighbour lists. |
| `TM_GEOM_VEC=0/1` | Use scalar (0) or vector (1) stores for aligned degree-three harmonic rows in the staged geometry kernel, in fp32 and mixed precision. Vector stores are automatic on SM100 and optional on SM80. Inactive edge slots are skipped in both paths. |
| `TM_SKIN_ROWS=0/1` | On a CUDA neighbour list with a skin, read every stored edge (0) or only those inside the cutoff (1). With 1, each call's geometry kernel moves every atom's edges inside the cutoff to the front of its row. The other kernels stop there, and the automatic schedules count only those edges, also where a limit on these pages includes the skin. By default this is on for SM80 and SM100 from 8 atoms, for lists that store at least 1.15 times the edges inside the cutoff (1.5 times for one system below 200 atoms). It applies to one system or a batch with spline radial functions, model-specialised kernels and the default atomic reductions, without tiling, halo, alchemy, long-range terms, edge MLPs, checkpointing or repeated weights. Other calls and `TM_DETERMINISTIC=1` read every stored edge. It needs about 12 bytes per stored edge, and a list without room for them keeps its order. Rounding differs between the two. |
| `TM_DVEC_DEFER=0` | Finish the virial in the final edge block. With forces and a virial requested, eligible single-system calls finish all six components during the force launch. This applies on SM100 above 1,280 atoms and on SM80 in fp32 or mixed precision from 4,096 atoms with 32–128 stored edges per atom on average. Both paths preserve the order of additions. |
| `TM_TAIL_FUSE=0` / `=1` | Use separate CUDA force and virial kernels or force the ticket-based fused kernel where eligible. By default, short single-system degree-three graphs can evaluate force rows independently during the virial reduction. This requires 16–128 atoms, at most 4,096 edges and 96 edges per atom on average, and enough spare GPU blocks. |
| `TM_CG_LEAN=0` | Use staged CUDA transfers instead of the direct pinned-buffer call for eligible ASE calculations. The direct path queries the current stream on each call. |
| `TM_SIO_EDGES=0` | Stage the image shifts of repeated `compute_graph` calls. By default CUDA graph replay reads them in place once two calls in a row pass the same addresses. |
| `TM_PACKED_IO=0` | Transfer CUDA host-array inputs and outputs one array at a time. This also disables the combined output transfer after lifting repeated forces. |
| `TM_SM80_MD_FWD=0` | Disable the SM80 fp32 forward kernel that skips inactive edges in groups of 32. It preserves the order of the live edges and applies to eligible single-system, untiled spline graphs with 4,096–65,536 atoms and 32–128 stored edges per atom on average. |
| `TM_SM80_IMAGE_STAGE=0` | Upload positions and the cell separately from the embedding. On a full A100 the embedding can read both slots from pinned host memory for repeated synchronous fp32 and mixed force and stress calls. This requires static I/O, a prepared image list, 64–768 atoms and 32–96 stored edges per atom on average. Changing the pinned address invalidates the captured upload. |
| `TM_SM80_STATIC_PLAN=0` | Repeat memory planning on every call. By default, consecutive synchronous packed calls on SM80 can reuse the untiled plan for a single fp32 or mixed-precision cubic spline system through 768 atoms. This requires an unchanged graph, forces and virial, and static inputs and outputs. |
| `TM_SM80_PACKED_REPLAY=0` | Stage fp32 and mixed-precision replay results on SM80 when the prepared graph owns its periodic image offsets. By default, eligible synchronous host calls for energy, forces and stress at 64–768 atoms write directly to pinned output memory. Replays that supply offsets separately keep their existing behaviour. Use `TM_STATIC_IO=0` to disable both paths. |
| `TM_PARALLEL_GRAPH=0` / `=n` | Set the threshold for parallel host graph builds in atoms or edges (default 32,768). Use 0 for serial construction. |
| `TM_SKIN_HOST=0` | Compute skin-reference determinants and inverses on the GPU. |
| `TM_SKIN_TABLE=0` | Copy skin-reference arrays separately during CUDA rebuilds. |
| `TM_SORTED_OFFSETS=0` | Build sorted CUDA graph offsets using atomic counts. |
| `TM_STATIC_IO=0` | Disable position uploads during embedding on eligible synchronous resident-graph calls with mapped pinned input. Stage CUDA graph inputs and outputs for compute_torch calls with reusable output buffers. This also disables direct writes to mapped host memory on A100 and B200. For one system, eligible synchronous packed graph replays can return energy, forces and virial this way on A100 through 768 atoms in fp32, mixed and fp64 and on B200 through 1,280 atoms in all three precisions. The host launch checks this setting on every call. The graph must be untiled and free of long-range terms. On SM100 through 1,280 atoms, an asynchronous ASE image-cell call requesting host-only energy, forces and virial may also write pinned host slots directly. Other asynchronous calls and explicit device destinations keep device outputs. |

</details>

<details>
<summary>Simulation drivers and external interfaces</summary>

| Setting | Effect |
| --- | --- |
| `PLUMED_KERNEL=path` | PLUMED kernel library for MD and PIMD biases. An explicit `PlumedBias(..., kernel=)` takes precedence. |
| `PLUMED_OPES=1`, `PLUMED_SYMFUNC=1`, `PLUMED_MPI=1` | Build switches of `build_tools/install_plumed.sh`: add PLUMED's OPES module, add its symmetry functions (`Q4`, `Q6`, ... with the `adjmat`, `volumes` and `clusters` modules; the `Steinhardt` CV oracle), or build with the MPI compilers. All off by default. |
| `TM_DET_SUM=0` | Use CUDA atomic per-system reductions for MD, relaxation and constraints. This changes repeatability. |
| `TM_PLUMED_MPI_KERNEL=path` | Enable the MPI test of shared histories and replica exchange, with a PLUMED kernel built with MPI and OPES. `MPIEXEC` selects the launcher (default `mpiexec`). |
| `PLUMED_MPI_DRIVER=path` | Enable the tests of native walkers that share a history, with a wrapper that runs `mpirun -np 2 plumed driver "$@"` from such a kernel. |
| `TM_IPI=path`, `TM_PIMD_MODEL=path` | Choose the reference i-PI executable and model for path-integral comparison tests. |
| `TM_MD_FUSED=0` | Use tensor operations for captured MD half steps. On SM100 this also disables direct initial mass and index uploads, native CUB reductions, joint step counter reset, fused status checks and standard logging for eligible single-system NVE runs up to 32,768 atoms. |
| `TM_MD_STRETCH=0` | Disable the automatic check for [collective motion](../guide/md.md#collective-motion) after frequent CUDA MD rebuilds or rollbacks. Deterministic mode also disables it. |
| `TM_BONDS_FUSED=0` | Solve [fixed bond lengths](../guide/constraints.md#rigid-water-in-md) and internal coordinates with tensor operations on the CPU and CUDA. |
| `TM_MD_GRAPH_NPT=0` | Run CUDA NPT barostat steps eagerly. |
| `TM_MD_GRAPH_SINGLE=0` | Run isolated MD steps eagerly between speculative CUDA chunks. |
| `TM_MD_GRAPH_STATE=0` | Run stateful CUDA MD components eagerly. |
| `TM_MD_GRAPH=0` | Disable CUDA graph replay of the MD integrator. |
| `TM_MD_MC_CHUNKS=0` | Synchronise Monte Carlo barostat runs on every step. |
| `TM_MD_OVERLAP=0` | Check every speculative CUDA MD chunk before its last force evaluation. By default, up to 8,192 atoms, the check runs during that evaluation while the skin leaves a margin. Runs with a callback always check first. |
| `TM_MD_PLAN_SAFETY=f` | Set the growth safety factor used to predict a speculative MD chunk (default 1.0 up to 256 atoms, on SM100 up to 8,192, then 1.5, with 1.15 for tuned fixed-cell runs below 1,024 atoms). |
| `TM_MD_REBUILD_CACHE=0` | Rebuild host neighbour-search and skin data on fixed-cell MD rebuilds. The default NVIDIA CUDA cache checks displacements directly in Cartesian coordinates. |
| `TM_MD_NVT_TUNE=0` | Disable automatic [fixed-cell NVT scheduling](../guide/md.md#fixed-cell-nvt) on SM100 with Langevin or Bussi. Enabled by default for eligible runs. Below 1,024 atoms the narrower automatic skin is only for fp64 models. |
| `TM_MD_NVE_TUNE=0` | Disable the automatic [sparse-output NVE schedule](../guide/md.md#sparse-output-nve) on eligible single-system SM100 runs. Explicit numeric skins bypass it. |
| `TM_MD_SYNC=n` | Maximum MD steps between host skin and finite-value checks (default 16 on CUDA below 100,000 atoms and on Metal, else 1). |
| `TM_PIMD_CENTROID=1` | Enable centroid-based candidate-pair lists for path-integral MD on CPU or CUDA. |
| `TM_PIMD_BIAS_OVERLAP=0` | On CUDA, compute a PLUMED bias after the model's results reach the host instead of while the device computes them. |
| `TM_PIMD_FUSED=0` | Take the ring-polymer half steps with tensor operations instead of one native loop on the CPU or one CUDA kernel. Read when a run starts. The trajectories agree to rounding. |
| `TM_PIMD_GRAPH=0` | Execute CUDA path-integral integrator steps eagerly. |
| `TM_PIMD_SYNC=n` | Maximum path-integral steps between host skin and finite-value checks (default 16 on CUDA, 1 on CPU). |
| `TM_PY_GRAPH_PAD=0` | Capture exact batch shapes for CUDA relaxation graphs. |
| `TM_PY_GRAPH=0` | Disable CUDA replay for the L-BFGS step and eligible cell filters. |
| `TM_REFILL_COST=r,b` | Set modelled relaxation refill and neighbour rebuild costs in milliseconds (defaults 2 and 2 on CUDA, 3 and 3 on the CPU). |
| `TM_REFILL_FAST=0` | Harvest completed relaxation structures immediately during refill. |
| `TM_REFILL_RULE=timed` | Base automatic relaxation refills on observed wall times. The default uses deterministic modelled costs. |
| `TM_RELAX_RESTRAINT_VIRIAL=0` | Exclude atom-pair restraint virials from variable-cell relaxation. The default includes them in the enthalpy gradient. |
| `TM_FIRE_PACKED=1` | Try one optimiser sum per ordinary distributed FIRE step. Rank zero selects the mode at setup. Default off. Standard FIRE only. See [the strain limit and fallbacks](../guide/relax.md#distributed-fire). |
| `TM_RELAX_LOCAL=0` | Disable automatic local evaluation for supported CUDA fp64 fixed-cell relaxations with a small mobile subset. |
| `TM_RELAX_SUBSPACE=auto` | Default. Use compact RFO and trust-region Hessian storage for fresh CUDA batches with float64 optimiser state, at least 512 padded rows per system and at least 144 MiB of padded Hessians. Otherwise keep dense storage. See [relaxation](../guide/relax.md). |
| `TM_RELAX_SUBSPACE=1` | Retain dense storage and use projected steps where eligible. |
| `TM_RELAX_SUBSPACE=compact` | Request compact storage for every eligible subspace, including CPU and smaller CUDA batches. |
| `TM_RELAX_SUBSPACE=0` | Diagonalise the dense model Hessian at every `RFO` and `TrustRegionQuasiNewton` step. The default solves each step in the subspace of the BFGS updates (the same step up to rounding). |
| `TM_TORCHSIM_QUAL_MODEL=path`, `TM_TORCHSIM_QUAL_STEPS=n` | Choose the trained test model and step count for torch-sim autobatching qualification. |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Allow older trusted mace-torch checkpoint formats with PyTorch 2.6 or later. The exporter sets this flag. |

</details>

<details>
<summary>CUDA memory and tiling</summary>

| Setting | Effect |
| --- | --- |
| `TM_AUTO_CKPT=0/1` | Unset for automatic CUDA checkpointing. Use `0` to disable it. Any other set value, including an empty string, forces checkpointing when eligible. |
| `TM_COUNTS_GRAPH=0/1` | Use stored (0) or counts-only (1) graphs in eligible large CUDA compute calls. By default a counts-only graph from 131,072 atoms: the search counts the neighbours and the engine finds them itself, without a stored list. |
| `TM_COUNTS_OFFLOAD=0` | Ignore prior host offload when choosing a counts-only graph. |
| `TM_COUNTS_REGEN=0` | Limit edge regeneration after offload materialisation to lazy tile lists. |
| `TM_DD_COUNTS=0/1` | Use stored (0) or counts-only (1) graphs for CUDA domain decomposition. By default, ranks that keep a cell list for edge regeneration (from 2^20 rows) store their edges when every such rank has room for them (36 bytes per edge plus 2 GiB), and use counts-only graphs from 2^21 rows or when any rank lacks room. |
| `TM_ENGINE_RESERVE=0` | Disable reservations for memory needed by MD and relaxation alongside the CUDA engine. |
| `TM_H_ALLOC=1` | Use `cudaHostAlloc` or `hipHostMalloc` for pinned offload buffers. |
| `TM_H_CHUNKED=0`, `TM_H_CHUNK_KB=n` | Disable CUDA chunked host-offload registration or choose its chunk size in KiB (default 128 MiB). |
| `TM_H_COPY_BLOCKS=n` | Set CUDA or HIP row-copy thread blocks during host offload (default 16). |
| `TM_H_OFFLOAD=0/1` | Disable (0) or force (1) CUDA host offload of tiled layer inputs. Automatic mode checks device and host memory. |
| `TM_H_PREFETCH=0` | Fetch CUDA or HIP offload data immediately before each tile executes. |
| `TM_H_STREAM_FWD=1` | Opt into streaming eligible tiled CUDA or HIP forward outputs to pinned host memory with host offload. The next convolution fetches sender rows from there. Default off. Extra transfers can slow the calculation. |
| `TM_HK_PROGRESSIVE=0`, `TM_HK_CHUNK_MB=n` | Disable progressive registration of host-keep buffers or choose the registration chunk size in MiB. |
| `TM_HK_SYNC=0` | Prepare large pinned host-keep buffers in the background. |
| `TM_HOST_RANKS=n` | Set the number of local ranks sharing host memory for CUDA halo offload. The default comes from the launcher. |
| `TM_KEEP_REGEN=0` | Prioritise keeping extra layers over retaining regenerated edges. |
| `TM_RELAX_FUSED=0` | Take L-BFGS, FIRE and FIRE2 steps of small CUDA systems, with a fixed cell or `ExpCell`, with tensor operations instead of one kernel. Runs with fixed bond lengths or internal coordinates always do. |
| `TM_LBFGS_COMPACT=0` / `=1` | Compute L-BFGS steps from the two-loop recursion, or from the compact form at every precision and on every device. The compact form is the default for fp64 on CUDA. |
| `TM_LBFGS_LEAN=0` / `=1` | Select the in-place L-BFGS history update. Its automatic threshold is 100,000 rows. |
| `TM_MD_EMPTY_CACHE=0` | Keep torch's cached neighbour-search blocks after large CUDA driver rebuilds. |
| `TM_MD_REGEN=0/1` | Set regenerated-edge graphs for large CUDA MD and relaxation rebuilds. Default selection depends on atom count and memory. |
| `TM_MD_RESERVE_STEPS=n` | Reserve memory for n speculative MD steps on large CUDA batches (default 0). |
| `TM_NL_BYTES_PER_EDGE=n` | Estimate n bytes per edge when retaining workspace beside a large neighbour list (default 64). |
| `TM_NL_RELEASE=1` | Release engine workspace before large neighbour-list rebuilds (from 2²⁰ atoms). |
| `TM_OPT_RELEASE=0` | Keep engine workspace during the first large CUDA optimiser step when engine reservation is disabled. |
| `TM_REBUILD_LEARN=0` | Ignore prior post-rebuild allocation failures when choosing whether to release workspace. |
| `TM_REGEN_ONCE=0/1/2` | Control CUDA edge materialisation on fully tiled counts-only graphs. Choose never (0), when memory permits (1, default), or always (2). The edges take 5 bytes each and stay for the later calls on the same graph, such as the MD steps between two neighbour lists. |
| `TM_TILE_ATOMIC=0` | In tiled CUDA calls, write each edge's input gradients to memory (or compute them again per sending atom where they do not fit) and sum them, like the forces, over a sorted list of every tile's senders. By default the receiver pass of the convolutions and the forces of a tile add to the senders directly with atomic additions, as calls without tiles do, which takes less time and memory. The last bits then vary between runs. `TM_DETERMINISTIC=1`, an explicit `TM_CONV_GHBUF`, offload to host memory, checkpointing and models with exact radial weights or radial attention keep the sums over lists, as does HIP. `memory_report()["tile_atomic"]` is 1 where the direct additions run. |
| `TM_TILE_BASIS=0` | In tiled CUDA calls, run the first layer's convolution with the kernels of the other layers. By default a tile takes the first-layer basis path (`TM_CONV_BASIS`) like a call without tiles, which takes less time. Its products use the tile memory of the convolution's output. Alchemical weights, a domain that fits in one tile (it runs as a call without tiles) and models that do not qualify for the path keep the general kernels. `memory_report()["tile_basis"]` is 1 where the tiles of the last call took it. |
| `TM_TILE_DEV_KEEP=0` | Disable extra device retention of tiles outside the host-keep budget. |
| `TM_TILE_GROW_SHARE=x`, `TM_TILE_REGROW_SHARE=x` | Set fractions of estimated and measured headroom for CUDA tile growth (both default 0.9). |
| `TM_TILE_GROW=0` | Keep initial CUDA tile sizes within the planner's 15% margin. |
| `TM_TILE_HOST_FRAC=f` | Set the fraction of tiles copied to host within the safety budget. |
| `TM_TILE_HOST_MB=n` | Set the automatic host-keep budget in MiB, bounded by available process memory. |
| `TM_TILE_HOST_SHARE=f` | Set the share of available host memory budgeted for tile values (default 0.25). |
| `TM_TILE_HOST=0/1` | Disable (0) or request (1) keeping tiled CUDA intermediate results in pinned host memory. On HIP set `engine.tile_host_keep`. Automatic mode follows the pinned-memory budget and safety margin. |
| `TM_TILE_KEEP=0/1` | Force replay (0) or retention (1) of tiled CUDA layer values. The default is automatic: layers keep their values on the GPU where memory allows. Where it does not, a first layer on the fast path of `TM_TILE_BASIS` is computed again, tile by tile, before its backward pass, and other layers use host memory (`TM_TILE_HOST`). With MACE-MPA-0, computing the first layer again takes 6 to 8% more time and 60% less memory than keeping it. `memory_report()["tile_layers_again"]` counts such layers. |
| `TM_TILE_LAST=0` | Run a tiled CUDA call's last layer over all tiles in the forward pass and replay it in the backward pass, as the other layers. By default a call with gradients runs each tile of that layer forward right before its backward, because nothing else needs its values, and so computes them once without keeping them. Results are the same bits. `memory_report()["tile_layers_once"]` is 1 where this applies. It does not in long-range models or on HIP. In a domain, the halo exchanges of that layer's input and of its gradient then both overlap its interior tiles (`TM_HALO_OVERLAP`), half of them each. |
| `TM_TILE_LOCAL_IDS=0` | Store global edge IDs in lazy CUDA tile lists. |
| `TM_TILE_RESERVE_GB=x` | Set the first-call tile growth reserve in GiB (default 1). |

</details>

<details>
<summary>CUDA compilation and kernels</summary>

The SM80 forward schedule can process one 32-channel group across a tile of 128
receivers for 1,024–32,768 atoms in fp32 and 2,048–32,768 atoms in fp64.
It requires a complete ordered spline graph with 128 channels, ten paths, 40 output components per channel
and one warp per group. It requires automatic tuning and floating-point atomics.
Mixed precision, split kernels, halo exchange, tiling, checkpointing, repeated weights
and alchemical inputs retain the general schedule. Setting `TM_FWD_CPT=1` explicitly
keeps the original grid for this comparison. This does not change the spline grid.

For SM80 fp64, the forward tile grows to 2,048 receivers at 8,192–32,768
atoms when the mean number of directed edges per atom (including skin) is
32–64 for one prepared species or 64–100 for three. The other conditions
above still apply. `TM_DEBUG=1` prints the row count on launch or capture.

SM86 uses 2,048 receivers per forward tile in fp32 and default mixed precision.
The other exclusions above still apply. Both passes use these inclusive limits
on the mean number of directed edges per atom, including any skin. The wider
ranges on smaller fp32 graphs accommodate ASE neighbour lists. Other species
counts keep the general schedule.

| Precision | Atoms | One prepared species | Three prepared species |
|---|---:|---:|---:|
| fp32 | 216–511 | 32–74 | General schedule |
| fp32 | 512–1,023 | 32–74 | 64–116 |
| fp32 | 1,024–4,095 | 32–64 | 64–104 |
| fp32 | 4,096–65,536 | 32–64 | 64–100 |
| Default mixed | 8,192–65,536 | 32–64 | 64–100 |

The ordered forward kernel can process two receivers per warp using
the receiver’s fp32 spline coefficients.
Each half warp covers 16 channels of one receiver and loads up to 16
edge records together. It keeps the last valid spline row in registers
across consecutive lookups and evaluates each distance separately.
If this kernel spills or is unavailable, fp32 uses the 32-channel slab
kernel and mixed precision retains the linear grid with compact rows. `TM_DEBUG=1` prints `SM86 slab grid`
on launch or capture and `SM86 spline row reuse` with `channels=16`
for the half-warp kernel.
To retain the linear grid, set `TM_FWD_CPT=1` for fp32 or `TM_FWD_CPT=2`
for mixed precision before starting the process.

In the same SM86 size, density and species range, the atomic spline
receiver can split edges into two groups with 32-edge stages in fp32
and default mixed precision. For one prepared species at 216–511 atoms,
the ordered fp32 receiver uses one group when the mean degree including
skin is at most 48. Setting `TM_MX_H16` explicitly disables
both SM86 mixed schedules. Use `TM_MX_H16=2` for the compact forward
and original receiver, or `TM_FWD_CPT=2` alone for the compact forward
with automatic receiver scheduling.
The register-resident K kernel can reuse the forward permutation to
visit edges in spline row order. For one species, each edge group uses
four 32-thread blocks across tiles of 2,048 receivers. For three species
it uses two 64-thread blocks across tiles of 512 receivers.
`TM_DEBUG=1` prints `SM86 receiver slabs` with the channel count and
`SM86 ordered receiver` when using the permutation.
If the permutation is absent, `TM_CONV_ORDER=0` is set or the ordered
kernel is unavailable or spills registers, the receiver keeps list order.
One species then uses one 128-thread block per edge group. Three species
retain two 64-thread blocks per group.
Both schedules require the untiled 128-channel, ten-path shape
above with 16 harmonics and eight edges per batch. Halo,
alchemical, checkpointed, repeated-weight and split receiver kernels are
excluded. Set `TM_RECV_STAGE=32` explicitly to retain one block per atom
in this range. The receiver and forward overrides are independent.

On a 108-SM A100, the automatic 128-channel joint receiver can reuse
the forward spline order on eligible single-system graphs. This covers
192–768 atoms with 32–96 stored edges per atom on average in fp32 and
mixed precision, and 4,096–65,536 atoms with 32–128 edges per atom in
fp32. Short rows use parallel slices of each receiver. Large graphs use
one block per receiver. Gradients retain the original edge indices.
Floating-point summation order can change. Deterministic mode and explicit
receiver schedules keep their existing order. Set `TM_SM80_SORTED_RECV=0`
before loading the model to disable both variants.

On a 108-SM A100, the first convolution can reuse spline locations when
computing the gradient of a single fp32 system with one or three species.
It needs 192–431 atoms, 32–96 stored edges per atom on average, and
locations from the same spline table and full graph for the current
positions. The reverse pass keeps the original edge order. Set
`TM_SM80_BASIS_LOC=0` before loading the model to disable this choice.

Single-system fp32 calculations with 4,096–65,536 atoms on SM80 can
specialise the existing SIMT linear kernels for fixed channel counts.
This preserves their reduction order and the normal cuBLAS cutoff.
Set `TM_SM80_LARGE_LINEAR=0` to disable this extension.

For 64–255 atoms with 32–128 directed edges per atom on average, SM80
mixed linear layers can specialise the 128-column calculation. A row
mask handles the tail of each species segment. The kernel retains the
same partitions of the inner dimension and the same summation order.
From 192 atoms at up to 96 edges per atom, unsplit products with nonempty terms can prefetch
16 input channels per stage into shared memory.
On single-system fp32 calls with 64–768 atoms, eligible 128-column products
also use masked final tiles. Unsplit products can prefetch their inputs at any
size in that range. Set `TM_SM80_SHORT_LINEAR=0` before loading to disable
both the mixed and fp32 schedules. This also disables staging of unsplit
fp32 basis projections with 192 columns from 192 atoms or 64 columns
from 384 atoms, through 768 atoms in either case.

On a 108-SM A100, eligible fp32 graphs through 768 atoms can also share
spline lookup with geometry (`TM_GEOM_STAGE=0` disables staging) and
combine both readout passes with the density gradient (`TM_RO_FB=0`
keeps the passes separate). The extended geometry path requires 32–96
stored edges per atom on average. Both changes can affect rounding.

Eligible 128-channel contractions on a 108-SM A100 assign a full block
to each density row and can skip the element lookup for a single weight
slot. The final contraction can combine input scaling with the readout
and density derivative on a single system of 64–768 atoms. For a
16-channel hidden readout, the two passes share a tile of weights in
shared memory. These fp32 and mixed-precision schedules can change
rounding. Set `TM_SM80_TREE=0` before loading to disable them. Explicit
density, readout and atomic settings retain the previous schedules.

On a 108-SM A100, single-element mixed spline graphs with 32–64 stored
edges per atom can use 64-row tiles for the 64-by-128 basis projection
and its transpose at 128–288 atoms. The ten-path 128-channel message
can use compensated split-fp16 products from 192 atoms in reverse and
216 atoms in the forward pass, through 255 atoms. The forward pass
accumulates the correction terms separately. From 224 through 288 atoms
the forward message can use 64-row tiles. For 256–512 atoms the two
projections that share the same input can share a kernel launch while
retaining separate output buffers and summation orders. These choices can change
rounding. Set `TM_SM80_MIXED_PRODUCT=0` before loading to opt out.
Explicit short-linear tuning also disables this crossover.

On SM100, `TM_SM100_MIXED_PROJECTION=0` keeps split FP16 for the shared
scalar and vector projection. The default uses compensated TF32 in both
directions on eligible mixed spline calls above 1,024 atoms. The map has
one 128-channel scalar block and one 128-channel vector block on both
sides, with one matching path per block. The graph must contain one
structure with multiple species. Small graphs, tiles, halos, repeated
weights, alchemical evaluation and checkpointing keep their existing paths.
Set the switch before loading. Explicit `TM_MX_LIN` settings take precedence.
Setting `TM_MX_BN` also disables the automatic projection, even if the
requested tile width matches the one the engine would have selected.

On SM80 (A100), the default mixed linear schedule can use the large-graph path from
256 atoms, including the corresponding readout choice. Above 64 directed edges per
atom on average, eligible forward products still use it up to 80 edges per atom and
reverse products up to 128. Others keep the small-row path through 768 atoms. Eligible products use compensated tensor cores.
Setting `TM_LIN_SMALL_N=768` restores the previous mixed cutoff. Explicit linear tuning
settings disable the automatic crossover. The fp32 and fp64 linear cutoffs are unchanged.

For 48–96 atoms with 32–64 edges per atom on average, SM80 can assign one
channel per lane in an eligible 128-channel mixed forward convolution. The
layer needs ten paths, 40 output components per channel, compact spline
rows and the ordinary untiled graph with automatic forward settings and
atomic reductions. This excludes halo exchange, alchemy, repeated weights,
checkpointing and split passes. A missing or spilling specialised kernel
leaves the regular schedule in use. `TM_FWD_CPT=2` explicitly requests two
channels per lane where supported.

From 1,536 atoms, SM80 mixed linear layers can reuse activations across 128
columns per warp. The automatic schedule must already select a 128-column tile,
which requires at least two blocks per streaming multiprocessor across the
layer. Each term must have 128 input channels and each segment 128 outputs.
A folded division, halo exchange, alchemy, repeated weights, row tiling or
checkpointing disables this choice. It also requires the default atomic
reductions and automatic linear, mixed and basis settings.
`TM_DETERMINISTIC=1` retains the existing deterministic path.

On an A100 with 108 streaming multiprocessors, eligible mixed-precision
graphs can use the first-layer basis at 128–288 atoms for one species
and 192–288 atoms for three. For fp32 the usual 200-atom floor can drop
to 128 and 180 atoms respectively. A 148-SM B200 can use the mixed
single-species path at 208–296 atoms. These paths need a single system
with 128 channels, a 64-column hidden basis and a compatible folded
linear map. Mixed precision requires the 1,794-column spline layout.
The supported ranges are 32–64 stored edges per atom on average for
one active species and 64–96 for three. The folded calculation can
change rounding. An explicit basis minimum takes precedence.

The SM80 first-layer mixed basis products have a separate schedule from 512 active
rows. Each output must have one term and all segments in a launch must have the
same reduction and output dimensions. Eligible pairs of dimensions are 64 × 128,
192 × 128, 128 × 64 and 128 × 192, plus 128 × 128 through 768 total atoms.
The kernel uses the default 32-wide scaling and rounding correction. Explicit
linear, mixed or basis tuning selects the general kernel. For comparison,
`TM_MX_BASIS_MIN=300` keeps the usual basis threshold while disabling this
specialisation. Set it before starting the process.

With automatic settings, CUDA fp32 spline convolutions can use a joint angular
receiver on an untiled single system below 2,048 atoms with 2–12 atoms per
streaming multiprocessor and at least 32 edges per atom on average. SM80
keeps its previous range starting at two atoms per streaming multiprocessor
without the upper limit of 12.
Below two atoms per streaming multiprocessor, the same kernel can run
from 64 atoms on complete two-species graphs with 128 channels, 40 output
components per channel and 80–128 stored edges per atom on average.
That extension requires the default forward tuning with spline locations
and ordering enabled.
This requires the supported ten-path coupling and a spill-free compiled kernel.
It excludes halos, alchemical and repeated weights, checkpointing and deterministic
calls. An ordered receiver takes precedence. Explicit `TM_CONV_ATOMIC=1` disables
this small joint schedule.

On a 108-SM A100, the joint fp32 receiver can split a single-species
row among three blocks at 216–288 atoms with 32–64 stored edges per
atom on average. The grid size and edge stride are selected together
each time the graph changes. This requires the full 16-column gradient
and the default 128-thread receiver.

The short basis can reduce the angular gradient from 16 columns to four.
The A100 fp32 single-species path prefers this layout through 216 atoms.
The B200 mixed path uses five blocks at 223–236 atoms and two elsewhere
in its short range. With automatic CUDA 13 settings the forward
convolution can use two warps above 222 atoms.

SM100 can also use compact gradients in mixed precision and fp32.
The general extension starts at three atoms
per SM and covers 32–128 edges per atom on average through 2,047 atoms.
It uses two blocks per receiver, or four above 96 edges per atom from
just above four atoms per SM to 1,023 atoms. From 2,048 atoms, eligible
rows use one block, up to 128 edges per atom below 24 atoms per SM and
96 above. The joint kernel requires a single
untiled system and a compatible fused first convolution. Explicit tuning
or an additional writer to the harmonic gradient can select the fallback.

On SM80, automatic fp32 and mixed forward convolution can reuse the
radial weight times the sender feature across angular outputs. This
normally requires a complete single system with at least four atoms per
SM, 32–128 edges per atom on average, 128 channels, 16 harmonics, ten paths
and 40 output components per channel. Mixed precision requires a
1,794-column table. Explicit forward tuning, deterministic execution
and split, tiled, halo or checkpointed views retain their own paths.
Set `TM_FWD_CPT=1` for fp32 or `TM_FWD_CPT=2` for mixed precision to
compare the original reduction at the corresponding lane width.

With mixed precision, SM80 can also use this forward calculation from
128 atoms up to four atoms per SM (exclusive) at 32–96 edges per atom
on average. It normally splits the forward work four ways. The joint backward
pass can also split a row across four blocks if the compact gradient
is available. From 160 atoms through two atoms per SM, with at most 64 edges per atom on
average, the full-stride angular adjoint can use two blocks per row
when the engine has seen just one species. This schedule uses 16
harmonics and 128 threads. Set `TM_SM80_SHORT_CONV=0` before loading to disable
these extensions. Changing the split can change floating-point rounding.

On a 108-SM A100, the short forward pass can reuse spline coefficients
over consecutive edges in an interval. At 128–431 atoms, eligible fp32
graphs with 32–96 edges per atom split the ordered rows into contiguous
slices. In mixed precision at 192–512 atoms and 32–64 edges per atom,
each warp handles 32 channels of an entire row using the fp32 table.
Both paths respect the `TM_SM80_SHORT_CONV=0` opt-out and leave explicit
forward splits and calibrated schedules unchanged.

For these SM80 calls, the forward kernel can stop at the first inactive
edge in each sorted row. It keeps the original order of active edges
and checks every entry in rows longer than 256 edges. The ordinary
scaled kernel handles missing permutations, spline tables too large for
the 24-bit sorting key and register spills. Set `TM_SM80_FWD_TRIM=0`
before loading to compare against that kernel.

For the automatic SM100 ordered forward pass, let `r` be atoms divided by SM
count. Eligible graphs have 32–128 edges per atom on average (at most
`TM_CONV_ROW_LIMIT`). The layer uses 128 channels, 16 harmonics, ten paths and 40 outputs per channel.
Mixed precision requires the 1,794-column table. The schedule requires
CUDA 13 paired kernels, a single complete graph, ordered spline records
and the default floating-point atomic path.

| Range | Ordered forward kernel |
| --- | --- |
| `2 < r <= 4` | One block per receiver shares groups of 32 edge records. |
| `4 < r < 24` | Two channels per lane, except for the next row. |
| `6 < r <= 8`, up to 64 edges per atom | One block per receiver shares groups of 32 edge records. |

Other sizes, unavailable kernels and explicit tuning keep the existing
selection rules. Use `TM_DEBUG=1` outside the timed loop to verify selection.

The SM80 joint fp32 spline receiver can load each 16-harmonic row as
four aligned vectors. It uses 128 channels, 128 threads, a 32-edge
stage and eight reduction slots. The sender stride is fixed inside
the edge loop. Explicit receiver tuning and deterministic execution
keep their existing paths. The usual spill check still applies.

The dense binary schedule uses the mean number of stored edges per atom,
including skin edges, from 80 through 128. It requires two prepared
species, one complete untiled system, a 128-channel ten-path fp32 spline
convolution with 40 output components per channel, automatic receiver
settings, floating atomics and ordered local spline records. Halos,
alchemy, checkpointing and repeated weights exclude it.

- SM80 can use the 128-row forward slab grid from 896 atoms. The ordinary
  fp32 threshold remains 1,024.
- SM100 can use ordered forward pairs above six through twelve atoms per
  SM. Above six and below eight atoms per SM, eligible 128-thread atomic
  receivers with 32 staged entries can use four edge groups instead of eight. The compact receiver schedule above takes precedence.
  At eight the ordinary schedule already uses four.

With automatic receiver settings, fp32 and mixed spline convolutions on SM80 can use two blocks
per receiver at 4–12 atoms per streaming multiprocessor and 32–64 edges per atom on average.
The upper bound rises to 96 for the small fp32 joint angular receiver.
This requires 128 channels, 16 harmonics, floating-point atomics, 32 staged edges and eight
edges per barrier. An explicit `TM_RECV_STAGE=32` keeps the same staging size and disables
this split. In fp64, the two-block schedule applies to eligible ten-path convolutions with
128 channels, 16 harmonics, 128 staged edges and eight edges per barrier. It requires at
least four atoms per SM, at most 768 atoms in total and 32–96 edges per atom on average.
Setting `TM_RECV_STAGE=128` disables this fp64 choice. These SM80 schedules require
automatic floating-point atomics and an untiled graph without a halo, alchemy, repeated
weights or checkpointing. `TM_DETERMINISTIC=1` disables them.

At 256–768 atoms, eligible mixed SM80 products with 128 inputs and outputs per term
and 64-column tiles use each warp across the tile. This avoids repeating the row scaling
and splitting in two warps. The same automatic settings and graph restrictions apply.
Eligible 128-channel fp32 and mixed atomic spline receivers share the cubic evaluation
between the value and derivative and issue one warp atomic for the gradient components.

For fp32 matrix products with 128 inputs and outputs per term, automatic SM80 settings can
omit bounds checks at 256–768 atoms if every species range fills its row tiles. This requires
the same graph and atomic settings as the mixed crossover. Setting `TM_LIN_SMALL_CTA=2`
disables this specialisation. SM100 with CUDA 13 or later can process 64 columns per block
at 512–1,024 atoms when all species ranges fill 64-row tiles, the reduction uses one group
and enough blocks remain to cover the GPU. Both paths require prepared weights for
transposed products and exclude tiling, halos, alchemy, repeated weights and checkpointing.

| Setting | Effect |
| --- | --- |
| `TM_ADD_BWD2=0` | Write the two input gradients of a CUDA add in separate launches. |
| `TM_ATT_ALIAS=1` | Reuse attention edge weights as their gradient buffer on CUDA, subject to compatible passes and `TM_ATT_OVW`. |
| `TM_CONV_BWD_FUSE=0` | Default 1. In the CUDA convolution backward, the basis path's kernel (the first layer's convolution where it takes that path, `TM_CONV_BASIS`) turns each edge's harmonics and distance gradients into its dE/dvec itself, instead of writing them for the dE/dvec pass; `=2` does the same in the layer-2 receiver kernels too (slower on an A100: the per-edge gradient work in their inner loop costs more than the rows it saves; with the per-warp atomics each warp adds its 3 dE/dvec values from staged harmonic gradients). `=0` keeps the rows' path (the previous bits; the change is at rounding level), `=2` is opt-in and not recommended. `TM_DETERMINISTIC=1` stays reproducible. |
| `TM_FWD_CPT=1/2/3` | Force forward channels per thread where the channel count permits. On SM100, the automatic unstaged fp32 spline path can use two channels per thread and schedule 2,048 receivers at a time. This requires 128 channels, non-scalar inputs, 40 output components per channel, one of the size ranges below, one warp per slab, no path split, halo or alchemy and a spill-free kernel. From 24 atoms per SM the large-graph rule applies. The ordered schedule above covers eligible fp32 and mixed layers below 24 atoms per SM. Tiled calls and repeated weights keep their existing schedules. Setting this variable or `TM_CONV_FWD_BOUNDS` disables this automatic variant. The small four-warp schedule below also uses two channels per lane and respects both overrides. |
| `TM_SM80_BASIS_STRIPE=0` | Keep the original forward block order for three-element SM80 views with 2,000–16,383 rows. Set before loading. |
| `TM_CONV_BASIS_SEG=0/1` | Disable or enable grouping first-layer basis edges by sender element. For 16 harmonics and 64 basis columns, the grouped forward kernel puts receivers with the same sender element in each block from 2,000 rows on SM80 (three active elements) and SM100 (multiple active elements). On SM100 with default atomic reductions, complete 128-channel graphs with one or three elements, 32–128 edges per receiver on average and at least three receivers per SM can use a specialised basis scan below 2,000 rows. Three elements use grouping. In fp32 and mixed, three-element graphs can start at two receivers per SM with 32–128 edges per receiver. One, two or four warps split each reverse scan over disjoint edges. The grouped backward kernel requires fused vector gradients. On SM80 with three elements, the automatic fp32 and mixed schedules also group eligible full graphs from four rows per SM below 2,000 rows, and use grouped reverse scans from 2,000 through 48 rows per SM at 32–128 edges per receiver. The original grouping from 16,384 rows still applies. On SM100 with CUDA 13, the grouped fp32 kernels pair harmonic accumulations in fp32 and mixed runs. |
| `TM_CONV_FWD_BOUNDS=n` | Set the occupancy launch bound for specialised CUDA forward convolutions (normally 4 blocks in fp32 and 2 in fp64). For eligible ten-path mixed layers on B200, automatic tuning omits the bound on the unpaired forward kernel to avoid a compilation retry. The paired kernel keeps its own bound. Use 0 to omit the configurable bound. |
| `TM_CONV_GHBUF=0/1` | Disable (0) or request (1) buffering of per-edge input gradients on CUDA. Automatic selection depends on free memory and checkpointing. `TM_CONV_GHBUF_MIN` and `TM_CONV_GHBUF_SUB` tune eligibility and subdivision. |
| `TM_CONV_GHSKIP=0` | Store and sum the zero gradient rows of skin edges outside the cutoff in CUDA's buffered convolution. |
| `TM_CONV_FIXED` | With `TM_DETERMINISTIC=1` or `TM_CONV_ATOMIC=0`, select per-edge input-gradient rows (`0`) or fixed-point sums (`1`). The default is `0` for fp32 and `1` for fp64. The fp32 option is experimental and requires an eligible untiled JIT receiver. Mixed precision, halo exchange and weighted repeated graphs keep their existing paths. |
| `TM_CONV_L0=0` | Use the general kernels for the first CUDA convolution instead of those for scalar inputs. |
| `TM_CONV_LOC=0` | Recompute spline lookup locations in each specialised CUDA convolution. This also disables direct ordered reads in the SM100 paired fp32 and mixed forward kernels. |
| `TM_CONV_ORDER=0` | Walk each atom's edges in list order in the CUDA convolution forward. The default walks them in spline-table order, so neighbouring edges read neighbouring table rows (rounding-level change). |
| `TM_CONV_ROW_LIMIT=n`, `TM_CONV_ROW_SPLIT=n` | On SM100 in fp32 and mixed precision, the longest average neighbour list that keeps the fast convolution schedules (default 128 edges per atom below 24 atoms per SM, which is 3,552 on B200). Other graphs use 96. The skin counts except where `TM_SKIN_ROWS` leaves it out. `TM_CONV_ROW_LIMIT=96` turns the longer lists off. `TM_CONV_ROW_SPLIT` sets the receiver split for rows above 96 edges in graphs below 2,048 atoms (default 2). From just above four atoms per SM to 1,023 atoms these rows always use four. |
| `TM_CONV_SPLIT=0/1` | Disable (0) or force (1) split CUDA convolution passes. Automatic fp64 sender splitting begins at `TM_CONV_SPLIT_MIN` (4096 atoms). `TM_CONV_SPLIT_REGS` sets the minimum register count. `TM_CONV_SPLIT_PASSES` and `TM_CONV_SPLIT_K` choose passes and groups. `TM_RECV_NARROW_L0` includes scalar inputs in narrow receiver passes. |
| `TM_ENERGY_FUSE=0` | Use separate CUDA kernels for readout and energy terms. |
| `TM_FWD_J=1/2/4`, `TM_FWD_JW=n` | Choose 1, 2 or 4 CUDA warps per node and channel slab. Without either override, eligible SM80 128-channel spline calls use four warps at 320–768 atoms in fp32. In fp64 they use two instead of one above four atoms per SM through 768 atoms. This requires floating-point atomics, non-scalar inputs and no halo, tiling, alchemy, repeated weights, checkpointing or path split. Eligible SM100 convolutions with 128 channels normally use one warp per slab at 3–8 atoms per SM and 32–64 edges per atom on average. Above four and through six atoms per SM, the four-warp fallback applies when the ordered schedule above is unavailable. This requires ordered spline records, 40 output components per channel, non-scalar inputs, floating-point atomics and no halo, alchemy or path split. The fp32 kernel must be available without spills. `TM_FWD_JW` sets the automatic warp target per SM (40 fp32, 32 fp64). Both settings respect the per-block shared memory limit. A split that exceeds it uses one warp per slab. |
| `TM_FWD_STAGE=0/1`, `TM_FWD_SB=n`, `TM_FWD_PF=0/1` | Use the previous (0) or the staged (1) CUDA forward convolution generator. By default fp64 uses staging. Except for the four-warp schedule above, SM100 also stages eligible compact mixed spline layers with two channels per thread at 3–8 atoms per SM and 32–64 edges per atom on average. This requires 128 channels, non-scalar input, 40 components per output channel, floating-point atomic mode, no path split, halo or alchemy, and automatic forward and compact spline settings. Setting STAGE explicitly selects the general generator. On SM100 the automatic fp64 schedule can use two channels per thread for 128 channels, 40 output components per channel and ten paths, with up to 16 bytes of local storage per thread. Eligible large mixed layers on SM100 with CUDA 13 can pair the final multiply-adds without changing the summation order within a channel. See [B200 timings](../performance.md#single-call-timing-on-b200) for a mixed-precision comparison. SB sets the edges staged per chunk (4 to 32, default 16, halved while a block's coupling rows exceed 48 KB). PF=1 loads the next edge's coefficients during the current one. |
| `TM_GRAPH_MAX=n` | Set the exclusive atom limit for automatic CUDA graph replay. The usual limit is 1280. With both graph options unset, extended replay starts on the fifth use of a compatible key from 1280 atoms through 4096 atoms in fp32 and mixed on SM80, or through 36 atoms per SM in mixed on SM100. This requires a single system, static device buffers, a versioned topology, at most 96 edges per atom on average, and no tiling, node energies, additional inputs, long-range term or halo. With internal shifts, extended replay requires SM80 and an image cell buffer. In that case the limits are 2048 atoms in fp32, or 48 atoms per SM and 128 edges per atom on average in mixed. An explicit limit disables this extension. |
| `TM_LIN_DIV=0/1` | Keep CUDA density normalisation (`node_div`) as its own pass (0) instead of folding it into the linear layer before it, or fold only its forward pass (1). On B200, eligible folded fp64 products share each row's reciprocal within a warp on complete tiles from 4,096 atoms. |
| `TM_LIN_COMPOSE_DIV=0`, `TM_CONV_BASIS_ELEM=0`, `TM_SYMCON_DIV=0` | CUDA, MACE-MPA-0's density blocks: keep the first message linear (with its folded `node_div`) separate from the skip linear after it, keep a per-element linear out of the conv basis, or run the `node_div` backward as its own pass instead of in the symmetric contraction's backward. The SM100 density tree uses one block per atom for 128 channels in all three precisions unless readout is fused. With OpenMP, composition can run in parallel over at least eight elements when a path needs at least 8,388,608 multiply-adds. |
| `TM_LIN_COMPOSE=0` | Keep a plain CUDA linear separate from the linears that read it. By default the product is composed into them, which can change rounding. |
| `TM_LIN_EMBED=0` | Evaluate the linear of the species embedding as a matrix product instead of a table with one row per species. |
| `TM_LIN_NARROW=0/1` | Select the CUDA small-row kernel for narrow linear layers. |
| `TM_LIN_SMALL=0/1`, `TM_LIN_SMALL_N=n`, `TM_LIN_SMALL_CTA=n`, `TM_LIN_SMALL_RM=2/4`, `TM_LIN_SMALL_KCD=1/2` | Select the small-graph CUDA linear kernel. The usual automatic limits are 768 atoms for fp32 and 512 for fp64. On SM100 with floating atomic reductions and automatic matrix settings, ordinary fp32 linears with 128 channels in every input and output block can use the small kernel through 1,024 atoms. Set `TM_LIN_SMALL_N=768` to compare with the usual cutoff. This override also disables automatic tile specialisations. With automatic settings on SM100, eligible mixed layers use compensated tensor-core products from 512 atoms for graphs with at most 64 edges per atom on average, or 769 atoms for denser graphs. With floating-point atomic reductions, a padded mixed layer at 512–768 atoms can instead switch on the reverse pass through 128 edges per atom and on the forward pass through 80. At 65–80 edges per atom, three-element graphs with one system can start at 256 atoms and at least two rows per SM. The count includes skin edges. Eligible fp64 layers from three atoms per SM can omit bounds checks for complete 128-channel tiles with one K group and prepared weights. With CUDA 13 or later, automatic SM100 fp32 settings can pair columns on small 128-channel tiles with four or eight rows per thread. Eligible unscaled fp32 products guard partial final tiles with one or two K groups. Automatic mixed linears with 128 inputs and outputs can specialise one or more terms through 1,024 atoms. Explicit tuning selects the general kernel. CTA, RM and KCD tune block occupancy, rows per thread and splitting. |
| `TM_LIN_TC5=0/2`, `TM_LIN_TC5_N=n` | fp32 linear layers on data-centre Blackwell cards (B200, GB200, B300, GB300) with their tensor-core instruction `tcgen05.mma`: 0 off, 2 at any size. By default from `TM_LIN_TC5_N` atoms (512). The kernels are compiled at run time and need NVRTC with the card's `sm_100a` or `sm_103a` target. Without it, or with `TM_LIN_TC` or `TM_LIN_BIG` set, the other fp32 kernels run. Set before loading the model. [Accuracy](../accuracy.md#fp32-linear-layers-on-data-centre-blackwell) |
| `TM_LIN_TC=3` | Compute the eligible fp32 linear layers on SM80 (A100, A30) and SM100 (B200) from [split fp16 products](../accuracy.md#split-fp16-linear-layers) above 1,024 atoms, on a B200 in place of `tcgen05.mma`. A whole A100 (108 streaming multiprocessors) does so by default, and `TM_LIN_TC=0` turns it off. The species embedding and the exact readout stay in fp32. Channel counts must be multiples of 32. Tiles, halos, checkpointing, alchemical or repeated graphs and tuning overrides can prevent it. Set it before loading the model. It changes rounding and stores a packed copy of the weights. |
| `TM_LIN_TC=0/1/2`, `TM_LIN_TC_CHAIN=1/2/4` | Use compensated TF32 (3xTF32) tensor-core linears in CUDA fp32: 1 above the small-graph cutoff on eligible layers, 2 at any size. 0 disables these products. With the variable unset, an A100 takes the split products above instead, and a smaller SM80 card (A30, or a part of an A100) can select TF32 for 128-channel fp32 spline layers with folded density scaling, one system, one prepared species, 4,096–65,536 atoms and 32–64 edges per atom including padding. Explicit linear tuning, deterministic mode, tiling, halos, alchemical inputs, repeated weights and checkpointing keep the ordinary path. CHAIN sets the accumulation-chain count. |
| `TM_MX_LIN=h/t/s...`, `TM_MX_BN=64/128`, `TM_MX_E64=0`, `TM_MX_BASIS_MIN=n` | Mixed precision only: the kernel of each linear above the small-graph cutoff, one letter per linear in op order (`h` split-fp16, `t` compensated TF32, `s` no tensor cores; the last letter covers the rest, `TM_DEBUG=1` lists them), the split-fp16 tile width (forcing 128 bypasses the automatic SM100 128-channel specialisation for unscaled linear layers), the float32 energy sum (0) and the atom count from which the first layer's convolution takes the basis path (normally 300, with the automatic A100 and B200 exceptions described above). |
| `TM_MX_H16` (unset by default), `2`, `1`, `0` | Mixed precision only: the layer convolutions' forward alone (2, the default), or their forward and K-form receivers (1), read a compact copy of the radial spline table: each column's cubic about its interval's midpoint, value and slope in float32, the quadratic and cubic coefficients in fp16 scaled per row (12 bytes per column instead of 16; the float32 table stays for the other kernels). With the variable unset, the SM86 half-warp path above uses the original float32 rows. With the variable unset and CUDA 13 or newer, the SM100 ordered mixed forward kernels use the receiver's float32 coefficients. The shared variant processes one channel per lane. Deterministic runs and explicit `TM_CONV_ATOMIC` settings retain compact rows. Setting `TM_MX_H16=2` explicitly keeps the compact forward path and disables automatic pairing. The compact forward runs two channels per thread (`TM_FWD_CPT=1`: one). On an A100 `=2` is 3-4% faster per call from 4,096 atoms than `=0` (`=1` slows the receivers); force error against fp64 at most 1.2x that of `=0`, which reads the float32 table everywhere. |
| `TM_MX_BFWD=0`, `TM_MX_BBWD=0`, `TM_MX_FIX=0` | Mixed precision only, for comparisons: run the first layer's basis-path forward or backward products on the float32 kernels instead of split-fp16 tensor cores, and keep the tensor-core products' round-toward-zero bias (default: corrected). |
| `TM_MX_K32=0`, `TM_MX_FIX=1..5` | Mixed precision only: by default the split-fp16 linears scale each row and sum one fragment per 32-wide K chunk (half the scale searches, bias corrections and unscaling steps of one per 16; about 6% faster linears on an A100 from 20,000 atoms); `TM_MX_K32=0` goes back to one per 16. `TM_MX_FIX` sets the fragments' bias correction in ulps: 1 +1/2 on average (the default per 16), 2 +3/2, 3 +1, 4 +2 (the default per 32), 5 +5/2. |
| `TM_LIN_TC2=0/1`, `TM_LIN_TC2_N=n` | Select the larger tile variant of CUDA's compensated tensor-core linear kernel and its size threshold. |
| `TM_NVRTC_HELPER=0/1/path` | Use in-process compilation (0), the installed background helper (1), or a helper path. Background compilation requires a writable kernel cache. |
| `TM_NVRTC_LIBRARY=path` | Choose the CUDA runtime compiler library. By default the loader tries the matching major version and then libnvrtc.so. Use 0 or none for generic kernels. |
| `TM_NVRTC_THREADS=n` | Set parallel CUDA compilation threads (default the smaller of 8 and available cores). Values 0 or 1 compile serially. |
| `TM_PREPARE_AT_LOAD=0` | Defer CUDA preparation from load time to the first call when elements were supplied. |
| `TM_RECV_K=0/1/2`, `TM_RECV_RB=n`, `TM_RECV_STAGE=n` | Choose the CUDA receiver passes of convolutions on l > 0 input: 0 the CG form, 1 per-receiver K products in registers, 2 K products per edge. fp32 uses 1 where it fits and 2 otherwise. fp64 uses 1 for up to 96 pairs and 256 channels when the automatic schedule selects one or two channels per thread, and 0 otherwise. For eligible 128-channel, ten-path atomic convolutions on a single system with at least 2,048 atoms, mode 1 can reduce the angular gradient in Cartesian coordinates in fp32 and mixed. Compact mixed receiver rows (`TM_MX_H16=1`) keep the general reduction. Register pressure can trigger a fallback. RB sets edges per barrier (default 8 for the K form, 4 otherwise). STAGE sets how many edge records a block stages in shared memory (default 32, 128 in fp64; 0 disables staging). On SM100, the 128-thread fp32 atomic spline kernel with 128 channels and 16 harmonics can reuse reduction storage for 64 records when STAGE is 32 and RB is 8. The corresponding mixed schedule holds 74 records. For 32–96 edges per atom on average, eligible SM100 paired fp32 and mixed atomic kernels use two blocks per receiver at three to four rows per SM and four blocks above four through five rows per SM. It can use one block per receiver from 12 rows per SM at up to 64 edges per atom on average. The eligible fp64 atomic K schedule packs 128 records with STAGE 128 and RB 8. It can also use one block per receiver from 12 rows per SM for 32–64 edges per atom on average. |
| `TM_LIN_BIG_BN=64/128` | Override the grouped linear output tile width where supported. Leave unset for automatic SM80 fp32 specialisation at 1,024–2,048 atoms, including eligible basis products and masked final tiles. This excludes mixed precision, TF32, tiling, halos, alchemical or repeated weights, checkpointing and explicit basis or linear tuning. Leave unset for SM100 fp32 specialisation on full 128-row segments with common 64, 128 or 192 channel dimensions. Set 64 to measure the generic kernel at the same width. On SM100 the 64-column fp64 path also specialises common shapes with partial rows and 128-by-128 products with multiple terms. Use 128 to compare with the wider fp64 kernel. Explicit width selection also bypasses the automatic SM100 partial-row fp32 basis specialisation. |
| `TM_LIN_BIG=0/1` | Use cuBLAS (0) or the large-tile CUDA linear kernel at every size (1). The default uses the kernel above the small-graph cutoff on eligible layers. |
| `TM_LIN_BIG_SUM=0/1` | Keep the large tiles above the `TM_LIN_BIG_N` limit for linears that sum several paths (default 1 in fp64, 0 in fp32). |
| `TM_LIN_BIG_N=n` | Upper node threshold for automatic large grouped CUDA linears. The default is 32,768 for fp64 on SM100 and eligible fp32 SM100 linears with automatic tuning and floating atomic reductions. Other configurations default to 16,384. The mixed 20-channel readout can separately use the small-row fp32 kernel through 32,768 atoms. Explicit `TM_LIN_BIG_N` disables that shortcut. Complete 64-column fp64 tiles on SM100 skip bounds checks when all segments have complete rows and reduction tiles. Eligible single-term 128 by 128 products use four stages and 75,776 bytes of shared memory per block. |
| `TM_CONV_L0_RJ=0` | Keep the power-of-two warp count for the scalar-input CUDA receiver. When unset, 148-SM B200 GPUs can use 10 or 12 warps for 128-channel spline graphs with 160–199 atoms in fp32 or 160–230 in mixed precision and an average of 32–144 stored edges per atom. On eligible mixed graphs with one species and 32–64 stored edges per atom on average, CUDA 13 builds can use eight scalar warps at 231–295 atoms. The paired angular receiver selects two to five blocks per row at 176–296 atoms. An explicit value disables both automatic adjustments. Positive values specify a fixed scalar count. Set before the first call. |
| `TM_SM100_CUBIC=0` | Restore the direct seven-component dot product. By default, eligible SM100 fp32 and mixed compact backward convolutions recover a cubic angular term from its gradient. This reduces temporary storage and can change fp32 rounding in forces and stress. Set before loading the model. Explicit compact-gradient or radial receiver settings also select the direct calculation. |
| `TM_RECV_COMPACT_GY=0/1` | Disable or enable [four-component edge gradients](../performance.md#compact-edge-gradients) for eligible joint receivers. Automatic on eligible SM100 graphs, including three-element fp32 and mixed inputs from two rows per SM. Below 2,048 atoms the automatic SM100 fp32 and mixed paths require at most 128 edges per atom on average. On SM80, fp32 and mixed use compact gradients from four atoms per SM with 32–128 edges per atom on average. Explicit opt-in on SM80 retains the 2,048-atom minimum. Deterministic calls use the ordinary layout. Set before loading. |
| `TM_GY_ROOM=0` | Allocate the edge gradient of the harmonics with whole rows from the start. By default a graph that may use [compact edge gradients](../performance.md#compact-edge-gradients) starts with four of the 16 columns, 48 bytes per edge less in fp32 and mixed precision, and the buffer grows in the first call that writes whole rows. |
| `TM_RECV_RADIAL=0` | Restore the per-path radial sum in the CUDA fp32 joint receiver and the SM100 mixed compact receiver. By default these kernels accumulate the derivative for each sender component before multiplying by its feature. Set before loading. |
| `TM_RECV_WARP_ATOMIC=0` | Restore the CUDA K-form receivers' per-edge partial-sum ring: by default (atomics variant, not `TM_DETERMINISTIC=1`) each warp normally adds its sums of an edge's harmonics and distance gradients with atomics. With automatic receiver settings, the eligible 128-channel SM80 fp32 joint receiver first combines four warps in a 32-edge tile above 12 atoms per SM and from 32 edges per atom on average. Explicit `TM_RECV_WARP_ATOMIC=1` keeps the per-warp updates (MACE-MP-0 BaTiO3 20,480 atoms on an A100: receiver 19.35 -> 18.10 ms fp64, 8.18 -> 7.67 ms mixed; rounding-level change). |
| `TM_RECV_Y00=1` | Keep dE/dY_00 in every CUDA K-form receiver pass (fp32, convolutions on l > 0 input). By default it is dropped at compile time and alchemical calls, whose edge weights scale Y_00, take a second receiver variant built at their first call. |
| `TM_REX_TC=1` | Use the compensated TF32 tensor-core kernel for CUDA's exact radial products (instead of cuBLAS fp32) and the first-layer basis path's backward products (instead of the plain-FMA kernel). |
| `TM_REX_VALUES=0` | Compute exact radial derivatives during the tiled CUDA forward pass and retain derivative evaluation for untiled energy-only quintic calls. |
| `TM_REX_VIEW=0` | Keep full-graph exact radial weights in tiled CUDA calls. |
| `TM_CONV_BASIS_FREE_MB=n` | Size in MiB from which the CUDA first-layer basis products need room for a neighbour-list rebuild beside them (default 4096). |
| `TM_CONV_BASIS_MB=n` | Limit of the CUDA first-layer basis products in MiB. By default they take up to 4096 MiB when that fits, and more while the next neighbour-list rebuild still fits beside them (12 kB per atom for three elements in fp32, twice that in fp64). In untiled calls they usually share the memory of the node arrays instead (`TM_PLAN_WORK`). The optional projected table on small graphs is limited to the smaller of this value and 32 MiB. Zero disables both. |
| `TM_CONV_BLOCKS=n` | Number of blocks of receivers in which an untiled CUDA call runs a convolution and the linear map after it. The values between the two, the widest per atom, then take the memory of one block: the output of a convolution on features with l > 0, and above 4,096 atoms the first layer's basis products (`TM_CONV_BASIS_MB`). By default there is one block for every 65,536 atoms, at most 8, and where the call would not fit in memory otherwise, 8 blocks of at least 4,096 atoms before any tiles. Zero or one runs all atoms at once. Results change by rounding. `memory_report()["conv_blocks"]` gives the number in use. Blocks are not used in domains, alchemical calls or long-range models, or on HIP, and for features with l > 0 not in weighted calls or with per-edge gradient rows (`TM_DETERMINISTIC=1` in fp32). |
| `TM_SPH_BLOCKS=n` | With `TM_CONV_BLOCKS`: keep the spherical harmonics of one block's edges in memory (1) and make them anew from the edge vectors before each of the block's passes, or those of the whole graph (0). By default only where the call would need tiles otherwise. Harmonics keep their bits. `memory_report()["sph_blocks"]` gives the number of blocks, 0 for the whole graph. Needs convolutions that all run in blocks, so the first layer on its basis products and more than 4,096 atoms. |
| `TM_LAST_BLOCKS=0` | With `TM_CONV_BLOCKS`: run only the last layer's convolution and the linear map after it in blocks of receivers. By default a call with gradients of more than 4,096 atoms runs the whole last layer in those blocks, each forward right before its backward, so that the features of that layer and their gradients take the memory of one block. Energies per atom keep their bits, and gradients change by the rounding of their atomic additions. `memory_report()["last_blocks"]` gives the number of blocks, 0 where the layer runs as the others do. Not used in tiles, checkpointed calls, calls with extra outputs, or with fixed-point gradient sums (`TM_CONV_FIXED=1`). |
| `TM_RO_FB=0` | Keep the backward pass separate from the CUDA readout forward pass. This also disables the combined scalar contraction and readout derivative. |
| `TM_SPLINE_PLANES=0` | Use interleaved fp64 CUDA spline coefficients and disable compact angular storage. The fp64 atomic receiver then uses the general coefficient lookup and derivative evaluation. This also disables the direct paired reads and automatic 24-edge staging of the SM100 fp64 forward kernel. |
| `TM_SYMCON_ATOMS=n`, `TM_SYMCON_ATOMS_BWD=n`, `TM_SYMCON_ATOMS_N=n` | Tune nodes per thread (1–8) and minimum graph size (default 8192 nodes) of CUDA's depth-first symmetric-contraction kernels. Defaults are 4 forward, 4 fp32 backward and 2 fp64 backward. The coupling-tree kernels run one node per thread. |
| `TM_SYMCON_JIT_MAX=n` | Set the largest specialised CUDA symmetric contraction (default 20,000 terms). |
| `TM_SYMCON_TREE=0` | Use the depth-first monomial walk for CUDA symmetric contractions instead of coupling trees. |
| `TM_SYMCON_TREE_MAX=n` | Set the largest coupling tree in product terms (default 4000). Larger trees use the depth-first walk. |
| `TM_SYMCON_DIVF=0/1` | Apply the density normalisation inside the CUDA symmetric contraction (default 1 in fp32 and mixed, 0 in fp64). |
| `TM_SYMLIN=0/1/2`, `TM_SYMLIN_MAXN=n` | Fuse the last CUDA symmetric contraction with the readout never (0), up to `TM_SYMLIN_MAXN` atoms (1, the default, with 256 atoms) or at every size (2). Eligible short schedules fuse them above that limit too. |
| `TM_TABLE_DIRECT=0` | Compare direct fp32 host fill with the previous parallel layout conversion. Set `TM_TABLE_DEVICE=0` and keep `TM_TABLE_PAR=1`. This has no effect on device builds or fp64. |
| `TM_TABLE_PAR=0` | In the CUDA host builder, use the serial interleave. By default fp32 rows are filled directly in upload order. This switch has no effect on the GPU builder. |
| `TM_CUDA_QUINTIC_WIDE=0` | Use one warp per edge for all quintic tables. With paired loads and 1,794 columns the default uses 128 threads per edge on SM80 when evaluating derivatives in any precision and on SM100 with fp32 storage (including mixed) for all outputs. Set before loading. |
| `TM_CUDA_QUINTIC_PAIRS=0` | Read six scalar coefficients per quintic column. The default uses three aligned pairs with the same polynomial, row layout and memory budget. Set before loading a model. |
| `TM_CUDA_QUINTIC=0` / `=1` | Disable quintic tables (0) or try only quintic tables (1) for CUDA spline mode. Unset tries cubic first. All choices honour the coefficient budget and explicit exact mode. |
| `TM_CUDA_GRID_PRUNE=0` | Disable early termination of automatic cubic searches that cannot fit the coefficient budget. Both the GPU builder and its host fallback still try quintic before exact evaluation. Forced table modes always complete the search. |
| `TM_TABLE_DEVICE=0` | Build CUDA spline tables on the host. The default uses the GPU and falls back to the host if GPU scratch allocation fails. For 1,794-column cubic device tables, fp32 can use a stride of 1,800 and a 112-byte prefix on all CUDA devices. Mixed and planar fp64 use this alignment on SM80 and SM100. If the extra storage exceeds the spline budget, the builder first drops the padding. The interpolation grid and accuracy checks use the original columns. On SM100 the 1,794-column Agnesi search reuses identical adjacent knots within a task and batch. |
| `TM_TABLE_SCRATCH_MB=n` | Batch size of the GPU spline builders in MiB. By default the search for the grid takes about as much as the tables will need, and the fill beside them a twelfth of their size, at least 32 and at most 128 MiB (always 32 for B-splines), or the smallest batch that holds 1,024 rows (for B-splines the longest run of equal intervals). Larger batches raise the peak of small systems. Cubic and quintic tables whose products use cuBLAS (see `TM_TABLE_FIXED`) take 128 MiB, because small batches can change their rounding on SM80. |
| `TM_CUDA_PRELOAD=0` | Disable the Python file loader's background CUDA module query. With an explicit CUDA device string, the first file load per device and feature precision can preload SM100 code during host work. Mixed and fp32 share a module set. In-memory programs skip this step. |
| `TM_TABLE_FIXED=0` | Select cuBLAS for the CUDA spline builder. By default, products with 10 inputs and 1 or 64 outputs, or 64 inputs and 64, 512 or 1,280 outputs use dedicated double-precision kernels for up to 32,768 rows and output strides up to 8,192. Other shapes keep cuBLAS, which on SM80 rounds the rows of a small batch in another way. This switch leaves the adaptive grid search in place. B-spline tables use such kernels on every CUDA device and for every shape, so that a pair of elements gets the same rows whichever pairs are built with it. |
| `TM_ZERO_FLAT=0` | Use one CUDA grid row per gradient region. With flat zeroing and folded energy enabled, eligible untiled SM100 calls with one system and up to 8,192 atoms publish geometry status from the energy block when host mapping is available. On SM80 this also applies when a synchronous fp32 or mixed replay writes packed results directly to mapped host memory through 768 atoms. Turning either option off restores the separate status copy. |
| `TM_TAIL_FOLD=0` | Run CUDA final per-system reductions separately. |
| `TM_TAIL_SMALL=0/1` | Select the small CUDA force/virial reduction (automatic through 1280 atoms). |
| SM80 density lookup reuse | On the two-warp fp32 or mixed density path below, the forward pass can also produce the ordered lookups for the convolution. The backward pass can reuse matching per-edge records within the same call. This requires full buffers and automatic `TM_CONV_LOC`, `TM_CONV_ORDER` and `TM_FUSE`. Set `TM_CONV_ORDER=1` explicitly to keep ordering with separate lookup generation. |
| `TM_ZBL_F32=0` | Use double arithmetic for CUDA ZBL repulsion in fp32 and mixed models. The default uses float. On SM100, packed density launches can fix the column indices when `TM_ZBL_SKIP` and `TM_ZBL_FAST` are enabled and the repulsion arithmetic is unchanged. In fp64 this requires the default spline planes and double repulsion, independent of `TM_ZBL_F32`. |
| `TM_ZBL_BLOCK=0/1` | Choose warp (0) or block (1) execution for CUDA ZBL repulsion. The default uses a block up to 4096 atoms. On SM80, eligible full graphs can evaluate paired densities and ZBL repulsion together using two warps per row. This applies to fp32 and mixed graphs of 64–768 atoms with 32–96 edges per atom on average, and fp64 graphs of 384–768 atoms with 32–64 edges per atom. With automatic convolution location, order and fusion settings, the 32–64 edge range also applies at 1,536–4,096 atoms in all three precisions. Both schedules require a 1794-column spline and automatic density and repulsion settings. Tiled graphs, repeated weights, checkpointing, alchemy and halos use the general path. On SM100, eligible paired density and ZBL operations can fuse with a 1794-column spline and 32–64 edges per atom on average, from 64 atoms in fp32 or mixed and three atoms per SM in fp64. With automatic settings, complete SM100 graphs of 64–4,096 atoms can use the standard 1794-column fusion for 32–64 edges per atom in fp64 or 32–96 in fp32 and mixed. The 32–64 range also permits fusion on the experimental 514-column Agnesi layout from 512 through 4,096 atoms. On SM100 with `TM_GRID_STEPS=3`, a distinct final convolution provider also allows this fusion from 64 to 511 atoms in fp32 and mixed. In that range complete graphs can average 32 to 96 edges per atom. Outside the small one-warp cases below, eligible full graphs on SM100 use two warps per receiver through 2,048 atoms in fp32, 1,024 in mixed and four atoms per SM in fp64. The two-warp fp32 and mixed paths can reuse the convolution spline locations within a call. Explicit density, repulsion, convolution location, order or fusion settings disable this two-warp selection. Deterministic mode and explicit block settings suppress this extension. |
| `TM_ZBL_TABLE=0`, `TM_ZBL_DV=0`, `TM_ZBL_DV_WARP=0` | Independently disable the CUDA ZBL species-pair table, cached radial derivatives, or caching them above the block kernel's sizes. With the pair table enabled and a cutoff exponent of five, the SM100 packed density forward pass can use a fixed loop count. It can also populate the convolution location cache on complete views with at least 4,096 atoms or on eligible small SM100 graphs. With automatic settings, the 1,794-column path can combine densities and repulsion in one warp per receiver for 64–1,023 atoms with more than 64 and at most 96 edges per atom on average, or 128 in fp32 and mixed above four atoms per SM. In fp64, this also applies below three atoms per SM with 32–64 edges per atom. Deterministic mode retains the previous selection. Automatic SM100 mixed forward convolution can use ordered fp32 coefficients with 1,794 columns, 3–4 receivers per SM and 32–64 edges per receiver on average. It requires the full order buffer. Eligible 128-channel mixed linears use 64-row tiles at 512–768 atoms when the tile width is automatic. Setting any of `TM_CONV_LOC`, `TM_CONV_ORDER` or `TM_FUSE` explicitly disables this combined pass. |
| `TM_ZBL_ES=0`, `TM_ZBL_BWD_ES=0` | Evaluate CUDA ZBL repulsion, or only its backward pass, in launches of its own instead of those of the density pair. |
| `TM_ZERO_FOLD=0` | Zero CUDA gradients in separate launches. |

</details>

<details>
<summary>CPU kernels and shared tables</summary>

Set `TM_LIN_KERNEL`, `TM_ATT_GEMM` and `TM_REX_KERNEL` independently before starting
Python. Changing one leaves the others at their own defaults unless you set them
too. For a reproducibility check, keep the CPU module, BLAS library, thread
settings and batch layout fixed. Regrouping structures can change how BLAS
rounds a row. Forcing packed multiplies on a build without fused multiply-add
can also increase fp32 errors.

| Setting | Effect |
| --- | --- |
| `TM_ACT_SIMD=0` | Use scalar CPU activation functions. |
| `TM_ALIGN=0` | Use standard alignment for CPU buffers. |
| `TM_ATT_FUSE=0` | Disable fusion of elementwise CPU attention operations. |
| `TM_ATT_GEMM=0/blas/kernel` | Select BLAS or the packed kernel for CPU attention matrix products. The default is packed on x86-64 builds with FMA and either AVX2 or AVX-512F, and BLAS elsewhere. Value 0 selects the earlier threaded split. |
| `TM_BLAS_SCOPE=0` | Use the legacy process-wide OpenBLAS thread setting. |
| `TM_CONV_BASIS=0` | Form the radial weights of every edge in the first CPU convolution too. By default this convolution, whose input depends on the element alone, sums the last hidden layer of the radial network over the edges of each neighbour element, and its channels follow in one matrix product per atom and element. This needs a spline table, scalar inputs from the embedding of the element and at most 16 harmonics in all paths. The table of the hidden layer is held to a quarter of `spline_tol`, and `memory_report()["conv_basis_table"]` gives its bytes. Where it exceeds the spline memory budget, which applies to each table, or misses the tolerance, the convolution forms the weights of its edges. Results change by rounding, and in fp64 by the interpolation errors of the tables, which are as large as without it. CUDA has its own path under the same switch. |
| `TM_CONV_FOLD=0` | Keep the linear layer behind the first CPU convolution apart. By default `TM_CONV_BASIS` multiplies its matrices into its own products, which then give the output of both. With a matrix for each element of the atom, as in MACE-MPA-0, this holds up to 8,388,608 numbers in all, for the 11 elements that an engine with 128 channels has seen at most. Results change by rounding. |
| `TM_CONV_ORDER=0` | Take the edges of an atom in list order in the CPU convolutions that read more than 512 columns of the radial table, as in the last layer of MACE-MPA-0. By default they follow the element and the distance of the neighbour, so that one edge after the other reads the same table rows. Results change by rounding. |
| `TM_CONV_CC=0` | Read every CPU convolution channel count at runtime. |
| `TM_CONV_CHUNK=n` | Set nodes per dynamically scheduled CPU convolution chunk. Automatic sizes range from 1 to 4. |
| `TM_CONV_FUSE_PART=0` | Disable partial reverse-edge fusion on asymmetric neighbour lists. |
| `TM_CONV_FUSE=0` | Use a separate CPU convolution sender pass. |
| `TM_CONV_ONEPASS=0` | Run the fused CPU convolution backward per edge as a receiver kernel and a reverse-edge sender term instead of one pass over each paired edge. |
| `TM_CONV_SEND_ROWS=0/1` | How the CPU convolution backward forms the sender term. 1: a block of receivers adds the terms of its edges into rows of its own, and the rows of each sender are summed afterwards, which reads less memory. 0: through the reverse edges, which changes results by rounding. By default a call takes 1 where the output has more than twice the components of the input, as in the last layer of MACE-MPA-0, and 0 elsewhere. 1 needs the kernels of `TM_CONV_BWD_ROWS` and the settings `TM_CONV_FUSE`, `TM_CONV_FUSE_PART` and `TM_CONV_ONEPASS` at their defaults. Set before loading a model. |
| `TM_CONV_BLOCK=n`, `TM_CONV_SHARES=n` | Receivers per block of `TM_CONV_SEND_ROWS`. Each block takes a 96th (`TM_CONV_SHARES`) of the atoms of a structure that are left, at most 32 (`TM_CONV_BLOCK`), so that many threads have work in a small cell and finish together. Larger blocks suit few threads: with `TM_CONV_SHARES=1` a cell of 320 atoms takes up to 10% less time on one core. From 3,072 atoms (`TM_MORTON_MIN`) a block takes atoms near each other, and below that it follows the order of the atoms in the input, so that a structure has the same forces to the bit in a batch and with any neighbour list (on Apple CPUs, whose BLAS computes the linear layers, to rounding). Results change by rounding. |
| `TM_CONV_SUM_LATE=0` | Sum the sender rows of `TM_CONV_SEND_ROWS` in a parallel loop of its own. By default the operations that read the sums form them for each of their blocks (`TM_NODE_RUNS`), where all rows are in memory at once. The results are the same. |
| `TM_CONV_WAVE=n` | Sender rows per thread that the blocks of `TM_CONV_SEND_ROWS` keep in memory at a time (default 8192, about 14 blocks in a solid, and 1024 with one thread). The blocks run in waves, and the rows of a wave are summed before the next wave takes their place. Fewer rows take less memory and more waits for the last thread. 0: the rows of the whole system, 40 to 60 kB per atom for MACE-MPA-0 in fp32. The results are the same. |
| `TM_CONV_PASS=0` | Split the pairs of an instruction into several kernels in the CPU convolution backward. By default AVX-512 builds take all pairs of an edge and instruction at once for inputs of scalars and vectors and harmonics up to l = 3, which evaluates the radial weights once. Results change by rounding. |
| `TM_CONV_BWD_ROWS=0` | Form the radial weights of all paths of an edge, and the gradient of the energy to them, in scratch rows for the CPU convolution backward. By default on x86-64, except in fp64 without AVX2, the kernels sum dE/dr themselves: those for AVX-512 read the spline row of the edge, and those for AVX2 and older take the weights and derivatives of one path at a time. `1` turns this on for every build. It applies to spline tables and channel counts that fill whole pairs of vectors. Set before loading a model. |
| `TM_CONV_BWD_ZMM=0` | Disable 64-byte vectors in the CPU convolution receiver and one-pass backward kernels. AVX-512 builds use them by default from 64 channels, in multiples of 16 for fp64 or 32 for fp32. Set before loading a model. A value starting with `0` disables them. |
| `TM_CONV_FWD=0` | Use the per-edge CPU convolution forward loops. |
| `TM_CONV_INPLACE=0` | Copy materialised CPU radial weights into scratch before convolution. |
| `TM_CONV_RECV=0` | Use per-output receiver loops in CPU convolution backward. |
| `TM_CONV_REVT=0` | Build reverse-edge maps and recompute reverse-edge coefficients per CPU convolution. |
| `TM_CONV_SENDN=0` | Use scratch-row accumulation for wide CPU sender reductions. |
| `TM_CONV_SIMD=0` | Use the baseline CPU convolution backward loops. |
| `TM_CONV_TILE_ZMM=0/1` | Select 32-byte (0) or 64-byte (1) vectors for eligible AVX-512 tiled forward convolutions. The default is 1. The results are the same. |
| `TM_CONV_TILE=0/1/2` | Select per-edge (0), order-preserving tiled (1) or reordered tiled (2) CPU convolution. Default 2 on v3/v4, 1 on base/arm64 for eligible layers. `TM_CONV_TILE_EDGES` sets edges per tile (1–64). |
| `TM_FLUSH_SUBNORMAL=0` | Preserve subnormal operation parameters during export and load. The default flushes them to zero in engine precision, and on the CPU in fp64 also linear and contraction weights of at most 2⁻¹⁵⁰, whose products become subnormal. |
| `TM_EDGE_SHARE=0` | Give the CUDA working arrays per edge memory of their own. By default, on lists of more than 524,288 edges, two of them use the buffer of the gradient dE/dvec (24 bytes per edge), which holds nothing between the end of a call and the backward pass of the next: the sort arrays of the device graph builds, and in untiled calls the ordered spline records of the convolutions (20 bytes per edge in fp32, 28 in fp64). The records keep their own buffer where the backward pass reads them again: up to 65,536 atoms on A100 in fp32 and mixed, and on SM86. Graphs of one system with more than 1,280 atoms also do without the list of their edges by system (4 bytes per edge). The results are the same. |
| `TM_GRAD_IN_PLACE=0` | Give the gradient of a symmetric contraction's input memory of its own. By default the CUDA backward of an untiled call on more than 4,096 atoms writes it over the input, which nothing reads afterwards. The results are the same and the node arena is larger. |
| `TM_LIN_FIXED=0` | Use thread-count-dependent tasks for CPU BLAS linears. |
| `TM_LIN_KERNEL=0/1` | Use BLAS (0) or the packed CPU linear kernel (1). The default is packed on Linux arm64 and on x86-64 builds with FMA and either AVX2 or AVX-512F. Other builds use BLAS. |
| `TM_LIN_PREFETCH=0` | Disable weight prefetch in large packed CPU linear blocks. |
| `TM_LIN_TASKS=0` | Use per-path CPU linear scheduling with the baseline BLAS path. |
| `TM_LR_MB=n` | Set the CPU polar phase-table budget in MB (default one quarter of physical memory). Over budget the engine recomputes phases. |
| `TM_NL_GATE_LOAD=0` | Materialise the gated output before the following CPU linear layer. |
| `TM_NODE_RUNS=0` | Take all atoms through one operation before the next. By default, calls on CPUs take consecutive operations that work on each atom by itself (linear layers, density scaling, symmetric contractions, sums and activations) together: a thread takes a block of atoms through all of them, so that what one operation writes is still in its caches for the next. The results are the same. LAMMPS runs with ghost atoms always take one operation after the other, and a linear layer without the packed kernel (`TM_LIN_KERNEL`), as on Apple CPUs by default, takes all atoms at once. |
| `TM_NODE_BLOCK=n` | Atoms per block of `TM_NODE_RUNS` (default 12). |
| `TM_NODE_LEAD=0` | Keep the convolutions out of the blocks of `TM_NODE_RUNS`. By default the thread that forms the output of a convolution for a block of atoms takes it through the operations that follow, and in the backward pass the gradients of a block go from these operations straight to the convolution, where that goes over the receivers (`TM_CONV_SEND_ROWS=1`, or a first layer). The results are the same. |
| `TM_EDGE_RUNS=0` | Form the distances and harmonics of all edges before the first convolution of a CPU call, and the gradients with respect to the edge vectors after the last one, each in a parallel loop of its own. By default the convolutions that lead a block of `TM_NODE_RUNS` do it for the edges of the block, which saves the threads two waits for each other. Calls with profiling on keep the loops apart to time them. The results are the same. |
| `TM_NODE_LOCAL=0` | Keep all values of the blocks of `TM_NODE_RUNS` for every atom. By default a value that only one series of operations uses exists for the blocks at hand alone, in memory of each thread (`memory_report()["node_blocks"]`). The results are the same. |
| `TM_OVERWRITE=0` | Zero CPU gradients before accumulating contributions. |
| `TM_PLAN=0` | Allocate separate node-value buffers on CPU, CUDA or HIP. This also disables CUDA tiling. |
| `TM_PLAN_DIV=0` | Keep the density-scaled message of an untiled CUDA call until its linear layer's backward, although the symmetric contraction already did the part that reads it (`TM_SYMCON_DIV`). The results are the same and the node arena is larger. |
| `TM_PLAN_WORK=0` | Give the CUDA first-layer basis products a buffer of their own. By default an untiled call places them in the node arena, where they need no memory when they fit beside the few node arrays alive at the start and at the end of a call. The results are the same. |
| `TM_POLAR_ROWS=0` | Split packed polar matrix products only over columns on CPU. `TM_POLAR_PACK` selects packed products. |
| `TM_REX_BLOCK=0` | Materialise exact radial weights and derivatives for every CPU edge, subject to `TM_REX_MB`. |
| `TM_REX_KERNEL=0/1` | Select BLAS (0) or the packed kernel (1) for the last layer of the blocked exact radial MLP. The default is packed on x86-64 builds with AVX2 and FMA, and BLAS elsewhere. |
| `TM_REX_MB=n` | Set the budget in MB for materialised CPU exact radial weights with `TM_REX_BLOCK=0` (default one quarter of physical memory). |
| `TM_REX_ROWS=n` | Set maximum rows per CPU exact radial output product (default 48 with packed kernels, 128 with BLAS). |
| `TM_REX=0` | Evaluate exact radial functions one CPU edge at a time in float64. |
| `TM_SPLINE_ILV=0` | Store CPU fp32 cubic table rows (`TM_BSPLINE=0`) as four coefficient arrays instead of interleaved chunks of 16 columns. |
| `TM_SPLINE_ILV_PAD=0` | Place the radial groups' columns in interleaved fp32 spline rows in column order instead of starting each group on a 16-column chunk. |
| `TM_SPLINE_PACK=0` | Use a double coefficient table for CPU fp64 cubic tables (`TM_BSPLINE=0`). The default stores a packed table when its measured error meets the tolerance. |
| `TM_SYMCON_ALIGN=0` | Use standard alignment for CPU symmetric-contraction scratch and coefficients. |
| `TM_SYMCON_CHUNK=n` | Set CPU symmetric-contraction channel chunks (4, 8, 16, 32 or 64, or 0 for whole rows). Defaults start at 32 fp32 and 16 fp64 and shrink to divide the channel count. With `TM_SYMCON_DFS=0`, positive widths select per-block chunking. |
| `TM_SYMCON_REGACC=0` | Accumulate symmetric-contraction forward outputs into memory on CPU. |
| `TM_SYMCON_TABLE=0` | Use the shared coefficient table layout for CPU symmetric contractions. |
| `TM_SYMCON_TASKS=n` | Set the nodes-per-thread threshold for splitting contractions into channel tasks (default 8). |
| `TM_TABLE_HASH=1` | Print hashes and achieved error after CPU and CUDA table builds. CUDA device builds hash the logical coefficient rows, element-pair map and grid before any repacking. This copies the rows to the host in batches for validation and affects timings. |
| `TM_TABLE_TRACE=1` | Report the polynomial order, row count, allocated bytes, distinct pairs, reused pairs and sampled error for each successful CUDA device spline build. CUDA and HIP uploads of host-built tables report order, rows, columns, logical bytes, device buffer capacity in bytes and whether fp32 rows were filled directly in upload order. |
| `TM_TABLE_REACH=1` | Opt in before model loading to CPU fp64 distance-limited cubic tables (default off). Requires incremental per-pair grids with direct packed fill and multiple tables. Prepare a 0.30 Å margin rounded up plus one bin on both sides, check current distances every call and extend coverage as needed. Empty graphs, unsupported configurations and coverage of at least 87.5% use ordinary preparation. The usual budget fallbacks still apply. |
| `TM_TABLE_INCR=0` | Rebuild all pair spline tables when the element set changes. By default a pair keeps its rows when the new column scales leave its grid unchanged, with the same result bit for bit on the CPU. So do B-spline tables on CUDA. B-spline tables are searched again when a scale has become smaller, which can happen when a run moves on to structures with fewer elements. For its other tables CUDA normally searches the current grid and reuses device rows for pairs with unchanged segment counts. |
| `TM_TABLE_PACK_FILL=0` | Build a double table before packing CPU fp64 cubic rows. |
| `TM_TABLE_RELEASE=0` | Retain old spline-table pages throughout an incremental Linux rebuild. |
| `TM_XTABLE=1` / `=0` | Force (1) or disable (0) the shared transformed-distance spline table for eligible CPU models. By default it is tried when B-spline pair tables exceed the budget. |

</details>

<details>
<summary>Domains and LAMMPS</summary>

| Setting | Effect |
| --- | --- |
| `TM_DD_CONNECT_TIMEOUT=s` | Set the distributed startup timeout in seconds (default 1800). |
| `TM_DD_SHM=0` | Exchange CPU halo data through gloo. By default, ranks on one x86-64 node use shared memory when all have access to a writable `/dev/shm`. |
| `TM_DD_CONS_SPARSE=1` | Enable sparse domain-decomposition constraint exchange. FixCom and FixSymmetry require dense exchange. |
| `TM_HALO_OVERLAP=0/1/2` | On CUDA, 0 uses the original halo order, 1 overlaps exchange with interior work, and 2 uses the same tile order without overlap. DomainSystem requests 0 while a rank runs untiled and 1 once it runs in tiles. Host offload and polar all-reduces constrain overlap. |
| `TM_HALO_OVW=0` | Zero all gradients under a CPU halo. |
| `TM_HALO_PAR=0` | Run the CPU halo exchange serially. |
| `TM_HALO_TIME=1` | Measure CUDA halo waits with events at each exchange. |
| `TM_HALO_WHOLE=0` | On CUDA without the halo overlap, keep the per-tile convolution kernels for a domain's owned rows. By default an untiled domain uses the whole-graph kernels, except with `TM_DETERMINISTIC=1`. |
| `TM_LAMMPS_DEVICE=n` | Select the CUDA GPU shared by every LAMMPS rank. By default each rank picks a visible GPU by local rank, and `turbomace/kk` the one KOKKOS uses. |
| `TM_LAMMPS_FOLD=0` | Keep local periodic images as separate CPU or CUDA LAMMPS ghost rows. CUDA folds them only when a rank has no ghosts of other ranks, as on one rank. |
| `TM_LAMMPS_METAL_HALO=1` | Use the Metal engine halo on a single LAMMPS rank. |
| `TM_LAMMPS_PEER=0` | Exchange the halo of CUDA LAMMPS ranks through host memory where they would copy it from GPU to GPU (ranks of one machine without `gpu_aware yes`). |
| `TM_LAMMPS_PROFILE=1` | Print CPU LAMMPS per-rank engine timings on teardown, or on CUDA the calls, graph builds and rows. |
| `TM_LAMMPS_SEARCH=0/1` | Give the CUDA engine the neighbour list of LAMMPS (0). By default the engine finds the neighbours itself and LAMMPS builds no list, with `pair_style turbomace/kk` only from 2^21 atoms per rank or with 1. Long-range models, `pair_style hybrid`, NULL types, `neigh_modify exclude`, molecular atom styles and `TM_LAMMPS_FOLD=0` always use the LAMMPS list. |
| `TM_LAMMPS_SKIN=n` | On the CPU, the LAMMPS pair style takes the pairs within the cutoff plus n Å (default 0.5) from the LAMMPS list, and again when an atom has moved n/2. All pairs of the list take part where n is at least LAMMPS's own skin. |
| `TM_LAMMPS_STORE_EDGES=0/1` | When the engine finds the neighbours of a LAMMPS run, recompute the edges of every tile at each step (0) or store them (1, up to 2^31 - 1 edges). By default they are stored while they take less than 40% of the device memory (25% in fp64). |
| `TM_SHARE_TABLES=0` | Keep one copy of the CPU spline tables per LAMMPS rank instead of one per NUMA node. |
| `TM_SKIP_GHOSTS=0` | Process ghost rows in every layer of CPU or Metal halo runs, and the sites that only send in swap Monte Carlo with stored message sums. |

</details>

<details>
<summary>Electrostatics and dispersion</summary>

| Setting | Effect |
| --- | --- |
| `TM_ATM_SIMD=0` / `=1` / `=2` | Evaluate the three-body term of D3 and D4 with a neighbour list on the CPU, in a scalar loop (0) or with the first (1) or second (2) vector kernel. By default the atoms are sorted into columns in every evaluation, and no list is built for this term. Results agree to rounding. |
| `TM_ATM_FP32=0` / `=1` | Evaluate the terms of the triangles of the three-body term of D3 and D4 in double (0) or single (1) precision on the CPU. All sums stay in double precision. By default they are single beside a CPU model in `fp32` and double otherwise. In single precision the term is 1.4 to 1.8 times as fast. Energies change by less than 1e-9 eV/atom and forces by up to 6e-9 eV/Å, far less than those of a model in `fp32`. The kernels with a neighbour list (`TM_ATM_SIMD`) are not affected. |
| `TM_C6_CACHE_MB=n` | Set the C6 cache of the CPU's three-body dispersion kernels with a neighbour list (`TM_ATM_SIMD=1` or `2`) in MiB (default 256). The default kernel has none. |
| `TM_D3_IMAGES=0` | Evaluate D3(BJ), D3M(BJ) and the pair term of D4 on the CPU without the sums over atom pairs and their periodic images. By default periodic systems of fewer than 900 atoms on the CPU (1,600 without AVX-512), and models on CUDA whose structures have at most 2,048 atoms (4,000 in tiles, see `TM_D3_TILES`), use them. Without them `TM_D3_LIST` decides. |
| `TM_D3_LIST=0` / `=1` | Evaluate D3 and D2, and D4 on the CPU, without (0) or with (1) a neighbour list where the sums over images do not apply. By default the CPU takes none for any number of atoms and CUDA none for a structure of at least 2,048 atoms: the atoms are sorted for every call, into columns on the CPU and into bins on CUDA, and the pairs are found from the geometry. Results change by rounding. With `1`, D4 on the CPU takes lists for any number of atoms, and the CPU's sums over images take D3 for up to about 4,700 atoms. The three-body term takes a list on CUDA, and on the CPU `TM_ATM_SIMD` decides. On CUDA, where the pairs take none, which with that term is the default from 512 atoms, the list ends at the term's own cutoff and holds each pair once. D4 on CUDA from 512 atoms takes the sites of its pair term from the bins as well, and its list ends at the cutoffs of the coordination numbers and the three-body term. |
| `TM_D3_FP32=0` / `=1` | Evaluate in double (0) or single (1) precision on CUDA the terms of the atom pairs of D3 and D2, where no neighbour list is used (`TM_D3_LIST`, `TM_D3_IMAGES`), and those of the three-body term of D3 and D4. Sums stay in double precision, except for those over the periodic images of a pair below 1,000 atoms. By default the terms are single beside a model in `fp32` or `mixed` and double otherwise. In single precision an evaluation of D3 takes up to 35% less time, and one with the three-body term 27 to 43% less. Energies change by about 1e-9 eV/atom (up to 5e-8 in cells of a few atoms) and forces by up to 5e-8 eV/Å, far less than those of a model in `fp32`. The pair terms of neighbour lists, which D2 and zero damping use below 2,048 atoms, and of D4 are not affected. |
| `TM_D3_TILES=n` | Number of atoms of the smallest structure from which D3(BJ) of a CUDA batch takes the atom pairs in tiles of 32 by 32 atoms (default 1000). Tiles store no sums for the pairs, so D3 takes a few MiB instead of up to 200 and admits structures of up to 4,000 atoms. Results change by rounding. |
| `TM_D4_MATRIX=0` / `=1` | Solve D4's charge equations on CUDA without (0) or with (1) a stored matrix of the Coulomb interactions. By default a periodic structure of at least 6,000 atoms stores none: near pairs and sums over waves give the product of the matrix with the charges, in single precision for the steps and in double precision for the corrections that end them. Charges, energies and forces are the same to rounding. Structures without periodicity keep the matrix, which takes 4 bytes for each pair of atoms, and about 40 with its derivatives, which are stored where half of the GPU's memory holds them. So do cells whose longest side is more than about 1.9 times their shortest, unless `ewald="converged"`, and slabs and wires with less than about 5 to 15 Å of vacuum, depending on the elements. |
| `TM_EEQ_MAX_BYTES=n` | Limit the CPU D4 charge-model matrix in bytes (default half of physical memory). |
| `TM_EEQ_MINRES=n` | Solve the charge equations of D4 on the CPU by iteration (MINRES) from n atoms (default 12288 with AVX-512 and 6144 without) and by a factorisation below. Use 0 for a factorisation at any size. |
| `TM_EEQ_CHOLESKY=0` | Factorise the matrix of the CPU D4 charge model with an LU decomposition instead of a Cholesky one, which takes half the memory and a fifth of the time or less. The LU also serves crystals so dense (below some 3 Å³ per atom) that the Cholesky factorisation would fail or lose digits. Results agree to rounding. |
| `TM_EEQ_VECTORS=0` | Evaluate the sums over atom pairs of the CPU D4 charge model one pair at a time. By default whole vectors of pairs take them from tables of polynomials. Results agree to rounding. |
| `TM_FD3_PROFILE=1` | Time CUDA FourierD3 stages and publish them in the context's info dictionary. |
| `TM_LES_MESH=n` | Enable particle-mesh Ewald for fully periodic MACELES on CPU/CUDA from n atoms (default off). `TM_LES_MESH_ORDER` sets the even spline order (4–12, default 10). `TM_LES_MESH_OVERSAMPLE` sets mesh oversampling (1–16, default 2). |

</details>

<details>
<summary>Metal execution</summary>

| Setting | Effect |
| --- | --- |
| `TM_FASTMATH=0` | Compile specialised Metal kernels with strict floating-point rounding. |
| `TM_GPU_FORCES=1` | Compute Metal forces and virials on the GPU in fp32. Polar models still use host sums. |
| `TM_METAL_CONV_WM=0` | Use generic Metal attention convolution kernels. |
| `TM_METAL_FAST_GEMM=0` | Route all Metal matrix products through MPS, including small products. |
| `TM_METAL_GRAPH=0` | Use host neighbour lists for Metal driver rebuilds. |
| `TM_METAL_HOST_POST=0` | Use scalar loops for Metal's host geometry, force and virial work. |
| `TM_METAL_LIN_FUSED=0` / `=1` | Force separate (0) or fused (1) Metal linear kernels. By default eligible layers fuse up to 512 atoms. `TM_METAL_LIN_TILE` selects a tile height of 32 or 64. |
| `TM_METAL_MLP_LEAN=0` | Use separate passes for the cutoff and activation gradients in the Metal attention MLP. |
| `TM_METAL_POLAR_GROUP=0` | Run polar operations in program order on Metal. The default groups ready host operations to reduce GPU synchronisation. |
| `TM_FUSE=0` (Metal) | Keep the Metal convolution backward unfused. By default the receiver pass also stores the gradient with respect to each edge's sender features, and the sender pass sums those; this uses 4 bytes per edge, channel and input component (242 MB for MACE-MPA-0 medium at 1,536 atoms), and above 1 GiB the sender pass gathers the receivers' gradients instead, as with `TM_FUSE=0`. |
| `TM_METAL_QUINTIC=0` / `=1` | Try only cubic (0) or only quintic (1) tables in spline mode. Unset tries cubic first. Both settings respect the [Metal limits](#metal-spline-memory) and exact mode. |
| `TM_METAL_REPLAY=0` | Rebuild Metal matrix descriptors each call and submit the step in one command buffer. |
| `TM_TIMING=1` | Print Metal host, encoding and GPU timings. |

</details>

<details>
<summary>Experimental HIP compilation and replay</summary>

| Setting | Effect |
| --- | --- |
| `TM_HIP_RTC_ADD=1` | Opt into the experimental generated addition kernel. `TM_JIT=0` disables it. |
| `TM_HIP_RTC_SYMCON=1` | Compile [symmetric contractions](../guide/hip-runtime-preparation.md#compile-symmetric-contractions-on-demand) with HIPRTC for eager execution. `TM_JIT=0` disables generation. |
| `TM_HIP_SYMCON_NODES` | Evaluate one node per channel thread (default) or share coefficients across two adjacent nodes (`2`) in generated kernels. |
| `TM_SYMCON_JIT_PART`, `TM_SYMCON_JIT_MAX` | Limit walk nodes plus pairs per part and per operation. HIP defaults to 128 per part (64 with paired nodes), 20,000 overall. |
| `TM_HIP_RTC_LIBRARY` | Absolute path to the required HIPRTC provider. |
| `TM_HIP_RTC_CACHE` | Absolute persistent-cache directory. Unset for in-memory preparation only. |
| `TM_HIP_LINEAR_ROWS` | Try [grouped small linear maps](../guide/hip-runtime-preparation.md#compare-grouped-linear-maps) up to this many rows per product. Default 0 for hipBLAS. |
| `TM_HIP_SENDER=wave` | Experimental convolution sender with one channel slab per physical wave. Default `block`. Select before loading. |
| `TM_HIP_DOMAINS=1` | Try [distributed ROCm inference](../guide/hip.md#test-multiple-rocm-ranks) on short-range models with synchronous Gloo host staging. Also enable `TM_HIP_SIMULATION=1` for [distributed MD and relaxation](../guide/hip.md#run-simulations-across-rocm-ranks). |
| `TM_HIP_PIMD=1` | Try the [single-device path-integral sampler](../guide/hip-runtime-preparation.md#check-batched-bead-forces) on ROCm. |
| `TM_HIP_MD_FUSED=1` | Try [native ROCm MD kernels](../guide/hip.md#test-fused-integrator-halves) for eligible graph steps, centre-of-mass projection and scalar NVE controls. Disabled by `TM_MD_FUSED=0`. |
| `TM_HIP_MD_GRAPH=1` | Try [ROCm integrator capture](../guide/hip.md#compare-eager-and-captured-integration) with `TM_MD_SYNC` greater than one. |
| `TM_HIP_SIMULATION=1` | Try [MD and relaxation on ROCm](../guide/hip.md#try-md-and-relaxation-on-rocm) with single-head short-range models. |
| `TM_HIP_TORCHSIM=1` | Enable the experimental [torch-sim adapter on ROCm](../guide/hip.md#run-a-torch-sim-state-on-rocm). |
| `TM_HIP_POLAR=1` | Opt into experimental MACE-POLAR device kernels with float64 electrostatics. These calls run eagerly. |
| `TM_HIP_EXPERIMENTAL_GRAPH=1` | Opt into graph capture on eligible schedules. `TM_GRAPH=0` disables it. |

Qualification and limitations are in [Test experimental HIP execution modes](../guide/hip-runtime-preparation.md).

</details>

<details>
<summary>Intel Gaudi2 (in development)</summary>

| Setting | Effect |
| --- | --- |
| `TM_GAUDI_MALLOC=0` | Leave glibc's malloc settings alone. By default a `GaudiModel`, from its first step of at least 2^18 edges, keeps freed host memory in the heap (`M_MMAP_MAX=0`, `M_TRIM_THRESHOLD=INT_MAX`), which makes batches of more than about 10k atoms up to 23% faster (#404). Also skipped when any `MALLOC_*_` variable or `glibc.malloc` tunable is set. |

On a `GaudiModel`, `model.resident_md = True` enables the experimental card integrator for fixed-cell NVE
and constant-temperature NVT with Bussi or Langevin and `noise="hash"`. The default is `False`. Unsupported
batches use the host integrator. The direct `md_nve`, `md_nvt` and `relax_fire` methods run independently of this flag.

The other Gaudi2 variables are listed in [Run on Intel Gaudi2](../guide/gaudi.md).

</details>

### Deterministic CUDA sender sums

For fp32 the optional integer receiver uses one 64-bit sum per sender component
instead of storing a row for each edge. Values are rounded to the nearest
multiple of `2^-36`. A bound based on all graph slots, including inactive
neighbours, protects the sum even if every edge points to one sender. A
non-finite or out-of-range contribution makes the engine discard that call,
repeat it with per-edge rows and keep using rows for that convolution.
`TM_DEBUG=1` reports the selected path and retries. Check `conv_gx` and
`conv_gh_edge` in `engine.memory_report()` for the allocated bytes.
The two paths can differ by rounding. Compare forces and stress on your
model against fp64 before using the experimental option.

The CUDA memory report also has lifetime counters. Each host selection
increments one of `cuda_sender_fixed`, `cuda_sender_rows`, `cuda_sender_atomic`
or `cuda_sender_other`. A flagged convolution increments `cuda_sender_overflows`
before the retry. `cuda_graph_captures` includes executable updates.
`cuda_graph_replays` counts launches of an existing executable. A replay
reuses the captured sender selection without incrementing it.

Use `turbomace bench cuda-sender --model MODEL.tmace --output OUT.json`
on an unshared device with a two-interaction silicon model. Add `--sizes 8`
for a quick check or `--scale 0.74` for a compressed cell.

## Tunnelling splittings

`pimd_splitting` defaults to a fixed frame (`project_rotation=False`).
For an isolated molecule, `project_rotation=True` selects the
[rotationally projected sampler](../guide/pimd.md#freely-rotating-molecules).
Both paths default to 10 quadrature points, one replica per point,
a 0.25 fs timestep, 10 fs maximum thermostat time and `free_ring="cayley"`.
By default `run_dir=None` and `checkpoint_interval=0` leave no files.
With a directory, zero saves at completion and a positive integer also
saves every specified number of steps. Pass the total `steps` across jobs
when [resuming the sampler](../guide/pimd.md#resume-a-splitting-calculation).

## Classical umbrella windows

For `MD.run(..., bias=NativeBias(...))`, static `Restraint` and `Wall`
accept a finite scalar or one finite value per input structure for each of
`at` and `kappa`. Stiffnesses must be nonnegative. Supply distinct COLVAR
paths in the same input order. See [the worked example](../guide/md.md#batch-independent-umbrella-windows).

## External PLUMED biases

[Classical MD](../guide/md.md#bias-a-run-with-plumed) and [PIMD](../guide/pimd.md#use-a-plumed-centroid-bias) both take
`bias=PlumedBias(inputs, ...)`, one input per structure or walker. PLUMED is optional.

| Option | Default | Effect |
| --- | --- | --- |
| `policy` | `"managed"` | Check the tested input subset, with TurboMACE's checkpoints. `"passthrough"` hands a trusted file to PLUMED unchanged. |
| `continuation` | `False` | Passthrough only: resume with PLUMED's `RESTART` behaviour (MD `first_step`, PIMD checkpoints). |
| `backend` | `"python"` | PLUMED's Python binding; `"native"` for the optional C++ context; `"auto"` for native when it is installed. |
| `kernel`, `logs` | `None` | Override the kernel (default `PLUMED_KERNEL`) and the per-input log paths. |
| `charges` | `None` | Fixed atomic charges in elementary charges, one array per input. |

### What each driver supports

| | `MD.run` | `pimd` | `PlumedReplicas.run` |
| --- | --- | --- | --- |
| Managed inputs | [Tested subset](../guide/pimd.md#use-a-plumed-centroid-bias) | Tested subset | With `exchange=`: `RESTRAINT`, no `METAD` |
| Passthrough inputs | Any action in the kernel | Any action in the kernel | One shared `OPES_METAD` or `METAD` history |
| `backend` | `"python"` or `"native"` | `"python"` or `"native"` | `"python"`; either with `exchange=` |
| Extra kernel modules | Those the input uses, such as `PLUMED_OPES=1` | Those the input uses | `PLUMED_MPI=1` for a shared history |
| `ENERGY` (passthrough) | Yes | With `beads=1` | Not tested |
| Changing cell | Continuous barostats and isotropic random `MonteCarloBarostat` | Centroid barostat | No |
| Temperature `Ramp` | Managed inputs without `METAD` | No | No |
| Replica exchange | Managed inputs; `METAD` not under `MonteCarloBarostat` | No: use `DistanceRestraint` or `PlumedReplicas` | With `exchange=` |
| Several GPUs | No | `MultiGPU`, whole walkers | One per rank |
| Continue a managed run | No | From its checkpoints | From every rank's checkpoints |
| Continue a passthrough run | `first_step` and `continuation=True` | Checkpoints and `continuation=True` | Checkpoints, the shared files and `continuation=True` |
| `COMMITTOR` stop request | Ends that structure | Ends that walker | Refused |

- **Devices.** Tested on the CPU and CUDA. MD refuses Metal, whose state is float32. `MultiGPU.pimd` keeps each walker
  on one device.
- **Also refused.** In MD: `domains=`, HMA, structures that are periodic in some directions only, and Monte Carlo moves
  other than `MonteCarloBarostat`. The [MD guide](../guide/md.md#bias-a-run-with-plumed) gives the reasons. In `pimd`:
  Suzuki-Chin and PIGLET sampling, and Takahashi-Imada reweighting.
- **Cost.** A bias adds about 0.7 ms per MD step on a B200 and 0.2 ms on eight CPU threads
  ([benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/plumed-md-2026-12-16.md)).
  The [CPU comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/plumed-cpu-2026-12-26.md)
  covers individual walkers, complete MD and PIMD runs, and the effect of
  grid spacing on METAD bias energies and forces.

### Coordinate MPI ranks

For [a shared OPES or metadynamics history](../guide/pimd.md#share-a-plumed-history-across-mpi-walkers), pass an
`mpi4py` intracommunicator of at least two ranks to `PlumedReplicas`. Its `run` method takes
one ASE structure, one model, `bias=PlumedBias(..., policy="passthrough", backend="python")`
and fixed-cell `pimd` options per rank. It assigns `structure_ids` by group rank.
Model identities and inputs must match across ranks. Device placement may differ.
For [coordinated continuation](../guide/pimd.md#resume-a-shared-history), set
`continuation=True` only when all per-rank checkpoints and the shared PLUMED
files match. The driver reads the paths from the action that holds the history.

With `exchange=ReplicaExchange(interval)`, `run` instead takes one managed input with fixed restraints per rank
and [exchanges paths between neighbouring ranks](../guide/pimd.md#exchange-windows-between-mpi-ranks). Either
backend and any PLUMED kernel work.

The native context is built only with `-DTURBOMACE_PLUMED_ROOT=/path/to/plumed` at CMake configuration; see
[the build instructions](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#optional-native-plumed-context-852).

## Build options

Pass CMake settings through pip, for example
`python -m pip install . -Ccmake.define.TURBOMACE_CUDA=OFF`.
See [Installation](../getting-started/installation.md) for prerequisites.

| Option | Default | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` | Build CUDA when nvcc is available. Set `ON` to require CUDA or `OFF` for a build without it. |
| `CMAKE_CUDA_ARCHITECTURES` | Toolchain dependent | CUDA architecture list such as `80;90` for A100 and H100. |
| `TURBOMACE_METAL` | `AUTO` | Build Metal on macOS. Set `ON` or `OFF` to override detection. |
| `TURBOMACE_GAUDI_HCCL` | `OFF` | Include the optional HCCL bridge for direct Gaudi2 feature exchange. Requires a Gaudi build, `hccl.h` and the HCCL entry points in `libSynapse`. |
| `TURBOMACE_GAUDI` | `OFF` | Build the Intel Gaudi2 runtime libraries (`ON`, `OFF` or `AUTO`, which builds them when the Habana SDK is found). `TURBOMACE_SYNAPSE_INCLUDE` and `TURBOMACE_SYNAPSE_LIB` locate the SDK. |
| `TURBOMACE_HIP` | `OFF` | Build experimental Linux HIP support with ROCm, hipBLAS and hipCUB. Set `CMAKE_HIP_ARCHITECTURES` explicitly. |
| `TURBOMACE_DISPERSION` | `ON` | Include D3/D4 dispersion. |
| `TURBOMACE_OPENMP` | `ON` | Use OpenMP for CPU work and HIP host table preparation. |
| `TURBOMACE_NATIVE` | `OFF` | Optimise for the build machine's CPU. |
| `TURBOMACE_SIMD_BYTES` | Unset | Vector width of the CPU kernels in bytes, `16` or `32`. Unset: 32 on x86-64, 16 on other architectures. Applies to every file of the build; do not set `TM_SIMD_BYTES` through one language's compiler flags. |
| `TURBOMACE_ISA_VARIANTS` | `AUTO` | Build additional AVX2 and AVX-512 modules for portable x86-64 builds outside macOS. |
| `TURBOMACE_LAMMPS_LIB` | `ON` | Build the engine library for the LAMMPS plugin. |
| `TURBOMACE_LAMMPS_MARCH` | Toolchain dependent | Set the LAMMPS CPU library's target architecture. |
| `TURBOMACE_CUDA_ARCH` | Unset | CUDA architecture list read by the Conda-mode build script. For pip, use `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES`. |
| `TURBOMACE_PROFILE_CONV` | `OFF` | Instrument stages of the CPU convolution for profiling. |
