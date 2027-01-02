# Troubleshooting

## Which ASE workflows have a TurboMACE driver?

Use a driver when it can share work between structures or reuse results.
If your application needs a particular ASE algorithm, trajectory format or
observer, keep that driver and attach the [ASE calculator](guide/interfaces.md).
The two approaches can use the same model and ASE structures.

| Task | TurboMACE entry point | What it can reuse |
| --- | --- | --- |
| Evaluate an existing trajectory | [`iter_frame_batches`](guide/scans.md#re-evaluate-a-trajectory) | Batches or a neighbour list for small displacements |
| Fit volumes and elastic constants | [`equation_of_state` and `elastic_tensor`](guide/scans.md) | Exact periodic repeats, and equivalent strains on request |
| Compare surfaces and slip planes | [`surface_energies`, `adsorption_grid` and `stacking_fault_grid`](guide/scans.md#surface-energies-and-translations) | A common reference or equivalent sites on a rigid grid |
| Relax structures or run trajectories | [`Relaxation`](guide/relax.md) and [`MD`](guide/md.md) | Parallel batches, neighbour lists and device state |
| Connect two minima | [NEB, DyNEB and `AutoNEB`](guide/neb.md) | Energies and forces of unchanged images |
| Search for a saddle from one end | [`Dimer` and `MinimumModeFollowing`](guide/dimer.md) | Independent probes in the same batch |
| Explore low-energy structures | [`BasinHopping` and `MinimaHopping`](guide/hopping.md) | Independent quenches, accepted states and restart data |
| Find normal modes and phonon spectra | [`Vibrations` and `Phonons`](guide/vibrations.md) | Displacement forces, Fourier phases and eigenvectors |
| Calculate thermodynamic quantities | [Thermochemistry](guide/thermochemistry.md) | Modes and volume fits across temperatures and pressures |

Check each driver's constraints, units and stopping rules. For example,
the grids keep the in-plane shift fixed while allowing optional
[height relaxation](guide/scans.md#relax-the-height-at-each-site).
The hopping drivers quench at fixed cell. An adaptive band requires a
final check of all internal images.
A negative dimer curvature alone does not establish an index-one saddle.

## Why did autotune return auto?

The usual kernel can already be fastest. Calibration also keeps it when
no eligible alternative passes the accuracy check or the timing improvement
does not repeat. Inspect `report["timings_ms"]` on a fresh search.
Use `screen_calls` to distinguish short screens from full ones. A lower
screening time alone is insufficient. Check `confirmation_ms` for
repeat timings. If neither the screen nor the first confirmation saves 2%,
a further comparison cannot change the result. A candidate in `pruned_calls` passed the numerical check
but could no longer beat the fastest complete screen. The report omits
schedules that cannot run or fail the numerical check.

An `inner` entry reports the shorter list separately. A moving trajectory
may use only the original list, even when calibration finds a faster kernel
for the shorter one. A cached list has no timing samples.
The first lookup in a process reads the native library to identify the build.
To repeat the measurement on an idle GPU, call
`atoms.calc.autotune(atoms, refresh=True)`. See the
[eligibility rules](reference/configuration.md#cuda-forward-calibration).

## Why does MP-0 speed up more than MPA-0 on CUDA?

In the tested MP-0 medium checkpoint, eight projections after the second
convolution round entirely to zero in float32. The Python loader can
remove their inputs and dependent products. MPA-0 uses those projections.
Eligibility depends on the actual weights and operations in your export.
In CUDA fp32 exact mode this also saves 1,024 radial outputs per edge
in MP-0 medium. Existing files benefit on load. Spline preparation keeps
all columns until it has selected and validated the interpolation grid.
CUDA can then discard unused columns on devices where the active angular
coefficients exceed L2 cache capacity.

The reduced second convolution can also share a step in the force
calculation on three-element structures. Look for `shared angular
projection` with `TM_DEBUG=1`. This can save time even when the GPU
keeps the full spline table.

The optional `TM_PACK_ANGULAR=1` optimisation targets the first projection
on B200 in fp32 and mixed precision. Only 38 of 128 channels were active across its angular
blocks in MP-0 medium. All 128 were active in MPA-0 and OMAT-0.

## Why can B200 mixed results change when the composition changes?

Large multispecies graphs can use compensated TF32 for a shared
128-channel scalar and vector projection. Selection uses the current
element offsets each time the graph changes. A subsequent single-species
graph returns to the usual schedule. For a comparison with the previous
kernel, set `TM_SM100_MIXED_PROJECTION=0` before loading.

## Why can a larger skin affect a short CUDA force call?

The GPU can overlap force rows with the virial reduction when all the virial partial sums fit in one warp. Even inactive skin edges count towards the 4,096-edge limit.

## Do skin neighbours count towards the schedule limits?

They do when the convolutions read the whole neighbour list. On A100 or B200, a
call can instead move the neighbours inside the cutoff to the front of each
atom's list. The convolution schedules then count only those. See
[`TM_SKIN_ROWS`](reference/configuration.md).

## Why does reusing a CUDA model affect single-element timings?

The model can retain spline tables for previously encountered elements.
For small fp32 and mixed graphs it checks the species in the current
graph before reusing a projected table. Only one active element's
projection is retained. Alternating between pure elements can cost
more than repeated calls at fixed composition. Use `TM_DEBUG=1` to
check for `conv: preprojected` during setup.

## Why did the reduced fp64 basis stop being used?

The reduction is specific to the prepared elements and the intervals
that passed the numerical check. Motion can leave those intervals.
With `TM_DEBUG=1`, look for `conv basis: projection pad` and
`restoring full projection after support miss`. Exclude diagnostic
logging from time comparisons.

## Why can small MPA-0 timings change during an ASE run?

With automatic skin selection, a fixed cell with little motion can switch
to a shorter neighbour list. On B200, this can also change which density
kernel runs. With mixed precision on eligible graphs, a shorter list can
also switch the forward convolution to ordered fp32 spline rows.
A short-list hit can also avoid a second scan of the positions. The
calculator checks the current stream on each call and copies forces out
of its reusable buffer, so a later call leaves earlier forces intact.

Include the list build in trajectory timings and use an
explicit positive skin to measure a fixed list policy.

## Do new host positions invalidate CUDA replay?

On SM80 a list change can trigger an eager evaluation while the host
records the replacement. The next compatible call can replay that graph.

New coordinates are copied on each call. A resident graph reading a mapped staging buffer checks its address before replay. Replacing that buffer can require recapture.

## Does direct ASE output require angular packing?

No. On B200, a small single-system replay can skip a copy independently
of the model weights. Set `TM_STATIC_IO=0` to compare with staged output.

## Why can an fp32 rebuild on an A30 change linear arithmetic?

On an A30 or a part of an A100, a rebuild can move the padded graph outside
the 32–64 edges per atom range for compensated TF32. This selection applies
to eligible single-species spline models with folded density scaling. Set
`TM_LIN_TC=0` before loading to keep these products off. See [configuration](reference/configuration.md).

## Why do fp32 timings change above 1,024 atoms on an A100?

Eligible fp32 layers then take split-fp16 matrix products, as they do on a
B200 with `TM_LIN_TC=3`, where they take the place of the
[`tcgen05.mma` products](accuracy.md#fp32-linear-layers-on-data-centre-blackwell).
A smaller graph, a tiled calculation or a model with unsuitable channel
dimensions can keep the usual kernels. The option can change rounding and
uses extra storage for the packed weights. Benchmark again with
`TM_LIN_TC=0` in a fresh process.

## Why did CUDA MD rebuild less often during drift?

A common translation leaves every pair distance unchanged. After frequent
rebuilds or rollbacks, eligible [periodic batches](guide/md.md#collective-motion)
can measure relative displacement and cell contraction instead. Force
evaluation still uses the supplied positions on every step.

## Why did my NVT skin stay the same?

Runs often start from a [wide automatic skin](guide/md.md#neighbour-list-skin),
which this tuning leaves alone.
For at least 1,024 atoms the [SM100 schedule](guide/md.md#fixed-cell-nvt)
can skip unused virials without changing the skin. A numeric skin and
smaller fp32 or mixed cells also keep their width and skip the virials.
Smaller fp64 cells keep the ordinary schedule for fast initial motion.
Logging more often than every 10 steps or using a different thermostat
from Langevin or Bussi bypasses tuning.

## Why did the NVE run keep its usual skin?

Only smaller, slower cells are candidates for a narrower list, and only
without the [wide automatic skin](guide/md.md#neighbour-list-skin).
An explicit skin, frequent logging or a different ensemble bypasses
the automatic schedule. See [NVE scheduling](guide/md.md#sparse-output-nve).

## Is a first call the same as starting a fresh process?

A first evaluation at a new size can include allocation and kernel setup
even when the model is loaded. Time imports, loading, a first call at
the target size and repeated evaluations separately.

On B200 the Python file loader can use a background thread to load
kernel code during host work. `TM_CUDA_PRELOAD=0` leaves this to the
first use. Neither setting evaluates the model in the background.

On B200 a process can pay one-time costs for CUDA module loading and
library initialisation. Use separate processes when comparing the
default spline builder with `TM_TABLE_FIXED=0`.
The B200 NVE driver also reduces one-time PyTorch costs for eligible
systems. Set `TM_MD_FUSED=0` to compare all fused MD operations with
the tensor implementation.

## Will a defect be copied into every unit cell?

Only a defect already present at the same site in every copy can pass
the complete basis check. Patterns of up to 1,024 sites can include
several different defects as long as the whole pattern repeats. For a stationary crystal with a single vacancy,
a second check can group atoms with equivalent neighbourhoods and retain
distinct sites near the defect. Set `TM_CRYSTAL_AUTO=0` for a full-cell
control and add `skin=0` for a fresh neighbour search.

## Does calling compute again reuse the previous forces?

No. On eligible CUDA calls TurboMACE can keep a neighbour list and verify
it against the new structure. It recomputes the forces using the new
geometry. A fixed-cell rebuild can keep the bin table on the GPU while
replacing neighbour indices and periodic images. With a changed cell,
CUDA can still keep the species and system arrays. For eligible CUDA fp32 spline
calls with MP-0, MPA-0 or OMAT-0 and 8–32,768 atoms, a one-item list
keeps the batch axis and still allows reuse. A100 and B200 also cover
mixed precision and larger structures passed directly. See the
[limits by GPU and precision](guide/compute.md#automatic-neighbour-list-reuse). Even independent offsets
from one reference can fit within a 0.8 Å list. A dense list may
shrink to 0.48 Å after a new search centred on the observed positions.
In eligible fixed cells the centred list can also omit pairs based on
how far each endpoint moves. An atom can then trigger a rebuild before
it reaches half the global skin.
A fixed-cell CUDA call can reuse its submission arguments. It checks
motion again and returns independent force and stress arrays. Set `skin=0` to disable list reuse or choose a positive width.
See [automatic neighbour-list reuse](guide/compute.md#automatic-neighbour-list-reuse).

## Does quartic NVE speed up individual force evaluations?

The [opt-in integrator](guide/md.md#opt-in-quartic-nve) reduces how often MD calls
the full model. The individual force evaluation is unchanged. Short runs may spend
more time fitting the inner potential than they save during integration. Use the
ordinary driver for unsupported systems and to validate observables.

## My device is missing

Run `turbomace version` to see which backends were compiled, then `turbomace doctor` on the machine where the calculation will run. On a cluster, run the latter inside a compute job with a GPU allocation.

- **CUDA** needs the NVIDIA driver at run time. The Linux wheels include CUDA 13 for compute capability 8.0 or newer. It needs an NVIDIA driver for CUDA 13 (580 or newer) and a CUDA 13 build of PyTorch, PyPI's default on Linux. With a CUDA 12 build of PyTorch, install the CUDA 12 engine with `pip install "turbomace[cuda12]"`. `turbomace doctor` says why CUDA was not loaded. For T4 and RTX 20-series GPUs (SM75), [build from source](getting-started/installation.md#build-from-source) with an explicit target of `75`. This experimental path awaits hardware qualification. Devices below SM75 are unsupported. If specialised kernels fail to compile, check NVRTC and the [library settings](reference/configuration.md).
- **Apple GPUs** use `device="metal", precision="fp32"` when loading a model. PyTorch uses `mps` for its tensors.
- **AMD GPUs** use a separate Linux HIP build. Check the compiled architecture and the [HIP workflow guide](guide/hip.md).
- **Intel GPUs** have no TurboMACE backend yet. The [SYCL feasibility study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/sycl-receiver-2026-12-26.md) covers a receiver prototype checked on CPU and the GPU comparisons still needed.
- **Intel Gaudi2 cards** (in development) use `device="hpu", precision="fp32"`, which returns a `turbomace.gaudi.GaudiModel` that runs the whole network on one card and works with `compute`, the ASE calculator, `turbomace.md` and `turbomace.relax`. The runtime libraries need a source build with `TURBOMACE_GAUDI=ON`. `turbomace.gaudi.model.check_program(path)` lists anything a model needs that the backend does not run yet (attention blocks and polar models today). See the [Gaudi2 guide](guide/gaudi.md).

## Why does Metal use more memory when I add elements?

New element pairs can require a larger spline table. During a rebuild the
previous table may still be live while the engine fills its replacement.
Compare `spline_tables_peak` with `spline_tables` in `model.engine.memory_report()`.
An explicit [coefficient budget](reference/configuration.md#metal-spline-memory)
limits each table. Allow extra memory for the overlap and scratch buffers.

## Why does export fail with a missing torch.jit.load?

PyTorch 2.16 removed the loader for the TorchScript modules in MACE
checkpoints. [Install the export extra](getting-started/installation.md)
in a separate environment with PyTorch 2.3 through 2.15. You can keep
your existing environment for calculations with the resulting `.tmace` file.

## Why did my exported file get smaller?

The [exporter](guide/export.md#compact-symmetric-contractions) can remove
unreferenced symmetric contraction weights and products. The saving depends
on the checkpoint. Loading an older file leaves its tables intact.

## Why did merging save zero bytes?

The optional [merge](guide/export.md#merge-duplicate-contraction-paths)
requires a complete match up to sign. In `exact` mode one inexact sum in
any element or channel rules out that merge. Try `fp64` only if you can
accept rounding the combined weights and have checked the resulting model.

## Can I use a silicon export for silicon dioxide?

An export made with [`--single-element 14`](guide/export.md#export-for-one-element)
contains only silicon. Use the original model for any structure containing
oxygen. To prepare silicon first while retaining other elements, load the
ordinary export with `elements=[14]`.

## Does loading with `elements=[1, 8]` enable the two-element rewrite?

No. The loader uses that list as a preparation hint. Export with
[`--elements 1 8`](guide/export.md#export-for-a-subset-of-elements)
to remove all other species permanently. Only compatible two-element
exports in CUDA exact fp32 or fp64 use the shared radial projection.

## Will a single-element export speed up CUDA inference?

For compatible 128-channel models, `radial="exact"` in fp32 or fp64
can avoid computing 448 first-layer radial values and their derivatives
per edge. The default CUDA spline path already uses a separate optimisation.
Keep the same radial mode when comparing files.

## Why did factoring skip my model?

[`--factor-symcon`](guide/export.md#factor-cubic-moment-products) needs
cubic terms with reusable quadratic products. A model with only linear and
quadratic terms has no eligible products. The exporter also keeps the
original tables when regrouping fails to reduce the shared product count.

## My model rejects a structure

An unsupported-element error identifies atomic numbers missing from the model. When loading with `elements=`, include all species in the intended batch. A missing per-graph feature means the model needs metadata such as `atoms.info["total_charge"]` or `atoms.info["total_spin"]`. Use the values appropriate to the system. See [model inputs](guide/compute.md).

For a geometry error, check positions and cell vectors for non-finite values, overlapping atoms and duplicate periodic images. For a failed relaxation or MD run, inspect the warning for that structure before reusing its endpoint. The [relaxation](guide/relax.md) and [MD](guide/md.md) guides describe the result objects.

## My stress differs for a slab

TurboMACE divides the virial by the volume of the supplied cell. For an open axis, mace-torch can use an extended neighbour-search cell with a different volume. Compare the virials or use the same normalisation. Changing only the vacuum thickness changes the reported three-dimensional stress.

## The first calculation is slow

On B200, the first mixed calculation for MP-0 and MPA-0 medium can skip a compilation retry. The largest saving occurs when both the CUDA and TurboMACE caches are empty.

A later call can also pay a one-time capture cost. Eligible medium-sized mixed CUDA graphs on B200 wait for four calls with a matching key before capture. For a timing comparison, warm up past the capture step and compare with `TM_GRAPH=0` in a fresh process.

A CUDA model may also need CPU time to prepare the first layer. For large MPA-0 weight matrices an OpenMP build can divide the work by element. Keep the thread count within your CPU allocation.

The first call can build spline tables and compile model-specific GPU kernels. Warm up with the same model and elements before measuring throughput. To include neighbour-list construction in a benchmark, time the whole call to `compute`. See [timing and profiling](performance.md).

A CUDA kernel cache hit still leaves model preparation and allocation.
On B200, the engine can reuse validated spline interval counts for some
alloys and three-element fp64 materials such as BaTiO₃. Each load still
creates coefficients from the current weights.
The first write can cost more than an uncached search. Use
`TM_TABLE_CACHE=0` to measure this effect separately.

Even with disk-cache hits, the first MD trajectory can initialise
tensor operations and CUDA libraries. To measure that cost, start each
trial in a new process. A new model in an existing process can reuse
those libraries.

On a Gaudi2 card the first call at each new structure size compiles about 60 device recipes and records the
step's launches, so the second call replays them. A background thread then fuses the recorded launches into a
few larger recipes, which later calls use. Both kinds of recipe are cached on disk (`TM_GAUDI_RCACHE`), so a
later process mostly reads them back.

## Does faster CPU convolution require a new model file?

No. The AVX-512 engine selects the [backward kernels](performance.md#cpu-engine)
from the channel count in the loaded model. They affect force and stress
calls, so compare the same requested outputs when timing them.
The direct harmonic shortcut is independent of vector width. It requires
a paired edge and an identity coupling in the model.

## How can I shorten the first CPU call?

Try `radial="exact"` for a one-off calculation. For several evaluations per model,
`TM_TABLE_REACH=1` can reduce initial table preparation on CPU fp64. Set it
before loading the model. The initial saving depends on how much of the distance
range the current graph covers. See [short CPU jobs](guide/compute.md#short-cpu-jobs).

## Why does CUDA use one warp even with `TM_FWD_J=4`?

A split needs extra shared memory for the partial sums. Both two and four
warps use a buffer sized for the whole block. If it would exceed the device
limit, CUDA uses one warp per channel group. Set `TM_DEBUG=1` to see the
requested byte count.

## Why does the fastest CUDA setting depend on system size?

On A100 and B200, eligible mixed layers can switch matrix kernels at 256 and 512 atoms,
respectively. Above 64 directed edges per atom on average, eligible forward products still
switch there up to 80 edges per atom and reverse products up to 128. Others keep the
small-row path through 768 atoms. A larger skin can delay the switch.
Small fp32 and fp64 graphs can change how many warps share a forward sum.
For repeated fp32 and mixed calls at 1,280–4,096 atoms, the fifth call can include CUDA
graph capture. This includes eligible fp32 ASE calls with prepared image shifts at
1,280–2,048 atoms on SM80. Warm up on the same topology before measuring steady-state latency.
For larger fp32 and fp64 calls, the forward pass can schedule the same 32 channels
across nearby receivers. This depends on the number of atoms and the convolution shape.
It works on disordered structures as well as crystals.
On A100, the fixed-width fp32 path at 1,024–2,048 atoms uses ordinary fp32
arithmetic. Setting `TM_LIN_BIG_BN=64` selects generic 64-column kernels.
On A100, changing the number of species can change the dimensions of the first-layer
basis products. For mixed precision at 512 or more active rows, the engine can then
switch between fixed dimensions and a general matrix kernel.
A100 can also change the width of the forward convolution on mixed graphs of
48–96 atoms. The choice depends on the average number of edges per atom.
From 1,536 atoms, a mixed linear layer may reuse activations across 128
columns when the layer has enough work for two blocks per streaming
multiprocessor. The threshold depends on the angular channels in the layer.

An A100 can also evaluate density and repulsion together for MPA-0. The shared pass requires 32–64 edges per atom on average. Raising the skin can take a graph outside that range.
Across all three precisions, the backward convolution can change how it divides neighbours
among blocks as the graph grows. Two cells with the same atom count can therefore run
different kernels if their neighbour counts differ. See [A100 timing](performance.md#single-call-timing-on-a100).

The number of elements also matters. On B200, a large oxide can group first-layer edges by sender
element and pair the harmonic sums. A single-element crystal of the same size skips that grouping
by default.

On B200, the mixed linear kernel uses the layer dimensions and atom count to estimate how many tiles can run concurrently. Forcing `TM_MX_BN=128` can bypass the fixed-dimension kernel even when the automatic tile width is also 128.

For mixed precision on B200, large calls can read precomputed spline locations directly. The ordered forward kernel also uses fp32 spline coefficients, so results can differ slightly from an explicitly selected compact table (`TM_MX_H16=2`). If the graph needs wider indices or the workspace cannot hold the records, the engine can select a different kernel.

On eligible B200 calls, the packed density pass also fills existing
convolution buffers. This adds no persistent storage per edge.
The split MPA-0 export already stores the density columns together.
It can fuse repulsion on eligible B200 cells without a packed copy.
The standard export is still preferable for small systems.

B200 density packing uses an extra 32 bytes per spline interval in
fp32 and mixed precision or 64 bytes in fp64. This copy counts toward the
spline budget and uses at most
1 MiB. The original columns remain available to smaller calls.

The B200 density contraction uses one thread per channel in all three precisions. Its 128-channel
specialisation can run even on an odd number of atoms because each block
handles one atom. It works independently of how the neighbour list is split.

The standard B200 MPA-0 schedule accepts a wider list in fp32 and mixed
than in fp64. The mean degree includes neighbours in the skin. A graph
with 70 neighbours per atom may therefore use a shared pass only in
the lower precisions.

On a single system with at least 2,048 atoms, the fp32 and mixed
receivers can reduce three Cartesian angular derivatives directly.
This requires the original angular coupling coefficients. Batches and
modified coupling maps retain the general reduction.

On smaller MPA-0 graphs, B200 can split a neighbour list across two warps per receiver. Increasing the atom count or widening the skin can change the schedule. See the [density and repulsion settings](reference/configuration.md).

A repeated unit can contain more than 511 distinct displacement magnitudes
in total. Each axis has its own limit of 511 nonzero values. Many decimal crystals qualify when a single lattice construction
reproduces the original coordinates and shifts exactly. Otherwise, the
directly computed vectors must match exactly.

On A100 and B200, removing one atom can leave a species range with an incomplete matrix
tile. An eligible 512-atom fp32 graph can therefore take less time than a 511-atom graph.
A synchronous replay can avoid a separate transfer of energy, forces and virial to the host.
This applies on A100 through 768 atoms in fp32, mixed and fp64 and on B200 through 1,280 atoms in all three precisions. The number of calls needed for capture depends on size and precision.

On B200, eligible small 128-channel fp32 products keep their specialised arithmetic on a partially filled final tile by checking the row bounds. Other products can switch to the general kernel when a species segment ends partway through a tile. The dimensions of every term and the species counts matter. At 769–1,024 atoms, ordinary fp32 products with 128 channels in every block can still use small tiles when floating atomic reductions are enabled.

The number of receiver rows determines how much work the GPU can run in parallel.
On a B200, processing two channels per thread helped large fp32 silicon systems but
slowed a 512-atom MPA-0 calculation. Compare [warmed calls](performance.md#single-call-timing-on-b200)
at your target size before overriding the schedule.

At 3–8 atoms per streaming multiprocessor and 32–64 edges per atom on average,
B200 can stage mixed forward layers in shared memory. Eligible automatic
calls above four through six atoms per SM use two channels per lane.
Use `TM_FWD_J=1` in a fresh process to compare with one warp.
For a comparison with one channel, start a new process with `TM_FWD_CPT=1`.
This override leaves the receiver and first-layer basis schedules in place. It also disables paired channel arithmetic in the B200 fp32 forward pass.

## Why can an ASE call take longer after several small displacements?

The default CUDA calculator may build a second, shorter list on call
16, 128 or 256 of the same outer list. The [trial schedule](guide/compute.md#ase-calculator-lists)
depends on the atom count and GPU.
Further calls can recover that cost if the positions
remain close and the cell stays fixed. For short sequences, set the outer
skin explicitly to keep just the ordinary list. Use `skin=1.0` below
1,024 atoms and `skin=0.5` above that range.

## Why does a periodic cell still run the full graph?

Periodicity alone does not guarantee repeated local environments. Independent
displacements, floating-point differences between translated cells and
asymmetric neighbour lists can
prevent [exact grouping](guide/compute.md#repeated-crystals). If at least 90%
of first-round labels or 50% of final labels are distinct, the full graph runs.
Automatic grouping on SM100 requires at least fourfold compression of
both rows and edges. A verified lattice with a short species motif can
qualify on the first call from 4,096 atoms. Other inputs need repeated calls
at unchanged positions. For a moving structure use
`compute(atoms, skin=0.5)` on CPU or CUDA to reuse the neighbour list.

## Why is a strain scan faster than passing deformed atoms?

The explicit scan already knows that the deformation applies everywhere.
For eligible SM100 repeats, the explicit scan verifies the periodic
basis once. The [automatic check](guide/compute.md#automatic-cell-recognition)
reads all positions and verifies every copy on each call. It can reuse
the small neighbour list when the deformation stays within its bounds. Rattled sites or independently rounded coordinates
may require the ordinary full evaluation.

## Does the prepared basis cache energy or forces?

No. Every call verifies the incoming geometry and species and evaluates
the model again. The prepared data describe the periodic basis, its
reference geometry and its neighbour list.

## Can I combine automatic cell recognition with resident graph grouping?

Yes. They use different entry points and can run successively on the
same model. The reduced basis already represents every translation, so
the two speedups do not multiply. For individual moves in an otherwise
fixed cell, see [fixed background updates](guide/compute.md#fixed-background-updates).

## Can the cell change during a grouped calculation?

Yes, if all fractional coordinates stay fixed. Use
[homogeneous strain](guide/compute.md#homogeneous-strain) with a
reference crystal and supply the full deformation matrix on each call.
Prepare a new reference when the internal coordinates change.

## Why can an fp64 result change at the same spline tolerance?

A coarse Bessel segment may get more intervals when the table has spare
capacity. Repeated neighbour distances can amplify a small interpolation
error. Check the [grid criteria](accuracy.md#bessel-tables) and
compare with the exact radial network when a result is sensitive to the
table budget.

## Why can the result change after evaluating another material?

Adding a new element can change the radial spline grid. For reproducible
comparisons, [prepare the full set of elements](accuracy.md#changing-composition-on-cuda)
before the first call. CUDA still uses only active elements for the first-layer basis.

The CUDA diagnostic `conv basis: in use` appears on the first use of
the radial basis in a layer. A dense two-species system can trigger
it below 200 atoms. Subsequent graphs need no new message.

On CUDA, `small joint receiver` in `TM_DEBUG=1` output means that the fp32
backward pass combines angular derivatives for a single dense graph below 2,048 atoms.
A dense two-species graph can qualify at 64 atoms even below two
atoms per streaming multiprocessor. An ordered receiver can take
precedence. The message appears only when
the joint kernel is selected for launch.
The message `factored joint radial derivative` also appears for larger
graphs when the joint kernel shares radial sums. `TM_RECV_RADIAL=0`
restores per-path accumulation without forcing a receiver schedule.
The compact SM100 receiver can use this sum in mixed precision too.
Deterministic calls keep their previous sums.

On B200, `SM100 medium paired fp32 forward` means that each lane processes
two channels. With 148 SMs, this message can appear from 593 through
3,551 atoms. The message `SM100 shared ordered forward` identifies the
one-block-per-receiver schedule at 297–592 atoms and, for shorter shells,
889–1,184 atoms. Set `TM_FWD_CPT=1` in a fresh process to compare the single-channel
kernel on the same graph.

On A100, `generating SM80 float4 joint receiver` means the engine
generated a four-wide backward kernel. A separate `small joint receiver`
message confirms selection on a small graph. Compilation alone does
not confirm which kernel ran.

`SM80 joint block sums` indicates that the launch uses four-warp reduction.
It requires more than 12 atoms per streaming multiprocessor and at least
32 edges per atom on average.

On A100, `SM80 slab grid` shows the forward tile size. It can appear
from 1,024 atoms in fp32 (896 for eligible dense two-species graphs)
or 2,048 in fp64. Eligible large
fp64 graphs use `rows=2048`. Changing the neighbour skin can move the mean
edge count outside the eligible range and restore `rows=128`.

On an RTX 3060, eligible fp32 graphs now use the same convolution schedule
at 8,000 and 8,192 atoms. It starts at 216 atoms for one prepared species
and 512 atoms for three. The mean neighbour count
including skin can still change which schedule runs.
For eligible SM86 graphs, `SM86 slab grid` in the debug output describes
how the GPU schedules forward convolution. `SM86 spline row reuse` means
the kernel can keep coefficients across consecutive lookups. The
`channels=16` label counts the channels in each half warp. Each receiver
uses its own edge list and each edge still uses its own distance. Set `TM_FWD_CPT=1` in a fresh
process to compare schedules while keeping the same spline coefficients.
`SM86 unsplit receiver` means a small single-species cell uses one
edge group per channel block. To isolate the backward pass, set only
`TM_RECV_STAGE=32` and check that `SM86 receiver slabs` disappears
from the debug output. For SrTiO₃, check
that the model has three prepared species and the neighbour list averages
64–100 directed edges per atom, including skin edges.
`SM86 ordered receiver` means that the backward pass also uses the
forward permutation. On silicon, look for `channels=32` and a mean of
32–64 directed edges per atom. With `TM_CONV_ORDER=0` the receiver
visits neighbours in list order and only groups channels for three species.
In default mixed precision, `SM86 spline row reuse` means the forward
pass reads the original fp32 coefficients. Set `TM_FWD_CPT=2` to keep
the compact forward kernel while retaining receiver grouping.

On SM80 and SM86, a single-element fp32 MPA-0 model can use a different grid
from the host builder. Set `TM_GRID_STEPS=1` before loading for the
ordinary adaptive search on both. Check `TM_DEBUG=1` for the selected
interval count.

If you set `TM_GRID_STEPS=2`, the B200 device builder can use a smaller
grid than the host builder for single-element fp64 MPA-0 medium. Unset
it on both runs for a direct comparison. The same applies to the optional
fixed interval budget (`TM_GRID_STEPS=3`) in all three B200 precisions.
Check that both runs use the same export. An experimental split MPA-0
file lets B200 choose a separate grid for the last convolution in all
three precisions.
Rounding differences can remain.

The B200 density kernel uses the set of elements prepared by the model.
Once that set grows, a one-element input can still take the general path.
Declare the same `elements` in both runs when comparing timing.
For large B200 fp64 calls, check the number of atoms per element too.
A partial 64-row segment can prevent the grouped linear kernel from
sharing the density scale across output channels.

## My calculation runs out of GPU memory

For a batch using CUDA’s device neighbour list or HIP host inputs, lower `max_atoms` to limit atoms per engine call. A single structure must still fit by itself. For a large structure, check [tiling and domain decomposition](guide/large-systems.md). Use the [capability matrix](reference/capabilities.md) to check device support.

## How much GPU memory does a small system need?

About 1 GB, of which most belongs to CUDA and not to the structure. CUDA reserves a stack for every thread that the GPU can hold, 296 MiB on a B200 and 216 MiB on an A100, and TurboMACE needs almost none of it. If you run many processes on one GPU, set `TM_CUDA_STACK=0` before loading the first model:

```bash
TM_CUDA_STACK=0 python md.py
```

For 320 atoms with MACE-MPA-0 medium in fp32 this lowers the peak from 990 to 708 MiB on a B200 and from 814 to 612 MiB on a 40 GB A100. Energies and forces are the same bits, and CUDA raises the limit by itself for kernels that need more. It cannot do so for kernels with recursion or function pointers. The limit holds for the whole process, so leave it alone if another library runs such kernels there.

## Why does my fp32 spline table have 1,800 columns?

The 1,794 weights in an MPA-0 row are followed by six unused slots.
Together with a one-time 112-byte offset, this aligns the second
convolution's first coefficient to 128 bytes in every row. CUDA drops
the padding first if space is tight. The file and grid are unchanged.

## Why does a CUDA model keep spline data in host memory?

If GPU preparation runs out of scratch space or you set `TM_TABLE_DEVICE=0`, the host builder retains rows to reuse when the element set grows. The default fp32 host path keeps these rows in the same order as the GPU.

## My CPU spline tables exceed their budget

The CPU's [B-spline tables](accuracy.md#b-spline-tables) of MACE-MPA-0 for 12 elements take 0.4 GB in fp64, an eighth of its cubic tables, so few models reach the budget. If yours does, use `radial="exact"` or, if host memory permits, raise the budget above the 4 GiB default with `spline_mem_budget=8 << 30`. To reduce initial table preparation, load only the elements the intended structures use. See [configuration](reference/configuration.md).

## Can I reduce memory during RFO relaxation?

Large CUDA batches use compact storage automatically. Set `TM_RELAX_SUBSPACE=compact` to request it for smaller batches, or `1` for the earlier dense storage. Plan for a dense fallback if the update rank grows. For long runs with limited memory, consider L-BFGS.

## I need a Hessian or gradients of the weights

For second derivatives through the PyTorch op, use a CPU or CUDA float64 model with `radial="exact"`. For weight gradients and force matching, use the differentiable training implementation. See [training and higher derivatives](guide/training.md).

## Why did a large CUDA calculation slow down after offloading?

The calculator can rebuild neighbours to avoid holding a large explicit edge list. An explicit positive ASE skin retains the list if it fits. With `TM_H_STREAM_FWD=1`, sender rows also move back from host memory during the forward pass. Leave this option off when ordinary tiling fits. See [large systems](guide/large-systems.md).

## Do several PLUMED walkers share their history automatically?

Each ordinary `PlumedBias` input has its own context. To share a history, use
[`PlumedReplicas`](guide/pimd.md#share-a-plumed-history-across-mpi-walkers) with
`OPES_METAD` or `METAD` and `WALKERS_MPI`. Use one bead for classical dynamics through this interface.
Use the same model and model inputs on every rank. Each rank can use its own GPU.
Pointing independent walkers at the same output file risks corrupting it.
To continue a group, keep its [shared files and rank checkpoints](guide/pimd.md#resume-a-shared-history)
together.

## Which window follows a structure when MD splits the batch?

The input order determines the static centre, stiffness and COLVAR path.
Keep these arrays in step with the structures when reordering your inputs.
`structure_ids` selects the random streams independently.

## Can I use an existing PLUMED file?

Yes. Pass a trusted file with `PlumedBias("plumed.dat", policy="passthrough")` as `bias=` to `MD.run` or `pimd`, with a
kernel that includes the modules the file uses (OPES, for example, needs `PLUMED_OPES=1 bash
build_tools/install_plumed.sh`). PLUMED reads the input and owns its files. Actions still need the data the driver
supplies: fixed charges come from `charges=`, and `ENERGY` gets the model's energy (one bead in PIMD). A
[table](reference/configuration.md#what-each-driver-supports) lists what each driver supports, and the guides explain it:
[MD](guide/md.md#bias-a-run-with-plumed) and [PIMD](guide/pimd.md#use-a-plumed-centroid-bias).
The [angle wall example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/plumed_passthrough.py) runs one
file in both drivers.

## Why does CUDA search the grid again when I add an element?

A new pair can change the column maxima used to scale interpolation errors. A pair can reuse its coefficients after the search confirms the same grid.

## Why does CUDA use a spline after the cubic table exceeds the budget?

[B-spline tables](accuracy.md#b-spline-tables) are several times smaller at the
same tolerance. CUDA tries them when even the smallest remaining cubic grid would
exceed the budget. If they do not fit either, it tries quintic tables with six
coefficients per column and then uses the exact network. Set `TM_BSPLINE=0` before
loading to skip the B-splines, or `TM_CUDA_QUINTIC=0` to try cubic tables alone.

Eligible A100 and B200 runs can reuse interval counts from the kernel cache.
CUDA checks the grid against the current tolerance and builds fresh coefficients.
Set `TM_TABLE_CACHE=0` to repeat the search. See the
[configuration reference](reference/configuration.md) for the other controls.

## Does reusing a hidden projection skip validation?

No. A100 and B200 can reuse the last hidden projection in the same thread
when the weights match byte for byte. CUDA still checks reconstruction
on the current held-out rows before accepting the basis. Set
`TM_BASIS_CHECK_DEVICE=0` before loading to disable reuse and check on
the CPU. This is independent of the spline interval cache.

## Can I alternate energy-only and force calls with CUDA splines?

Yes. Pass `forces=False, stress=False` to `model.compute` for energy alone.
On a full graph, CUDA skips quintic derivative evaluation for that call
and computes the derivatives again for forces or stress. It keeps the
workspace allocated for later calls.

## Why does one rank still dominate after balancing the slabs?

Dense regions can lie on opposite sides of a cut in adjacent slabs. Try
[staggered cuts](guide/large-systems.md#checkpoint-and-balance-long-runs)
when two or more axes are split. On eligible four-GPU jobs the driver
compares both axis orders automatically when you request rebalancing.
Check the transfer cost and time per step.
