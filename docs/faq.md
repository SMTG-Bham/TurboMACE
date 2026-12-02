# FAQ and troubleshooting

## AMD GPUs (HIP)

For repeated HIP host graphs, may fresh NumPy arrays share a version? Yes, when species/system/edge values and dimensions are unchanged; the version describes immutable topology values, not pointer identity. Change it when those values change. Positions and Cartesian shifts can change at the same version and are always uploaded. #218 passes MI210 correctness/direct-copy and strict124 checks; minimal reversed-order graph/ASE timing also passes. The report retains the initial control-path limitation and limits the timing claims to the measured small fixture.

### Can I differentiate resident ROCm energies?

Use `turbomace.torch_op.energy` for first-order position gradients, including weighted batches.
`compute_torch` itself returns detached outputs. Exported model weights are fixed; higher derivatives
and gradients of shifts, cells or total charges are unsupported. Resident dispersion remains rejected.

HIP independent multi-GPU inference is qualified on MI210 (#246); explicit `hip:N` models use native per-device guards. HIP multi-GPU MD, relaxation and domain decomposition remain unsupported.

On dynamic LibSci, HIP serializes cold batched spline MLP evaluation to avoid the concurrent host DGEMM fault reproduced with LibSci 25.09 on ARCHER2. Cached-table GPU execution stays parallel; changing stack size or selecting heap allocation did not resolve that reproduction. Other providers and static/unknown BLAS builds keep their existing path.
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


Can HIP receiver tiling reduce memory? The MI210-qualified HIP path (#214/#228/#230) exposes explicit receiver rows, keep/replay and eager/lazy lists. Automatic receiver sizing remains disabled. Exact radial weights, geometry and virials are still full-graph; replay may not recover their allocation failures. Host-array automatic keep retries a typed OOM once with replay, but forced keep does not silently change policy. See [compute](guide/compute.md).

Can HIP add D3/D4? MI210-qualified #215 enables an explicit host correction via `Dispersion(...)`. MACE inference stays on HIP, then host float64 D3/D4 adds to returned outputs. It requires compiled host dispersion; resident paths fail rather than silently copying or omitting the correction. D4 accepts only fully periodic or nonperiodic systems and keeps its dense host EEQ cost. See [dispersion](guide/dispersion.md).

## Choosing settings

### Why does CUDA report that graph replay needs host synchronization?

Lazy tile sender lists, per-tile receiver blocks and host-offload statistics under `TM_DEBUG` read
metadata back during tiled gradient evaluation. CUDA forbids that synchronization inside a captured
graph. TurboMACE runs these schedules directly and warns once, including when `TM_GRAPH=1`.
The selected memory plan and numerical work are retained. Ordinary stored-list tiles and energy-only
calls can still replay; `TM_GRAPH=0` explicitly selects direct execution without this warning.

### Can a CUDA counts-only graph switch geometry modes without rebuilding?

Yes. With its cell list retained and topology unchanged, a graph from `prepare_graph_counts` can use the
same version while `engine.tile_geometry` switches between `1` and `0`. Edges discarded after host-offload
planning are materialised again when graph-sized geometry needs them. Changes to topology, species or system
assignments still need a new version. See {doc}`guide/compute`.

### Can I run on AMD GPUs or native Windows?

`TURBOMACE_HIP=ON` builds experimental Linux HIP inference. `device="hip"` supports host arrays and
the default ASE path, in fp64/fp32 with exact or spline radial evaluation. Its synthetic-model numerical
suite passed on ARCHER2 MI210 (`gfx90a`, ROCm 6.3.4) on 11 November 2026. Radeon/wave32 execution
remains unqualified. The [MI210 host-workflow comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes its 124-case 3% timing gate. GPU neighbour search, MD/relax, torch-sim,
domain decomposition is explicitly rejected for now; independent multi-GPU inference is being qualified separately.
HIP interaction-layer checkpointing is opt-in (`model.engine.checkpointing=True`, or
`auto_checkpoint=-1` for memory-based selection); its default remains off. Its
[MI210 report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) records replay cost, arena versus
total-owned memory savings and calibrated pressure recovery separately from initial inference.
Typed allocation failures can be handled by the caller; a ROCm/HSA process abort under extreme
exhaustion cannot. Controlled checkpoint pressure tests retain a 512 MiB reserve and do not
establish universal out-of-memory recovery.
CPU/CUDA builds currently contain Unix/GNU assumptions and have no native Windows qualification;
Metal requires macOS. Windows can be used for authoring and WSL for Linux host builds/tests, which does
not qualify AMD execution. See {doc}`getting-started/installation`.

HIP also supports host-batched Vibrations and Phonons with ASE analysis on the host. Its existing constraints,
model-feature restrictions and failed-input isolation apply; native MD and relaxation remain unavailable.

The resident tensor/stream/prepared-graph cluster is experimental and awaiting GPU qualification.
ROCm tensors use Torch `cuda:N` names while native model selection remains `hip:N`; initialize
ROCm Torch before native model creation. Host-only HIP inference still needs no ROCm Torch build.
Read the compute guide for allocator lifetimes, output aliases and the single-instance contract.

### How does an AMD batch recover from running out of memory?

`model.compute(structures, max_atoms=...)` splits HIP host batches in input order. By default it
estimates a budget from native free GPU memory; a single structure runs alone even if larger than the
budget. Native allocation failures release temporary workspace, group remaining structures by species
and retry smaller chunks with only their own species tables. Results return in their original order.
A single structure gets one retry after discarding unused species. A structure
that still cannot fit raises `turbomace._hip.OutOfMemoryError`; other runtime errors are not retried.
There is no receiver tiling yet, so reducing a batch cannot make an oversized individual structure fit.

HIP spline tables are built on host OpenMP threads, including with a GNU C++
compiler. Set `OMP_NUM_THREADS` to the reserved CPU count. A build with
`TURBOMACE_OPENMP=OFF` remains serial; GPU kernel execution uses the same HIP path.

The [MI210 report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md) records the cold setup and a passing warm
3% gate; parallel setup uses more host memory, so reserve host memory as well as CPU cores for it. Speed figures for
the MI210 are left out until they are measured again (#366).

### fp64 or fp32?

fp64 (the default) agrees with mace-torch to about 1e-10 eV/atom. fp32 is faster (1.3-2 times on GPUs; 1.5-1.8 times on
the CPU for MACE-OMAT-0 medium on one Ice Lake socket, see {doc}`performance`) and agrees to
about 1e-7 eV/atom and 3e-6 eV/Å, far below the model's own error; it is the usual choice for MD and
relaxations on GPUs and works on the CPU too. Metal supports only fp32. See {doc}`accuracy`.

### Why are the radial functions splines?

Evaluating the radial network for every pair of atoms is a large part of the cost, so TurboMACE tabulates it
once, to a relative accuracy of `spline_tol` (default `1e-7`). `radial="exact"` evaluates the network
directly (CPU and CUDA): slower, but identical to mace-torch to rounding. Use it to check results, or for
finite-difference second derivatives.

### `turbomace.relax` / `turbomace.md`, ASE or torch-sim?

For many structures, or long runs, use `turbomace.relax` and `turbomace.md`: they batch structures on the
device with one host synchronisation per step and are several times faster than torch-sim with the same
engine ({doc}`performance`). Use the ASE calculator when you need an ASE workflow (phonons, NEB, ASE's own
optimisers or MD), and the torch-sim model inside torch-sim pipelines. See {doc}`guide/interfaces`.

### Can I run on an Intel Gaudi2 card?

Yes, in development: `tm.load(path, device="hpu", precision="fp32")` returns a `turbomace.gaudi.GaudiModel` that
runs the whole network on one card and works with `compute`, the ASE calculator, `turbomace.md` and
`turbomace.relax`. `turbomace.gaudi.model.check_program(path)` lists anything a model needs that the backend does
not run yet (attention blocks and polar models today). Setup, limits and timings are in {doc}`guide/gaudi`.

### Why does a slab have a stress, and why does it differ from mace-torch's?

Any cell whose vectors span a positive volume gets `virial / V_cell` (#552), so a vacuum-padded slab can relax its
in-plane cell (`ExpCell(mask=[1, 1, 0, 0, 0, 1])`, {doc}`guide/relax`). mace-torch divides the same virial by the
volume its neighbour search extends along the open axes, which depends on where the atoms are, so its value differs
by the ratio of the two volumes. Components along an open axis are virial terms, not a pressure the slab could hold.

### How do I use several GPUs?

For many independent structures, {doc}`guide/multi-gpu` (one process). For one structure too large for a GPU,
or one large MD run, {doc}`guide/large-systems` (one process per GPU).

### How many beads, and what timestep, for path-integral MD?

The number of beads needed grows with `beta hbar omega_max`, the highest vibrational frequency over `kB T`. For
O-H stretches at 300 K, 32 beads converge the kinetic energy to about 1%, and 6-8 beads are enough for heavy
atoms or high temperatures. Converge the observable you need in both `beads` and `timestep`. The free
ring-polymer step is exact, but the splitting still has resonances, so 0.25-0.5 fs is typical with hydrogens
({doc}`guide/pimd`).

For equilibrium sampling with fewer beads, the {doc}`Suzuki–Chin action <guide/suzuki-chin>` uses additional
force evaluations, and {doc}`PIGLET <guide/piglet>` uses a fit for the temperature, frequencies and bead count.
The {doc}`issue inventory <development/pimd-handover-wip>` identifies the published harmonic checks and
outstanding liquid-water comparisons for each method.

For runs dominated by neighbour rebuilds, `TM_PIMD_CENTROID=1` shares centroid candidate lists across beads.
It is opt-in because the extra candidate pairs can slow force evaluation; compare the full run using
`bench.pimd --neighbor-list bead` and `--neighbor-list centroid`.

### Is path-integral MD time physical time?

No. `turbomace.pimd.pimd` samples the quantum canonical ensemble: averages are exact as the number of beads
grows, but the bead dynamics (and its thermostat) is a sampling device. Use it for static properties such as
energies, radii of gyration, structure and free energies, not for time correlation functions. For approximate
quantum dynamics use `turbomace.pimd.rpmd` (RPMD or TRPMD, {doc}`guide/pimd`): it starts from canonical samples,
runs the ring polymer with the physical masses and no thermostat on the centroid, and returns Kubo-transformed
centroid correlation functions in fs. A free-energy profile along a CV of the centroid
(an umbrella window, metadynamics) is a centroid PMF. It is in general not the free energy of the same CV
evaluated on the beads.

## Errors and warnings

### I see a `TurboMACEWarning`

TurboMACE took a slower path than usual (for example the spline tables exceed their memory budget, or the
CUDA kernels could not be specialised for the model), or a spline table missed its accuracy target. Results
are still correct. {doc}`reference/configuration` lists every case and how to turn the warning into an error;
`model.notices` holds the messages.

### Steps became much slower after adding an element

The spline tables of models whose radial functions depend on the element pair (MACE-OMAT-0, MACE-MPA-0) grow
with the number of element pairs present. Past the memory budget the CPU and CUDA switch to the exact radial
network, with a `TurboMACEWarning`. Raise the budget (`load(..., spline_mem_budget=4 << 30)`) or `spline_tol`.
Passing a long `elements=` list makes it worse, not better.

### `ValueError: elements [...] are not supported by this model`

The structure (or `elements=`) contains an element the model was not trained on. `model.atomic_numbers` lists
the supported ones.

### `RuntimeError` about coincident atoms or non-finite geometry

Two atoms, or an atom and a periodic image of an atom, are at the same position, or a position or the cell is
NaN or infinite. Fix the structure; the model stays usable for the next call.

### `ValueError: model needs per-graph feature ...`

The model is conditioned on a feature such as total charge or spin, and it has no default. Set it on the
structure, for example `atoms.info["total_charge"] = -1` and `atoms.info["total_spin"] = 2`.

### `ValueError: radial=... was passed with an already loaded model`

`radial` and `spline_tol` belong to the model. Set them in `turbomace.load(...)` and pass the loaded model to
the calculator or torch-sim model without them.

### `ValueError` for `device="mps"`, or fp64 on a Mac GPU

The device name is `"metal"`, and Apple GPUs need `precision="fp32"`:
`turbomace.load("model.tmace", device="metal", precision="fp32")`.

### `NotImplementedError` from `constraints`

Some constraints do not combine with some barostats, with `domains=` or with `StrainCell` (bond and internal
coordinate constraints); the table "What is not supported" lists them. If the error comes from constraints your ASE structures carry
and you do not need, pass `constraints=[]`. See {doc}`guide/constraints`.

### `ValueError: ... no unambiguous TurboMACE equivalent`

`constraints="auto"` met an ASE constraint it cannot convert. Pass the constraints explicitly from
`turbomace.constraints`, or `constraints=[]`.

### A multi-node run stops at start-up: "client socket has timed out"

The ranks of `MD(..., domains=...)` meet at a store that rank 0 hosts. When the first `import torch`/`turbomace` on a
newly allocated node takes minutes (a slow shared file system), the others used to give up after torch.distributed's
10 minutes. `init_from_slurm` now waits 30 minutes; raise it with `TM_DD_CONNECT_TIMEOUT` (seconds). Importing once on
every node before the run (`srun python -c "import turbomace"`) also warms the file system's caches.

### `RuntimeError`: turbomace was built without CUDA support

The package was built without `nvcc`, or with `TURBOMACE_CUDA=OFF`. Rebuild on a machine with the CUDA
toolkit ({doc}`getting-started/installation`). `python -c "import turbomace._core as c; print(c.has_cuda)"`
shows what was built.

### `import turbomace` fails with a missing `libcuda`, or `libnvrtc could not be loaded`

The CUDA build needs the driver library at import time: run on a node with a GPU driver (on a cluster, load the
CUDA module). The CUDA runtime compiler, `libnvrtc`, is loaded when the first model-specialised kernel is compiled;
without it the engine runs its generic kernels, several times slower, and prints `libnvrtc could not be loaded`.
Load the CUDA module, or point `TM_NVRTC_LIBRARY` at the library (for example the one in PyTorch's
`nvidia/cuda_nvrtc/lib`).

### The torch op raises in `backward`

The engines give first derivatives only. `create_graph=True` and Hessians work through the op for a CPU or CUDA
float64 model loaded with `radial="exact"` (the op then evaluates the second derivatives with the training path, slowly) and raise
`RuntimeError` for any other model: load it with `radial="exact"` or use `turbomace.training.TrainableProgram`. For weight
gradients (training, force matching), use `TrainableProgram` ({doc}`guide/training`): it is much slower than the engine
(CPU or CUDA).

### A structure comes back with `failed=True`

In `relax` and `md` a structure stops early if its energy or forces become non-finite, if its cell volume
leaves 1/3 to 3 times the starting one during a relaxation, if in MD an atom moves more than 10 Å in one
step (see {doc}`guide/md`), or if it alone does not fit in GPU memory. A warning names the reason; the
rest of the batch carries on. This usually means the starting geometry is unphysical for the model, or in
MD that the time step is too large.

### Exporting fails

Only `MACE`, `ScaleShiftMACE`, `MACELES` (monopole latent charges, run by the CPU and CUDA engines, see
{doc}`guide/maceles`) and `PolarMACE` models with the supported blocks can be exported; the error names
the part that is not supported. Loading a `PolarMACE` checkpoint (and so exporting it) needs graph_longrange and
a mace-torch whose `PolarMACE` runs with it, see {doc}`guide/polar`. Models converted to cuEquivariance must be converted back to e3nn first. With torch 2.6
or later some checkpoints also need `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, which `turbomace-export` sets for
you. See {doc}`guide/export`.

## Performance

### Are results bit-identical across machines?

Repeatability is checked within one numerical environment. Different compilers,
instruction sets or math libraries can change the last floating-point bits.
CPU planner/overwrite comparisons remain exact; historical trajectory recordings
allow only documented FP64 roundoff while checking discrete results and current
repeated runs exactly. See {doc}`accuracy`.

### Why is the first call slow?

The first call builds the spline tables and, on CUDA and Metal, compiles kernels specialised for the model
(about a second and a half with an empty cache on CUDA, compiled in parallel). Later calls are fast. Warm up before timing. On CUDA the compiled kernels
are kept on disk (`TM_KERNEL_CACHE`, default `~/.cache/turbomace/kernels`), so only the first process
that runs a model on a GPU type pays for the compilation. On CUDA the spline tables are built on the GPU (a fraction of a second); on the CPU and with
`TM_TABLE_DEVICE=0` they are built with OpenMP threads: check that `OMP_NUM_THREADS` (or your scheduler's CPU
allocation) gives the process more than one core.

On a Gaudi2 card the first call at each new structure size compiles about 60 device recipes and records the
step's launches, so the second call replays them. A background thread then fuses the recorded launches into a
few larger recipes, which later calls use. Both kinds of recipe are cached on disk (`TM_GAUDI_RCACHE`), so a
later process mostly reads them back.

### How often is the neighbour list rebuilt?

The front ends build the list out to the cutoff plus `skin` (by default 1.0 Å for GPU calls of under 1024 atoms in
`turbomace.md`, `turbomace.relax` and the ASE calculator, 0.5 Å otherwise) and reuse it while no pair can
have entered the cutoff, also when the cell changes in NPT or a cell relaxation. If it is rebuilt every step,
the skin is too small for how far atoms move per step; `skin=0` rebuilds every call on purpose.

### How do I profile a run?

`TM_PROFILE=1 python script.py` prints the time of each operation to standard error. See {doc}`performance`.

## Building the documentation

```bash
pip install -r docs/requirements.txt
make -C docs html            # output in docs/_build/html
```

The documentation builds without compiling TurboMACE: the compiled module is mocked.

HIP runtime compilation and graph replay are experimental, opt-in and not GPU-qualified. Defaults remain generic. A local build or cache hit alone does not prove an optional kernel or graph ran; use actual dispatch counters during hardware validation. See [runtime preparation](guide/hip-runtime-preparation.md) for switches and unsupported combinations.
