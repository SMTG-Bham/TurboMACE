# FAQ and troubleshooting

Start with the question closest to your symptom. Complete workflows live in the
{doc}`guide/index`; option defaults and fallback messages live in
{doc}`reference/configuration`.

## Installation and devices

### Can I run on AMD GPUs or native Windows?

Experimental Linux HIP builds support AMD host-array inference, ASE, selected resident ROCm
tensor paths, independent multi-GPU inference and host-batched vibrations/phonons. Qualification
is specific to MI210; Radeon execution remains unqualified. Native HIP MD, relaxation, torch-sim and
domain decomposition are unsupported. See {doc}`guide/hip` for the workflow matrix and current
accuracy and memory limits.

Native Windows engine builds are not qualified. Use a supported Linux environment (including
WSL for applicable host workflows) or macOS; Windows authoring does not establish GPU support.
See {doc}`getting-started/installation`.

### Do I need PyTorch or mace-torch at run time?

mace-torch is needed for export and reference comparisons. A converted `.tmace` file runs
without it. PyTorch is still needed by CUDA Python workflows, resident tensor interfaces,
the autograd op, built-in MD/relaxation/PIMD, and the `Vibrations`/`Phonons` workflows. Plain CPU,
Metal host-array and HIP host-array inference do not need PyTorch. ASE is needed for ASE structures
and workflows.

### `ValueError` for `device="mps"`, or fp64 on a Mac GPU

Select the model backend as `device="metal"` and `precision="fp32"`. Resident Torch tensors use
Torch's `mps` device name and float32 geometry/outputs. The host-array Metal interface instead
accepts float64 geometry and returns float64 arrays; this does not change its fp32 engine.
See {doc}`guide/compute`.

### `RuntimeError`: turbomace was built without CUDA support

Rebuild with the CUDA toolkit available and `TURBOMACE_CUDA=ON`; installing a CUDA-enabled
PyTorch wheel alone does not build TurboMACE's CUDA engine. Check the extension with:

```bash
python -c "import turbomace._core as c; print(c.has_cuda)"
```

See {doc}`getting-started/installation` for the compiler and library setup.

### `import turbomace` fails with a missing `libnvrtc` or `libcuda`

A CUDA build links the runtime compiler and driver libraries. Load the cluster's CUDA module
and use a node with a GPU driver. For CPU-only use, build with `TURBOMACE_CUDA=OFF` rather than
copying driver stubs into a production environment.

### Exporting fails

The exporter accepts supported `MACE`, `ScaleShiftMACE` and `PolarMACE` architectures and names
unsupported blocks in its error. Loading and exporting a polar checkpoint also needs
`graph_longrange` and a compatible mace-torch version; see {doc}`guide/polar`. Models converted to cuEquivariance must be converted back to e3nn first.
With Torch 2.6 or later, some checkpoints need `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`;
`turbomace-export` sets it. Only load checkpoints you trust. See {doc}`guide/export`.

## Accuracy and outputs

### fp64 or fp32?

fp64 is the default on CPU, CUDA and HIP. fp32 can reduce compute and memory costs; the benefit
and numerical error depend on hardware and model. Metal only supports fp32. Choose using the
criteria in {doc}`accuracy`, especially for finite-displacement vibrations, tight relaxation
thresholds and long dynamics. Published errors for one checkpoint are not universal guarantees.

### Why are the radial functions splines?

TurboMACE tabulates the radial network to avoid evaluating it separately for every edge.
`spline_tol` (default `1e-7`) controls sampled stored-table error relative to each column's
maximum. It is not an energy or force error bound.

`radial="exact"` evaluates the network directly on CPU, CUDA, HIP and Metal. Use it as a numerical
reference and for sensitive finite differences; it can cost more time and memory. See {doc}`accuracy` and {doc}`guide/vibrations`.

### Are results bit-identical across machines?

Repeatability is checked within one numerical environment. Compilers, instruction sets, BLAS
libraries and GPU kernels can change floating-point rounding. Batch shape and tiling can also
change reduction order. Use the appropriate accuracy criteria rather than expecting bitwise
identity across backends or configurations; see {doc}`accuracy`.

### Can I differentiate resident ROCm energies?

Use `turbomace.torch_op.energy` for first-order position gradients, including weighted batches.
`compute_torch` returns detached outputs. Exported weights are fixed; higher derivatives and
gradients of cells, Cartesian shifts or total charges are unsupported. Resident HIP dispersion
is also unsupported. See {doc}`guide/interfaces` and {doc}`guide/hip`.

### The torch op raises in `backward`

Requests such as `create_graph=True` and autograd Hessians are rejected because the engine
provides first derivatives only. Use {doc}`guide/vibrations` for finite-displacement Hessians
and phonons.

## Errors and warnings

### I see a `TurboMACEWarning`

Read the message before deciding whether to continue. A fallback notice can explain slower
execution; an accuracy notice means a sampled spline-table target was missed and does **not**
guarantee the requested energy or force accuracy. Each distinct notice is emitted once per model
and retained in `model.notices`. To stop on notices:

```python
import warnings
import turbomace as tm

warnings.simplefilter("error", tm.TurboMACEWarning)
```

See {doc}`reference/configuration` for causes and remedies.

### `ValueError: elements [...] are not supported by this model`

The structure or `elements=` contains an element outside `model.atomic_numbers`.
`elements=` restricts the spline preparation set; it cannot add elements to a trained model.
Pass integer atomic numbers, not element symbols or internal species indices.

### `RuntimeError` about coincident atoms or non-finite geometry

Check positions, the cell and periodic images for coincident atoms, NaN or infinite values.
Very small or large edge distances can also exceed the selected geometry precision. Resident
GPU evaluation may report failures asynchronously; use the documented geometry-checking controls
in {doc}`guide/compute` when validating custom graphs.

### `ValueError: model needs per-graph feature ...`

A conditioned model needs a feature with no default. Supply the model's expected feature name
and value on the structure, for example `atoms.info["total_charge"] = -1`. Low-level graph and
tensor calls use explicit feature arrays. See {doc}`guide/compute`; do not substitute species
indices for atomic numbers or assume every model uses the same spin convention.

### `ValueError: radial=... was passed with an already loaded model`

Configure `radial`, `spline_tol` and dispersion in `tm.load(...)`, then pass the loaded
model to the calculator or interface. Conflicting options do not reconfigure an existing model.

### `ValueError: ... no unambiguous TurboMACE equivalent`

`constraints="auto"` encountered an ASE constraint that cannot be converted. Supply equivalent
TurboMACE constraints explicitly. Use `constraints=[]` only when you intend to remove the
structures' constraints. See {doc}`guide/constraints`.

### `NotImplementedError` from `constraints`

Check the combination, not only the constraint class. Position and bond constraints work with
supported barostats and domain runs. Monte Carlo volume moves accept position constraints and
atom-pair restraints, but reject `FixBondLengths`, `FixInternals` and `FixSymmetry`.
Atom-pair `Hookean` and `ExternalForce` restraints contribute a virial and can run with NPT
and variable-cell relaxation; point restraints and changing-cell distributed restraint runs remain unsupported.
Some anisotropic barostats also reject `FixSymmetry`. Domain constraints gather the fields
they need across ranks and have additional compatibility limits.
The compatibility details are in {doc}`guide/constraints`.

### A multi-node run stops at start-up: "client socket has timed out"

The ranks of `MD(..., domains=...)` meet at a store that rank 0 hosts. When the first `import torch`/`turbomace` on a
newly allocated node takes minutes (a slow shared file system), the others used to give up after torch.distributed's
10 minutes. `init_from_slurm` now waits 30 minutes; raise it with `TM_DD_CONNECT_TIMEOUT` (seconds). Importing once on
every node before the run (`srun python -c "import turbomace"`) also warms the file system's caches.

### A structure comes back with `failed=True`

Inspect the warning, completed steps, energy and logged output. MD can mark a structure failed
when an atom moves more than 10 Å in one step; a time step that is too large is one
possible cause. Drivers isolate certain per-structure failures, such as
non-finite evaluation results or a structure that cannot fit after memory recovery, while allowing
the rest of a batch to continue. Invalid global options and unsupported workflows still raise.
Check the starting geometry and the relevant {doc}`relaxation <guide/relax>`,
{doc}`MD <guide/md>` or {doc}`displacement <guide/vibrations>` result contract.

## Performance and memory

### Why is the first call slow?

Initial calls prepare spline tables and, on CUDA and Metal, specialised kernels. Warm up the
same workload before timing steady-state execution and measure cold setup separately.
CUDA keeps compiled kernels under `TM_KERNEL_CACHE` (default `~/.cache/turbomace/kernels`).
Set `OMP_NUM_THREADS` to the allocated host CPU count for parallel table preparation.
See {doc}`performance`.

### Steps became much slower after adding an element

Element-pair radial tables can grow substantially with the number of present element pairs.
When tables exceed the budget, the engine selects a supported fallback and emits a notice;
Metal also supports exact radial evaluation. CPU shared-transform tables can avoid storing
a full table for every pair. Inspect the notice and memory before raising
`spline_mem_budget`. Relaxing `spline_tol` trades accuracy for table size and needs validation.
A long `elements=` list can increase preparation cost. See {doc}`reference/configuration`.

### How does an AMD batch recover from running out of memory?

HIP host-array `compute(..., max_atoms=...)` can split and retry batches after typed native
allocation failures. Explicit receiver tiling and checkpointing can reduce some allocations,
but geometry, exact radial weights and other buffers can remain graph-sized. A ROCm/HSA process
abort cannot be recovered as a Python allocation error. See {doc}`guide/hip` for retry scope,
retention controls and measured limits.

### Why does CUDA report that graph replay needs host synchronization?

Some tiled schedules read metadata back to the host, which cannot happen inside CUDA graph
capture. TurboMACE executes those schedules directly and warns once, even with `TM_GRAPH=1`.
The memory plan is retained. `TM_GRAPH=0` explicitly requests direct execution without this
warning. See {doc}`reference/configuration`.

### Can a CUDA counts-only graph switch geometry modes without rebuilding?

Yes, with its cell list retained and topology unchanged. `engine.tile_geometry` can change
between `1` and `0` at the same version; required edges are materialised again. A topology,
species or system-mapping change still needs a new version. See {doc}`guide/compute`.

### Can fresh arrays reuse the same graph version?

A nonnegative version describes immutable topology values, not pointer identity. Change it
when species, system assignments or edge topology change, and follow prepared-graph rules for
image shifts. Positions and Cartesian shifts can change on the ordinary host graph path.
Use `tm.next_graph_version()` for a new graph. See {doc}`guide/compute` and the HIP-specific
lifetime rules in {doc}`guide/hip`.

### How often is the neighbour list rebuilt?

Skin-based front ends such as ASE and the simulation drivers reuse a list only while its
displacement and cell-strain bounds remain valid. `skin=0` forces rebuilding. Direct
`model.compute(atoms)` constructs its own graph; do not assume it retains an ASE calculator's
skin cache. See {doc}`guide/interfaces` and {doc}`performance`.

### How do I profile a run?

On a POSIX shell, `TM_PROFILE=1 python script.py` enables operation timings. Profiling adds
overhead, so measure ordinary wall time separately with matching hardware and settings.
See {doc}`performance` for timing scopes, warmup and memory reporting.

## Choosing a workflow

### `turbomace.relax` / `turbomace.md`, ASE or torch-sim?

Use `Relaxation` and `MD` for TurboMACE's built-in batch workflows. Use the ASE calculator
for ASE optimisers, MD or NEB, and the torch-sim model for supported torch-sim workflows.
For vibrations and phonons, the built-in displacement drivers batch the forces and use ASE
for analysis. Choose based on backend support and required features; benchmark your workload
before assuming a speedup. See {doc}`guide/index`.

### How do I use several GPUs?

{doc}`guide/multi-gpu` distributes independent structures over devices in one process.
{doc}`guide/large-systems` splits one structure over CUDA ranks, with one process per GPU.
HIP supports independent inference batches only; it does not support distributed simulations.

### How many beads, and what timestep, for path-integral MD?

The required bead count depends on temperature, vibrational frequencies and the observable.
Converge the observable you need in both `beads` and `timestep`; an example's settings do not
establish convergence for another system. The free ring-polymer step is exact, but the
force/integrator splitting still needs a sufficiently small timestep. See {doc}`guide/pimd`.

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

### Can I reconstruct an NPT trajectory from `MDResult.trajectory`?

The in-memory trajectory stores positions and step numbers, not the changing cell at each frame.
The domain `.tmtraj` format also omits per-frame cells. Neither is a complete NPT trajectory.
Use an ASE dynamics workflow with a trajectory writer when you need cells, velocities and other
frame metadata. See {doc}`guide/md` for the output and continuation contracts.

### Should I enable HIP runtime compilation or graph replay?

These are experimental opt-in paths; generic execution remains the default. A cache hit or a
successful local build does not establish that an optional kernel ran or improves the workload.
Use dispatch counters, numerical checks and matched timings as described in
{doc}`guide/hip-runtime-preparation`.

### How do I build the documentation?

Use Python 3.12 and the documentation requirements; no native extension build is needed:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. The API pages use mocked optional dependencies, so a
successful documentation build does not replace runtime tests.
