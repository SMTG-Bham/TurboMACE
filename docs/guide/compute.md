# Calculate energies, forces and stress

Pass one ASE structure to `compute` for a single-point calculation. The model must support every element in the structure.

For repeated CUDA fp32 evaluations, you can [tune an ASE calculator](interfaces.md#tune-a-cuda-calculator).
The model can also use the selected kernel when you evaluate a matching graph
directly. Selection follows the current edge count, so switching back to
the original list also restores its schedule. Other shapes use the normal schedule.
Only an explicit tuning call runs comparisons or reads the calibration cache.
The ASE search can stop timing a candidate once its median must lose.

```python
from ase.build import bulk
import turbomace as tm

model = tm.load("model.tmace")
atoms = bulk("Cu", cubic=True) * (2, 2, 2)
atoms.rattle(0.03, seed=0)
out = model.compute(atoms)
print(out["energy"], out["forces"].shape, out["stress"].shape)
```

## Tune short native CUDA calls

For repeated calls with one fully periodic structure of 128–300 atoms,
run the optional search on a representative frame before the timed loop.
This example uses a medium MPA-0 export and a 240-atom cell.

```python
from ase.build import bulk
import turbomace as tm

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 3, 5)
atoms.rattle(0.01, seed=42)
model = tm.load("mpa0.tmace", device="cuda", precision="mixed")
report = model.autotune(atoms)
print(report["schedule"], report["cached"])
out = model.compute(atoms)
```

The search targets eligible fp32 and mixed spline models on a full
A100 and mixed models on a B200. It needs room to evaluate the same
program in exact fp64. It checks the input structure and a displaced copy.
Each candidate must agree with the ordinary calculation and the fp64
reference within 10⁻⁶ eV per atom, 10⁻⁵ eV/Å per force component and
10⁻⁷ eV/Å³ per stress component. An inaccurate default raises an error.
Check accuracy separately across representative frames of your trajectory.

On A100, fp32 inputs of 256–300 atoms also try the `reuse` forward
kernel. It must pass the same accuracy and timing checks.

The search measures three blocks of 64 complete calls per supported
schedule. A replacement must reduce both mean and 95th-percentile
latency by at least 2% overall and in at least two blocks. The report
includes the individual times in `samples_us`. Without a qualifying
alternative the schedule stays `auto`.

By default, choices go in `$XDG_CACHE_HOME/turbomace/short` or
`$HOME/.cache/turbomace/short`. Pass `cache_dir` to choose a directory or
`refresh=True` to repeat the timing. Cache keys include the compiled
extension, GPU properties, software versions, model weights, precision,
composition, stored edge-count range and engine settings. The next
explicit call rechecks the choice before reuse. Ordinary calls never
open the cache. The model uses its selected schedule on compatible
graphs with the same atom count and elements, subject to the live
neighbour density and kernel guards. Tuning a new case replaces that
selection on this model.

## Read the results

| Quantity | One structure | Batch of S structures | Unit |
| --- | --- | --- | --- |
| `energy` | scalar | (S,) | eV |
| `forces` | (N, 3) | (N, 3) | eV/Å |
| `stress` | (3, 3) | (S, 3, 3) | eV/Å³ |
| `node_energy`, on request | (N,) | (N,) | eV |
| `atom_virial`, on request | (N, 3, 3) | (N, 3, 3) | eV |

Here N counts all atoms in the call. Stress follows ASE's sign convention and equals the energy derivative with respect to strain divided by the supplied cell volume. A slab with a vacuum gap therefore has a box-dependent stress. A volume below 10⁻¹⁰ Å³ gives zero stress. Polar models report stress only for fully periodic cells. Per-atom virials are available for short-range CPU, CUDA and Metal evaluations without dispersion.

Polar and MACEField models can return `becs`, `polarizability`, `polarization` and `susceptibility` with `response=True`. Depending on the model and requested outputs, predictions can also include `dipole`, `charges`, `spins`, `spin_charge_density` or MACELES latent charges and long-range energies. See the model-specific guides for conditions and units.

Use `forces=False, stress=False` for energy alone. For repeated small moves of one structure on CPU or CUDA, `compute(atoms, skin=0.5)` retains a neighbour list between calls.
On CUDA the usual force and stress call transfers the new positions and cell.
The engine applies the current cell to the stored integer images. A change of
species or periodic flags, a large displacement, or sufficient strain rebuilds
the list. A list containing one structure preserves the batch axis. Above
262,144 atoms, or with dispersion, system inputs or disabled packed transfers,
CUDA falls back to ordinary computation without a retained skin list. A new list
costs little there. With `engine.regen_edges = 0` it keeps one up to 1,048,575 atoms.

When you request both forces and stress on a small CUDA system, the engine may evaluate the force rows alongside the virial. A forces-only call follows a different schedule.

For repeated `compute_graph` calls with a fixed CUDA device graph and host positions, the engine can stage coordinates while embedding the species. The call still waits for the results and returns independent arrays.

## ASE calculator lists

On A100 and B200, `TurboMACECalculator(model, skin="auto")` uses a skin of up
to 2 Å for models whose calls can leave the skin out, under the
[same rule as MD](md.md#neighbour-list-skin). It covers fully periodic
structures of 8 to 65,536 atoms. The calculator applies the rule at each neighbour
search, and `calc.neighbors.skin` holds the width. `TM_SKIN_ROWS=0` restores
the widths below, and `TM_DETERMINISTIC=1` always uses them.

Other CUDA calls start with a 1.0 Å outer skin below 1,024 atoms and 0.5 Å from
1,024 onwards. The midpoint search, the wider search, `TM_SM80_ASE_SHELL` and
the 0.625 Å list described below apply only to these two widths. The 0.1 Å list
also applies to the wide skin.

On A100 and B200, a restart can begin near one extreme of a bounded
vibration. If a dense, fully periodic 64–1,023 atom list expires in its
first 15 calls, the calculator can centre the replacement on the midpoint
of the original and current positions. This requires a fixed cell and a
maximum displacement below 0.625 Å, including a rounding allowance.
The 1.0 Å skin stays unchanged. Every reuse check uses the actual search
centre and every evaluation uses the current positions. The calculator
tries this once per neighbour-list builder so that subsequent searches
can follow sustained drift. Set `TM_ASE_MIDPOINT=0` to disable the trial.

When the very next configuration exceeds the 0.5 Å skin, a fixed-cell
calculation with 1,024–65,536 atoms can try one wider
search around the original positions. This helps with motion on both
sides of those positions. The calculator chooses the first of 0.625, 0.75,
1.0 and 1.25 Å that covers twice the largest displacement plus a rounding
allowance. Subsequent calls check every atom against that same reference,
along with the cell, species and periodic flags. The ordinary search
remains available when the motion exceeds that allowance or device
memory is tight. The extra search increments `n_builds` and assigns a
fresh graph version. The nominal `skin` setting stays unchanged.

For long trajectories with bounded motion on A100, try
`TM_SM80_ASE_SHELL=1` with the automatic skin. When the original list
saves at least 20% of the edges, the calculator can continue using its
graph version while keeping the wider list as a fallback. This incurs
a one-time transfer to the host. Each step must pass the wider displacement
check. For atoms that approach or exceed half the original skin in
displacement, the calculator also checks distances to omitted periodic
images. If any such pair can enter the cutoff, the calculator switches
to the wider list before evaluating the step. See the
[size and cell requirements](../reference/configuration.md).

For smaller displacements, if the outer list has
at least 64 neighbours per atom on average, the calculator may try a
second list with a 0.1 Å skin. It tries once per outer list. The table
shows the eligible call that triggers the trial. A dash means that the
calculator keeps the outer list.

| Atoms | SM80 (A100) | SM100 (B200) | Other CUDA devices |
|---|---:|---:|---:|
| 64–383 | 16 | 256 | — |
| 384–1,023 | 16 | 256 | 128 |
| 1,024–2,047 | 16 | 128 | 128 |
| 2,048–65,536 | 16 | 16 | 16 |

All other sizes keep the outer list.

On A100 and B200, a fixed cell with 64–1,023 atoms can use a prepared
CUDA transfer for energy, forces and stress. This applies to the
original list while waiting for a trial and to a shorter list when
one displacement check covers both. The calculator checks the species, periodic flags,
cell, positions, graph and buffers on every call. The returned forces
and stress are independent of the buffers used for the next step.
Set `TM_ASE_SHORT_IO=0` to compare with ordinary collection.

On the trial call, the calculator checks that the cell still matches and every
Cartesian position component differs by less than 0.025 Å from the outer
reference. A new GPU search uses the current positions. The calculator
keeps the shorter list only if it removes at least 15% of the edges and
the list is nonempty.

If that component check fails on a 1.0 Å outer list, the calculator can
instead try a 0.625 Å list around the original positions. Twice the
largest Euclidean displacement must fit within that skin after a
rounding allowance. The shorter list must be nonempty and save at least
5% of the edges. It uses the same reference as the outer list, so one
motion check can cover both. If the check fails, the calculator
validates the original list before reusing it.

When the distance between the two reference structures leaves enough
of the outer skin for all motion allowed by the shorter list, one scan
can validate both lists. The calculator still checks species, atom
count, periodic flags and the cell. If the bound fails, it checks the
outer list independently and rebuilds it when necessary.

Each reuse of the 0.1 Å list checks the fixed cell and displacement
from that list's own reference positions. At 2,048–65,536 atoms with
the 0.5 Å outer list, if one scan can validate both lists and the
rounding allowance is below 0.01 Å, twice the largest Euclidean displacement must fit within
0.1 Å after that allowance. This permits a 0.03 Å displacement along
one axis, for example. Other cases keep the 0.025 Å component limit.
A failed check returns to the ordinary list for the remainder of its
lifetime. The two lists have
distinct versions. The shorter list requires device neighbour arrays and
sufficient free memory. An explicit `skin=0.5` or `TM_DETERMINISTIC=1`
keeps just the outer list. Calls requesting per-atom energies or stresses
use the ordinary list.

## Evaluate a batch

```python
import numpy as np

structures = [atoms, atoms.repeat((2, 1, 1))]
batch = model.compute(structures, node_energy=True)
splits = np.cumsum([len(a) for a in structures])[:-1]
forces_per_structure = np.split(batch["forces"], splits) if structures else []
```

Structures and atoms keep their input order. For CUDA batches using the device neighbour list and for HIP host-input batches, `max_atoms` sets the target size per engine call. A structure larger than the limit runs alone. For independent calculations on several GPUs, see [Split independent structures across GPUs](multi-gpu.md).

If filtering removes every structure, `model.compute([], node_energy=True)`
returns `energy` and `node_energy` of shape `(0,)`, `forces` of shape
`(0, 3)` and `stress` of shape `(0, 3, 3)`. A list containing a single
empty ASE structure still gives one energy and one stress tensor.
The `skin` option for caching neighbours requires exactly one structure.

## Choose an engine

In fp32, CUDA automatically aligns the second convolution's spline
weights in a standard 1,794-column MPA-0 table when the memory budget
permits. Existing exports benefit without conversion. See
[table configuration](../reference/configuration.md) for the fallback.

At 64–199 atoms the first CUDA fp32 spline convolution can group edges by
sender species before the dense projection. This applies to eligible
128-channel models with two species in one graph and 80–128 stored edges
per atom, counting padding. Deterministic mode retains the usual floor.

For a dense single system, the CUDA fp32 spline backward pass can
combine angular gradients in the second convolution before multiplying
by the sender features. This works with existing medium models whose
couplings match the supported ten paths. With `TM_DEBUG=1`, look for
`small joint receiver` on eligible graphs below 2,048 atoms.
For two species with 80–128 stored edges per atom, the joint path can
start at 64 atoms even when there are fewer than two atoms per SM.
The joint kernel also combines radial contributions that share a sender
feature. Existing fp32 spline exports need no changes. Fitting and validation
still cover the full table. The message `factored joint radial derivative`
identifies a launch that uses this sum.

On the CPU and with CUDA, the loader checks for a convolution followed by
a linear projection and a scalar symmetric contraction. If all angular
projection weights become zero in fp32 and no other operation uses those
intermediates, the loader can skip those angular channels. This also works
for moving atoms.
The original program is available through `model.program`.

The second layers of MACE-MP-0 small and medium have such weights, below
1e-96. In fp64 they are left out as well. Every term of the
contraction has two of them as factors, so all of these terms together are
far below the rounding of a double. Other channels of the MP-0 models have
some of these weights too. In fp64 they lead to subnormal numbers, which a
CPU computes very slowly, so the loader sets weights of at most 2⁻¹⁵⁰ to zero
for the fp64 CPU engine. See [TinyWeights.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/TinyWeights.lean)
for the bounds. Energies, forces and stresses kept all their bits in every
comparison with the full MP-0 calculation.

Large factors elsewhere in a model can make a tiny weight significant.
Before dropping any fp64 weights the loader multiplies the largest
absolute value in each floating-point parameter tensor and the explicit
energy and activation scales, counting factors below one as one. Each
layer's activation counts separately, including inside the radial network.
The loader keeps the original parameters if this product reaches 2⁹⁷,
which could bring 2⁻¹⁵⁰ up to half an ulp at one.

A second check follows the largest factor of each operation along the
graph. It multiplies successive weights and activation scales in the same
radial or edge network. For example, four edge matrices scaled by 2¹²
and an activation scaled by 2⁶ give 2⁵⁴ before the next contraction.
This check includes per-element input tables, biases and the affine
coefficients of layer normalisation. Parallel groups contribute their
largest scale.
It takes the larger input scale at a sum, multiplies input scales at a
convolution and counts a contraction's input once per factor of its
longest monomial. For example, an input scaled by 2⁵⁵ can undo a factor
of 2⁻¹⁶⁵ in a cubic term. If the path scale reaches 2⁹⁷, the loader checks
the actual weights that round to zero. It keeps the original parameters
if this scale could bring one of them up to 2⁻⁵³.

These checks screen for rescaled weights. They do not bound all products
of parameters, the activations, division by a small standard deviation,
the number of neighbours
or cancellation in a particular calculation. Set `TM_ZERO_PROJECTION=0`
before loading to compare against the original projections. The LAMMPS
pair style makes the same checks.

With `precision="fp32"` and `radial="exact"`, the loader also checks which
radial columns the remaining convolutions read. If they all use a prefix
of the radial output, the loader can shorten the last linear projection.
This saves both a weight and its distance derivative per omitted column
on each directed edge. Spline grid selection still sees every column.

For compatible MP-0 medium models, CUDA can store only the 768 columns
used by the two convolutions after it builds and validates the complete
fp32 cubic spline table. This applies when the second convolution's
coefficients exceed L2 cache capacity. The original table remains in use
if both copies would exceed the spline budget during preparation.

For a single structure with three elements and 216–1,000 atoms, CUDA
fp32 spline inference can also combine gradients from two interactions.
When the second interaction uses only scalar and vector harmonics, the
first interaction can convert both gradients to Cartesian coordinates
in one pass. This works with either spline table layout. It requires
a common radial table and an untiled 64-column first-layer basis.

For a single species and 24–128 atoms, CUDA can also apply the first
linear projection once to a table of spline coefficients. It still
interpolates at each edge's current distance. This requires a compatible
128-channel fp32 or mixed model with at most 40 active angular columns.
The table is rebuilt when the active element or spline changes. Switching
to a mixed-species graph uses the ordinary convolution.

The ASE calculator can reuse launch arguments when its narrow neighbour
list still covers the current positions. It checks the topology and
transfer buffers before submitting on the current stream. Another
calculator using the same model, a change in the outputs or larger
buffers can require staging again.

For a single system with at least 2,048 atoms, compatible fp32 and
mixed CUDA models can reduce the angular gradient of the second
interaction to three Cartesian components. No setup or crystal symmetry
is required.

For a compatible three-element fp64 model, a warm run can also reuse
a smaller basis within checked radial intervals. The active elements
must match the three elements prepared on the model. For example,
evaluating silicon and then BaTiO₃ can leave four elements prepared and
skip this optimisation. See [CUDA accuracy](../accuracy.md#cuda-angular-spline-storage).

On small single-system CUDA calls, a shorter neighbour list can reuse an
earlier decision to run without tiling. A rebuild still uses the current
edges, positions and cell. Growth beyond the previous size prompts a
fresh memory check. This reduces pauses when the number of edges changes
often. It does not relax the neighbour-list skin check.

B200 automatically combines density and repulsion for eligible small
MPA-0 graphs, including wide Verlet lists. With CUDA 13, the fp64
tensor-core basis derivative can load four doubles at once. Both
optimisations work independently of angular packing.

With automatic scheduling, eligible B200 mixed linears use 64-row tiles
at 512–768 atoms. For grouped fp32 and mixed views on B200 with CUDA 13,
the engine starts copying angular features while locating the radial
interval. For complete fp32 and mixed graphs of at least 4,096 atoms, a
call with one species can still use the single-element basis kernel after
a multi-element call. The model keeps the other tables available for reuse.

On B200, set `TM_PACK_ANGULAR=1` before loading a CUDA fp32 or mixed model to try
packing partially active projections. The loader groups the active channels
in a private copy and permutes the matching contraction weights and the
next linear map. The engine checks for a zero tail before shortening the
matrix products. The first symmetric contraction can skip products when
all angular inputs to a channel are exactly zero. The backward pass still
evaluates terms with a single angular factor because their derivatives
can be nonzero. Benchmark both settings for your shapes and species.
Small systems can take longer. Unset the variable to use the original order.

Independently of packing, a small B200 ASE call can return energy, forces
and stress directly to pinned host buffers on graph replay. The calculator
waits for completion before returning. Switching buffers or using a different
graph remains supported.

For fp32 calculations above 1,024 atoms on an A100 the linear layers run on
the tensor cores as [split fp16 products](../accuracy.md#split-fp16-linear-layers).
With MACE-MPA-0 medium and SrTiO₃ of 1,080 to 40,000 atoms that takes 9 to
10% less time per force call. The errors against fp64 are smaller than without
as a mean, but not in every system. Set `TM_LIN_TC=0` before starting Python
to turn the products off.

On B200, GB200, B300 and GB300 the linear layers of fp32 calculations from
512 atoms use the tensor cores' own instruction of these cards, with
[smaller errors than the fp32 kernels of other cards](../accuracy.md#fp32-linear-layers-on-data-centre-blackwell).
`TM_LIN_TC5=0` turns it off.

`tm.load` defaults to CPU, fp64 features and spline radial functions. Select `device="cuda:0"` for NVIDIA, `device="metal", precision="fp32"` for Apple, or `device="hip:0"` for AMD. Set `elements=[...]` to prepare tables for known atomic numbers. CUDA selects first-layer basis columns from the current graph and caches products for up to three previous compositions. For numerical comparisons, `radial="exact"` evaluates the radial network on CPU, CUDA, HIP or Metal. Metal exact evaluation still uses fp32. Read [Options and environment variables](../reference/configuration.md) for table budgets and load options, and [Accuracy and validation](../accuracy.md) for measured tolerances.

On a CPU, set `OMP_NUM_THREADS` to the cores of the allocation. The engine uses [as many of them as are fastest](../reference/configuration.md#threads), and `num_threads` sets a fixed count. Set `head` for multihead checkpoints and `polar_open_cell` to override the exported open-cell convention.

AVX-512 CPUs automatically use wider convolution kernels for forces and
stress on eligible channel counts. Existing files benefit without re-export.
For timing and comparison guidance see [CPU performance](../performance.md#cpu-engine).

For paired edges the CPU can also read an angular block directly when
its coupling selects each spherical harmonic once in component order.
This works with both single-element and compound models.

Charge- and spin-conditioned models take the values declared by their embedding, such as `atoms.info["charge"]` and `atoms.info["spin"]`. Per-atom features belong in `atoms.arrays`. [Run a MACE-POLAR model](polar.md), [Apply a uniform electric field with MACEField](macefield.md) and [Evaluate latent charges with MACELES](maceles.md) describe electrostatic inputs and outputs.

For repeated CUDA calls on a fixed topology, compare `precision="mixed"` with fp32 and fp64
using the same outputs. Check [accuracy](../accuracy.md) and measure the
[call time](../performance.md#single-call-timing-on-b200) at your own batch size.

On A100 and B200, mixed linear kernels depend on the total atom count and the mean
number of edges per atom across the batch. Four 64-atom structures can reach the
256-atom A100 threshold in one call. The corresponding B200 threshold is 512.
Above 64 edges per atom on average, eligible forward products still switch there up to
80 edges per atom and reverse products up to 128. Others keep the small-row kernel
through 768 atoms.
For a single element on a 108-SM A100, eligible mixed-precision message
products can switch earlier, at 192 atoms in reverse and 216 in the
forward pass. Set `TM_SM80_MIXED_PRODUCT=0` before loading the model to
compare this choice on your own inputs.

On short A100 calls the engine can stage linear inputs, reuse the
forward spline order when calculating gradients, and reuse an unchanged
memory plan on consecutive synchronous calls. If you need to isolate
rounding differences, use the [CUDA settings](../reference/configuration.md)
to test each optimisation separately. Use `TM_DETERMINISTIC=1` for
repeatable reductions.

For one system with stable device buffers and a versioned topology, eligible fp32 and mixed
calls at 1,280–4,096 atoms can capture on the fifth use. Keep the graph object and update
its positions between calls. In fp32 this also covers prepared lists with integer image
shifts at 1,280–2,048 atoms on SM80. A topology change restarts the count. Explicit graph limits
take precedence. See [CUDA settings](../reference/configuration.md) for eligibility.
For 1,024–2,048 atoms, and for a single system of 4,096–65,536 atoms,
A100 can use fixed-width fp32 linear kernels when all
species segments share compatible input and output channel counts. This also
applies to eligible basis products. Partial row tiles mask unused rows.

On A100 the backward convolution also considers the average neighbour count in all three precisions.
For single-system fp32 graphs with at least 32 edges per atom and at least two atoms
per streaming multiprocessor, it can combine angular derivatives in the atomic receiver
below 2,048 atoms. Explicit tuning and deterministic calls keep their existing paths.
For mixed first-layer basis products the engine checks active rows and the channel
dimensions of every species segment. See [CUDA settings](../reference/configuration.md)
for the fixed dimensions available from 512 active rows.
For small mixed graphs the SM80 engine can compile both forward convolution
widths and select the width on each call. A change of size alone does not
require a new kernel compilation.
For mixed linear layers from 1,536 atoms, the engine also checks how many
128-column tiles the layer can run in parallel. Layers in the same model can
therefore select different kernels.
Eligible MPA-0 calls in fp32 and mixed precision can also reuse spline lookups from
the density calculation in the convolution. The engine recomputes these lookups
for every set of coordinates.
For MPA-0 on A100, density and repulsion can share the edge traversal.
At 64–768 atoms in fp32 or mixed precision this applies to graphs with
32–96 edges per atom on average. The fp64 range is 384–768 atoms with
32–64 edges per atom. All three precisions can also share the traversal
at 1,536–4,096 atoms with 32–64 edges per atom and automatic convolution settings.

For the standard MPA-0 medium export on B200, automatic density and
repulsion fusion covers complete graphs of 64–4,096 atoms with an
average of 32–64 edges per atom in fp64 or 32–96 in fp32 and mixed.
The wider range can help when the neighbour list includes a skin.

On A100, the fp64 forward pass can process one group of 32 channels across
2,048 receivers at a time on large single-element and dense three-element
cells. The engine checks the atom and edge counts when the graph changes.

On B200, a 128-channel fp32 model can reuse each ordered edge record for
two channels in the forward pass. The medium-size schedule applies above
four and below 24 atoms per streaming multiprocessor (SM) with 32–128
edges per atom on average. The skin counts unless
[`TM_SKIN_ROWS`](../reference/configuration.md) leaves it out. No re-export is needed.

On SM86, forward convolution can process two atoms per warp in fp32 from
216 atoms for one prepared species and 512 for three. Default mixed precision
starts at 8,192 atoms. The [neighbour density limits](../reference/configuration.md)
depend on graph size and the number of prepared species (one or three). Each half warp shares edge data across 16 channels. Consecutive neighbours in the same spline
interval can share coefficients for a given species pair. The backward pass can
also split a receiver’s neighbours into two groups and visit them in
the spline order prepared for the forward pass. Each group can use
four blocks of 32 channels for one species or two blocks of 64 channels
for three species. For one species at 216–511 atoms and at most 48 edges
per atom on average, the ordered fp32 receiver keeps all neighbours
together to avoid reading the output gradient twice.
In default mixed precision the half-warp forward
pass reads the same fp32 spline rows as the backward pass.
Automatic selection counts skin edges towards the
mean edge limits of 32–64 and 64–100 per atom, respectively. See the [CUDA configuration](../reference/configuration.md)
for the graph and model limits.

On SM80 and SM86 GPUs such as the A100 and RTX 3060, the CUDA device builder automatically
tries 1,792 intervals for single-element MPA-0 medium in fp32 at the
default tolerance. It checks the stored coefficients before accepting
the grid. Set `TM_GRID_STEPS=1` before loading to use the ordinary search.

For an fp64 MPA-0 system such as BaTiO₃, the B200 device builder can
reuse the six pair grids from a previous preparation. It checks the
interval counts and builds new coefficients before evaluation.

On B200, set `TM_GRID_STEPS=2` before preparing an fp64 MPA-0 medium
model to try a smaller spline table for a single element pair. Check the
warm timing on your material. Diamond carbon took slightly longer.
For the same single-element model in fp32, mixed or fp64, set
`TM_GRID_STEPS=3` to try 1,792 intervals with more rows where the
radial functions vary quickly. This accepts the original export.
With a separate MPA-0 medium file from `turbomace bench split-radial`,
the same setting also fits the last convolution independently in fp32, mixed and fp64.
For eligible full graphs from 64 atoms in fp32 and mixed or 512 in fp64,
the density pass can prepare the second grid's
interpolation indices while evaluating density on the first grid.
On 64 to 511 atoms, the fp32 and mixed paths can do this even with a
longer neighbour list averaging up to 96 edges per atom.
A larger set of elements can require different grids. For comparisons over
several materials, specify the same `elements` when loading each model.

On B200, the fused MPA-0 density and repulsion kernel can read both
density columns together in all three precisions, with the default two-plane
spline layout required in fp64. The optimisation applies to views of at
least 4,096 atoms. The engine prepares a copy when the padded
1,794-column device table fits with it. A smaller view, host table build,
allocation failure for the copy or insufficient budget selects the original
columns. Graph resizing can switch between them without refitting splines.

When this kernel uses one warp per receiver and the prepared set contains
one element, the launch supplies its species index once. The pair potential
still depends on each edge distance. Preparing another element automatically
restores per-edge species reads, including for later single-element calls.

With the default ZBL options, the packed kernel uses fixed column
indices even for multiple elements. For a cutoff exponent of five, the
forward pass can read the prepared ZBL pair parameters directly.
On a complete graph it can also supply the ordered spline locations
for convolution if the cache is available and still empty. Each call
recomputes the locations from its current distances. The one-warp
backward pass still computes its own locations.
The experimental split export keeps both columns in
its first table. On B200, it can fuse density and repulsion on eligible
512–4,096 atom cells and use one species index in fp32 from 4,096 atoms.
The standard export remains the default.

The B200 symmetric contraction can apply density normalisation with one block
per atom when all 128 channels fit exactly. Each thread handles one channel,
so this mapping works for any atom count in fp32, mixed and fp64. It
requires the fused density tree kernel. Fused readout uses its own mapping.

For B200 fp64 views of 4,096 atoms or more, the linear layer can compute
one density reciprocal per output row within a warp. This applies to
complete 64-row segments with 128 output channels and either a 64-channel
input or multiple 128-channel inputs. Other shapes use the existing path.

On B200, the shared density and repulsion pass can use two warps per receiver
on small MPA-0 graphs. With 32–64 edges per atom on average, the two-warp
schedule applies from 64 to 2,048 atoms in fp32, 64 to 1,024 in mixed precision
and three to four atoms per streaming multiprocessor in fp64. The fp32 and
mixed paths can share the convolution lookup cache. The engine selects this
schedule only for full graphs with automatic fusion settings.

On A100, the 128-channel joint fp32 spline receiver can load four
harmonics per thread in the backward pass. It uses the existing graph
and spline tables. No export or option change is needed.

On SM80, the 128-channel fp32 joint angular receiver can stage 32 edges
per block. The four warps share the spline row address and the harmonics.
Each warp writes its distance derivative and three angular derivatives to
shared memory. A block reduction leaves one atomic update per component
and edge. This uses the existing shared memory allocation and requires
automatic receiver settings. It applies to untiled single graphs without
checkpointing, with more than 12 atoms per streaming multiprocessor and
at least 32 edges per atom on average. Smaller or sparser graphs keep
the per-warp reduction. Deterministic runs use separate passes.

On A100, eligible forward convolutions can process a group of 32 channels
across 128 receivers from 1,024 atoms in fp32 and 2,048 in fp64.
For dense two-species fp32 spline graphs the lower limit drops to 896 atoms.
The upper limit is 32,768 atoms in both precisions. This works with
moving atoms. It requires neither repeated geometry nor a change to the neighbour skin.
You can update positions on every call. See [A100 timing](../performance.md#single-call-timing-on-a100).

On B200 the CUDA engine chooses the channel width for eligible fp32 and mixed layers on each graph. Ordinary fp32 linears with 128 channels in each block can use the small matrix kernel through 1,024 atoms. This selection requires automatic tuning and floating atomic reductions.
For mixed precision, large layers with 128 input and output channels per block can use fixed dimensions for each product. The staged convolution path keeps the compact spline representation. The MPA-0 receiver can use an aligned fp32 table when the spline memory budget allows.
In multi-element systems, the first interaction can group edges by the element of the sending atom.
On B200 with CUDA 13, the grouped fp32 basis kernels can update two spherical harmonics per instruction.
Mixed precision uses the same fp32 accumulators here. The engine chooses this path automatically.

With 128 channels, three to four atoms per SM and 32 to 64 edges per atom on average, the B200 fp32 forward pass can pair channels when ordered spline records and the atomic backward path are available. Explicit split settings retain the general path.

Dense two-species graphs with 80 to 128 edges per atom on average can
also pair channels above six through twelve atoms per SM. Below eight
atoms per SM in that range, eligible backward passes split each row
four ways. The count includes neighbours in the skin unless `TM_SKIN_ROWS`
leaves them out. Both schedules work with existing exports and moving atoms.
Above four and through six atoms per SM, eligible fp32 and mixed forward convolutions divide the neighbours among four warps. This can change the rounding of the sum. For comparisons using a single warp, set `TM_FWD_J=1` before loading the model.
For fp64 on B200, eligible 128-channel convolutions stage 24 edges per warp when the spline rows use the expected two-plane layout and the block fits in 64 KiB of shared memory. Other layouts retain the general lookup.
On B200, automatic tuning can compile the second mixed convolution of MP-0 and MPA-0 medium in one pass. This reduces the initial wait when no compiled kernel is cached.
Large mixed and fp32 calls can read ordered spline records directly. From 24 atoms per streaming multiprocessor, an eligible mixed forward convolution with 128 channels and a single warp per channel group reads the existing fp32 spline table. Smaller mixed calls, deterministic reductions and explicit `TM_CONV_ATOMIC` settings keep the compact coefficients on this path. The engine falls back to a general kernel when the records are unavailable.
Smaller calls with a single system can return geometry errors with the energy reduction. Invalid positions and shifts still raise on the call that supplied them, including during graph replay.
For a single system, a synchronous graph replay with static input and output buffers can write energy, forces and virial to mapped host memory. This applies on A100 through 768 atoms in fp32, mixed and fp64 and on B200 through 1,280 atoms in all three precisions. Changing host positions are copied on every call. TurboMACE checks the stream, device pointers and static I/O setting before reusing launch arguments. Calls that need device results keep the device buffers. The host arrays are ready when the call returns.
Keep the same device graph and update the positions between calls. Changing the topology
can require another warm-up. If the host buffers cannot be mapped, CUDA copies the results
from device memory.

The first call on a new CUDA model can include fitting the radial basis for the first layer. The host processes adjacent columns together and checks the fit against held-out rows before using the basis.
On B200, if the convolution needs at most half the columns, the engine can transfer just that range to the host for fitting. The full device table remains available to later layers.
CUDA builds with OpenMP can also prepare the large element-dependent weight matrices of MPA-0 in parallel.
You can reuse a model as the batch size changes. Leave the [convolution overrides](../reference/configuration.md)
unset to retain automatic selection.

## Preparing a CUDA model

CUDA can spend a little more time preparing an fp64 model with an
untransformed Bessel radial basis. The [accuracy guide](../accuracy.md#bessel-tables)
describes when it refines the spline grid and how to check the result.

For a single species in one system of up to 768 atoms, eligible fp32 and
mixed force calls can evaluate adjacent readout and interaction projections
together. They retain separate outputs and share the input gradient update.
The independent paths remain available when the layout or accumulation
mode requires them, including deterministic runs. The optimisation needs
no model conversion.

When Python loads a model file with an explicit `device="cuda"` or
`device="cuda:N"`, a worker can ask the SM100 driver for kernel
attributes while the host reads the weights and lowers the program.
The worker joins before `load` returns, including on errors. This can
initialise CUDA before file validation finishes. Set `TM_CUDA_PRELOAD=0`
before loading to turn this off. Passing a `Program` skips the worker.

On B200, eligible ten-input and 64-input radial layers use dedicated
double-precision products to prepare spline tables. This avoids loading
general matrix kernels during the first evaluation. Setting
`TM_TABLE_FIXED=0` selects cuBLAS for these products. Configure it
before loading the model when you supply `elements`.

Reuse a loaded model when evaluating several structures. On B200, the
engine can prepare large per-element matrix products, mixed-precision
weights and the readout on the GPU. It also checks eligible hidden bases
against held-out spline coefficients there. A change of elements can
still require new tables. For some multi-element models, later processes
can reuse interval counts after checking them against the current model.

On B200, eligible embedding biases and folded linear layers with 128
channels use weights already on the device. The engine keeps the
original path for other dimensions and for products that must be
combined before rounding. When loading another model, the calling
thread can reuse the last 64-by-512 hidden projection for that feature
precision if every input weight matches. Each table still needs its own
reconstruction check.

## Short CPU jobs

Set `TM_TABLE_REACH=1` before loading a CPU fp64 model to prepare just the spline
segments near current edge distances on eligible multi-element graphs. Each call
checks the actual distances after applying the current cell and shifts. Changing
coordinates without rebuilding the graph can trigger additional preparation,
including on energy-only calls. The neighbour list must still contain all relevant
edges.

Leave the option off for workloads where the cost of checking every edge or
occasionally growing the tables outweighs the initial saving. For a single
evaluation, also time `radial="exact"`. See the
[configuration reference](../reference/configuration.md) for eligibility.

## Supply a graph

```python
from turbomace.neighbors import build_graph

graph, cells, pbc = build_graph([atoms], model.r_max, model.species_of)
out = model.compute_graph(graph, forces=True, virial=True)
stress = out["dE_dstrain"][0] / atoms.get_volume()
```

Supply both directions of each bond and its Cartesian periodic shift. For polar or dispersion calculations, also pass the required cell, periodic flags and charge metadata. A nonnegative `graph.version` promises that the topology, species and system assignments are unchanged. Set it to `tm.next_graph_version()` when these change. Positions and Cartesian shifts are read each call. The default negative version rebuilds every time.

To evaluate one topology repeatedly, as in an MD loop without ASE, make a device copy once. On CUDA its arrays stay on the GPU and get a graph version, so each call copies only what you assign. For the original arithmetic order, pass `repeated=False`.

CUDA execution replay is separate from grouping equivalent environments. On SM100, eligible mixed graphs with at least 1,280 atoms and at most 36 atoms per streaming multiprocessor run four times before capture. Positions can change on every call. Rebuild the topology when required by the skin. Setting `TM_GRAPH=0` disables execution replay. See the [configuration reference](../reference/configuration.md).

```python
dg = model.device_graph(graph)
for step in range(n_steps):
    dg.positions = positions  # (N, 3) array; after a cell change also dg.shifts
    out = model.compute_graph(dg, forces=True, virial=True)
```

Build a new graph and call `device_graph` again when the neighbour list changes.

For tensor inputs, prepared graphs, image shifts or output buffers, see the [model API](../reference/modules/turbomace.rst). For differentiable energies, see [ASE, torch-sim and PyTorch](interfaces.md).

### Repeated crystals

On SM100, `model.device_graph(graph)` can group a regular crystal on the
first call from 4,096 atoms. The first 96 species must show a repeating
motif of at most 32 atoms. This inexpensive check decides when to try.
Every atom and neighbour still participates in classification. Reordering
the atoms can delay the attempt.

Other eligible graphs try on the eighth unchanged call below 4,096 atoms,
the fifth through 16,383 atoms and the third above that. Automatic grouping
requires 512–1,048,576 atoms, 16–128 directed edges per atom on average
and at least fourfold compression of both rows and edges. A failed lattice
check leaves the delayed exact-vector path available. A failed classification
or any subsequent movement stops automatic grouping for that graph.
Prepare a new device graph to try again. Deterministic mode and other GPUs
keep the full graph by default. Use `repeated=False` to skip the trial or
`repeated=True` to try immediately and retry after changes.

```python
dg = model.device_graph(graph, repeated=True)
out = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
```

The classifier groups rows by species and directed neighbour vectors.
Six rounds of comparing complete rows preserve the force neighbourhood
of the two-interaction network. Every call recomputes the model outputs and
returns all site energies and forces in the original order. Reusing a graph
saves grouping work when the positions, shifts, topology, species, systems and
graph version still match. It also retains a device copy of those inputs for
comparison. Keep following the graph version rules above.
For calls without site energies the packed CUDA path expands forces on the GPU
and copies the requested energy, forces and virial to the host together.
Requesting site energies keeps the separate transfers.

The option targets two-interaction MP-0 and MPA-0 programs with a 6 Å cutoff in
fp64, fp32 or mixed precision. It requires 512–1,048,576 atoms, one system, fewer
than 2²⁹ edges and a reverse edge for each forward edge. The classifier can
represent up to 511 distinct nonzero displacement magnitudes on each Cartesian
axis independently. Decimal lattice constants such as 5.43 Å can work
when the coordinates are constructed from exact repeats of a unit cell.
The lattice check recognises positions built from whole, half or quarter
cell steps. Other inputs use direct float64 vector equality. The engine
never modifies the supplied positions. See the [numerical limits](../accuracy.md#repeated-environments).

The full graph runs when grouping is unsuitable, including duplicate vectors
in a row, insufficient repetition, external weights, explicit tiling, domain
halos, per-atom virials, nonlocal terms and other backends. For moving atoms
or disordered inputs the checks can cost more than they save. Compare with the
full path using the [timing guidance](../performance.md#timing-repeated-crystals).
See [accuracy](../accuracy.md#repeated-environments) for rounding differences.

### First evaluation on a new structure

On SM100, eligible direct force calls with 64 to 127 atoms and no
reusable list can pack the native search results, integer image offsets
and cell for one engine call. The small-input shortcut requires default
skin selection, packed transfers and the current CUDA device.
It falls back to the ordinary path for empty lists or unsupported options.

For a trusted single-system GPU search with 4,097 to 131,072 atoms,
the engine can sort bins directly on the GPU and reuse temporary
storage before counting neighbours. This works even when every frame
needs a new list. It preserves the atom order within each bin. Neither
optimisation depends on translational symmetry.

### Automatic neighbour-list reuse

For a sequence of nearby structures, keep the model and call
`model.compute(atoms)` at each step. With the default `skin=None`, the
first eligible call uses a fresh search. A subsequent nearby input can
build a list normally padded by 0.04 to 0.32 Å. For 128–1,024 atoms in a
fixed cell, an expired list that served 1–11 reuse calls can double its
padding up to 1 Å when the next input is related.

On A100 and B200, MP-0 and MPA-0 type models with spline evaluation then
use a skin of up to 2 Å, under the [same rule as MD](md.md#neighbour-list-skin).
It covers fully periodic structures of 8 to 65,536 atoms. The second structure
starts this list if each sampled atom moved less than 0.25 Å along every
axis, or less than a quarter of a skin below 1 Å. After moves below 0.01 Å,
or below 0.04 Å in a changing cell, the list starts narrow and widens when
it expires. Unrelated structures still get a fresh search each.
`TM_SKIN_ROWS=0` restores the widths described in the rest of this section.

The portable CUDA spline policy can also try 0.8 Å in two cases.

- In an unchanged, fully periodic cell with 216–1,024 atoms, the initial
  sample exceeds the ordinary probe but each sampled site has moved
  less than 0.4 Å.
- For 128–1,024 atoms an eligible fixed-cell list with at least 0.64 Å
  and less than 0.8 Å padding expires after 12–19 hits.

On a portable 0.8 Å list, the first 32 hits can also establish a
smaller search region. This requires a fixed fully periodic cell,
at least 128 stored edges per atom on average and 32 consecutive hits
within half the skin. The model tracks each atom's coordinate range. If every
range box has diagonal below 0.48 Å, it can build a new list around
each box's midpoint with 0.48 Å padding. This costs one extra search
and two temporary position arrays. It helps when motion stays bounded
long enough to amortise the search. A larger excursion can expire the
list immediately.

For an orthorhombic cell of 512–1,024 atoms the centred search can
use a separate radius per atom, half the box diagonal plus 0.006 Å.
If their mean is below 0.15 Å, a host pass can drop edges longer than
the cutoff plus both radii and a rounding allowance. It copies the
temporary edge rows from the GPU and returns the retained rows once.
Every subsequent reuse checks the original half-skin bound and each
individual radius. A change in cell or an exceeded radius ends reuse.

Every reuse checks every atom. For an invertible periodic cell the
fixed-cell checks reduce the displacement limit to allow for roundoff
in the cell and the coordinates. This matters when unwrapped positions
are many cell lengths from the origin.

When the cell changes, the builder can check 64–8,192 atoms in a
single pass. It bounds the smallest stretch of the cell from below
and the relative motion of every pair from above. If those bounds
leave enough padding, the list is still valid. Otherwise the full
test runs, including a singular value decomposition when needed.

After a cell change, mixed-precision calls on A100 and B200 can reuse
the original list at up to two other cell shapes. This applies to
fully periodic systems with 128–8,192 atoms, a 6 Å cutoff and at most
0.32 Å of padding. On a repeated cell the model saves a copy of the
positions and bounds the remaining motion from the smallest stretch
and the displacement after subtracting a common translation. It checks
every atom against that bound and checks species and periodicity on
each call. If the bound fails, the full reuse test still runs. A new
list discards both copies.

A matching graph, device, output layout and staging buffers let
the model submit and collect a force call synchronously. The cached
arguments are specific to those buffers and that topology. Positions,
cell, current stream and static I/O settings are read on every call.

For eligible fp32 fixed-cell repeats the native binding checks the
half-skin displacement bound, fills the pinned positions and cell and
submits the calculation together. A failed bound returns to the full
reuse decision before submission. Lists with per-atom radii and the
0.8 Å trial retain their separate checks. A changed cell, species,
device, buffer or stress request requires rechecking the call layout.

For up to 1,024 atoms with an unchanged, fully periodic cell and unchanged
species, a rebuild can reuse the CUDA search table and system indices on
the same device. A new search still generates fresh edges and image
offsets. A change in padding invalidates the table. The rebuilt list
can supply device tensors directly to the engine. Energies, forces
and requested stresses are recalculated
from the current coordinates. The list takes extra memory and may add work
when inputs change rapidly. Use `skin=0` for unrelated structures or a
positive skin to manage the width explicitly.

For 6 Å MP-0 and MPA-0 layouts with CUDA fp32 splines and 8–32,768 atoms,
both `compute(atoms)` and `compute([atoms])` can reuse the list across
calls on the same model. OMAT-0 medium uses the MPA-0 layout. Existing
exports need no conversion. The sequence form returns energy of shape `(1,)`
and stress of shape `(1, 3, 3)`. Forces have shape `(N, 3)` in both cases.

On SM80, mixed-precision spline models with the same layouts use this
policy for 64–32,768 atoms. For fp32, a fully periodic `Atoms` object
passed directly can also reuse a device list at 32,769–65,536 atoms.
The first call uses a tight search. Before building a padded list in the
extended range the engine checks that the previous graph had at most
4,194,304 edges and that the GPU has at least 512 MiB free plus 128 bytes
per previous edge. This estimate is checked only on a new search.
If the estimate fails, the call uses a fresh tight search.

On fully periodic fp32 systems with 2,048–65,536 atoms, an unchanged cell
and species order allow the next search to reuse the bin table. The search
still rebuilds the edges and image offsets. Set `TM_SM80_AUTO_SKIN=0`
to disable these SM80 extensions. Pass `skin=0` to request a fresh
search for a particular call.

For SM80 fp32 spline calls with a 6 Å cutoff, the automatic policy can
reduce the frequency of expensive searches during molecular dynamics.
When a device list expires after 1–32 reuses, the engine checks every
atom's displacement since the last call. The maximum distance and the
mean number of neighbours stored per atom guide the new search.
This applies to 2,048–65,536 atoms in a fixed, fully periodic cell with
unchanged species order. Above 32,768 atoms pass a single `Atoms`
object directly. The first matching row applies.

| Stored neighbours per atom | Largest move in Å | Atoms | Skin in Å | Maximum lead in steps |
|---|---|---|---|---|
| 32 through 68 | 0.014 to below 0.030 | Up to 65,536 | 0.64 | 12 |
| Above 68 through 120 | 0.021 to below 0.036 | Up to 8,192 | 0.84 | 11 |
| 32 through 108 | Below 0.025 | Up to 65,536 | 0.44 | 8 |

After at least two reuses, consistent motion can shift the centre of the
new search ahead of the atoms. Poor overall alignment or an unsafe
projection keeps the centre at the current positions. The search checks
all atoms against the half-skin bound with a rounding margin before
accepting a projection. The usual displacement checks still apply on
each reuse. Only the search centre moves ahead. The calculation uses
the actual positions. A wider list can cost more per step and change
fp32 rounding. Set `TM_SM80_MD_SKIN=0` to disable this policy. It is
also disabled with `TM_DETERMINISTIC=1` or `TM_SM80_AUTO_SKIN=0`.

For spline calls in the same fully periodic cell, the next search can use a
wider skin after a narrower list expires with one to seven hits.
On A100 this applies to mixed precision at 2,048–8,192 atoms.
On B200 it applies to mixed precision and FP32 at 2,048–65,536 atoms.
For FP32 on B200, pass a single `Atoms` object. A sequence containing one
structure follows the portable policy through 32,768 atoms.

The target width is 0.32 Å through 8,192 atoms and 0.40 Å above that.
A list with at least 0.32 Å padding can move to or keep the target
width after one or more hits if each sampled component moved less than
half the current width.
The sample only chooses the width of a new search. For a 6 Å
cutoff, these calls can also keep the cell search table between
rebuilds. When motion is consistent, a new list can be centred up to
six steps ahead using the latest displacement. The calculator checks
every position against this centre before the first evaluation and
again before reuse. Energy, forces and stress always use the supplied
coordinates. Set `TM_MIXED_MD_SKIN=0` to disable these changes.

For 2,048–65,536 atoms in a fixed cell, the automatic policy can decide
whether to reuse a list without allocating an array of displacements.
It checks the largest displacement and the two largest distances from
the mean displacement. A uniform translation alone does not require a
rebuild. Near a decision boundary the full check still applies.

On SM100, 6 Å MP-0 and MPA-0 layouts with 8 to 131,072 atoms
also support reuse in other precisions and radial modes. This applies to
`compute(atoms)` and to one-element lists, tuples and generators. A call
with a single structure in a sequence keeps its batch dimensions.

Under the portable policy, for eligible sizes below 216 or above 13,824 atoms the initial probe requires
each sampled Cartesian displacement to be below 0.04 Å. Larger changes
take the fresh path. This sample only decides whether to build a padded
list. Reusing it requires checking every atom. On SM100, eligible fp32
sequences keep the portable policy through 32,768 atoms. Direct calls
use the SM100 policy from 64 atoms, or from 8 in fp64 and mixed.

When the cell changes, a valid list still supplies integer image
offsets. Each call uploads the current cell and positions. CUDA can
reuse the transfer buffers and per-atom labels even when a new
search replaces the edges. A change in species or periodicity
requires fresh staging. Stress uses the current volume.

The policy requires packed transfers and forces with optional stress.
Multi-structure batches, explicit atom budgets, per-atom outputs, deterministic
mode, forced edge regeneration, dispersion and extra model inputs bypass it.
Automatic cell recognition has priority and its switch is independent.
The ASE calculator and simulation drivers keep their own list policies.

### Automatic cell recognition

On SM100, `model.compute(atoms)` can evaluate one repeating basis and
expand the results to the original atom order. Repeat a small ASE cell
along periodic axes, keeping the original order. Counts may differ by
axis. For a slab use a full-rank cell and a repeat of one along its open
axis. A repeated vacancy or substitution must occur in the same place
in every copy. At least 32 copies are needed for bases of up to 128
sites. Larger bases of 129–1,024 sites need eight or more copies.
Keep open directions inside the basis. For example, a 288-site slab
repeated four times along each in-plane axis has 4,608 sites. The
positions in each copy must reconstruct exactly from the same slab.
This supports a moving basis if every copy has the same internal
coordinates. For example, this changes the relative positions of the
silicon sites in every cell.

```python
from ase.build import bulk

unit = bulk("Si", "diamond", a=5.43, cubic=True)
unit.positions[1, 0] += 0.01
crystal = unit * 16
reference = model.compute(crystal)
crystal.set_cell(crystal.cell * 1.005, scale_atoms=True)
expanded = model.compute(crystal)
```

Evaluate the original repeat first if the entire supercell will be
deformed. Recognition checks every position and atomic number. An
independent displacement or a different order can cause an ordinary full
evaluation. The automatic check never imposes symmetry on an optimiser.
To preserve equivalent internal sites during relaxation, optimise the
basis coordinates and build each supercell from the updated basis.
Use [the explicit scan](#homogeneous-strain) for a known series of
deformations. It avoids verifying all positions at each step.

After a successful check, the model keeps one prepared basis when the
reference frame matches the neighbour-list build. Subsequent calls check
every atomic number and coordinate against the reference, a common
deformation or repeated basis positions. The model computes new outputs
each time. A failed check returns to ordinary classification and then
full evaluation if no repeat can be established. For a known strain
scan, passing the matrix directly still avoids the supercell check.

For a large stationary periodic cell with isolated defects, the automatic
list can also group identical local environments. From 24,576 atoms,
two unchanged reuse calls can trigger a single classification on the next
eligible call. The cell must be rectangular and match a verified point
lattice. The reduced graph must have at most one quarter of the original
sites and edges. Every evaluation checks the complete stored positions,
element order, periodicity and cell. An edit discards this grouping.
Classification adds setup time and can outweigh the saving in short runs.

The automatic check and resident graph grouping can share a model.
A successful check already reduces the cell, so it runs the basis with
grouping disabled. Changing the resident grouping policy does not disable
cell recognition. Use `TM_CRYSTAL_AUTO=0` for that comparison.

### Fixed background updates

For a series of small moves in one fixed cell, choose the mobile indices
once. This example uses a supported CUDA MP-0 or MPA-0 model.

```python
mobile = [7, 2]
evaluate = model.prepare_local_updates(atoms, mobile, max_displacement=0.16)
x = atoms.positions[mobile].copy()
x[0, 0] += 0.03
out = evaluate(x)
energy = out["energy"][0]
forces = out["forces"]
strain_derivative = out["dE_dstrain"]
```

Supply unwrapped Cartesian positions in Å in the original index order.
The bound applies to each atom's distance from its **initial** position.
A move beyond the bound raises an error. The callable uses a snapshot.
Prepare again after changing the cell, species, frozen positions, mobile
set or model settings. Forces include the frozen sites.

Preparation includes a neighbour search and can cost more than a single
full evaluation. When the region covers most atoms, the callable evaluates
the full prepared graph. Use ordinary `compute` for unrestricted motion.

### Homogeneous strain

If all atoms follow the same cell deformation, equal neighbour vectors
stay equal. On CUDA, prepare the crystal once and evaluate each deformation
relative to that reference. The following scan mixes uniaxial strain and shear.

```python
import numpy as np
from ase.build import bulk

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
strain = model.prepare_crystal_strain(atoms, max_strain=0.02)
for value in np.linspace(-0.01, 0.01, 21):
    F = np.eye(3)
    F[0, 0] += value
    F[0, 1] = 0.005
    result = strain(F)
    volume = atoms.get_volume() * np.linalg.det(F)
    stress = result["dE_dstrain"][0] / volume
    print(value, result["energy"][0], stress[0, 0])
```

The convention is `positions @ F` and `cell @ F`. Edits to
`atoms` after preparation have no effect. Each result has the same
units, shapes and output flags as `compute_graph` for one system.
Forces are Cartesian in the deformed frame. Use the deformed volume to
obtain stress. Call `strain(F, node_energy=True)` for individual site energies.

This explicit path requires a fully periodic crystal. On SM100, a
verified periodic ASE repeat with 4,096–131,072 atoms can use its
small periodic basis directly. The original basis and image shifts are
transformed for each matrix, including shells that can cross the cutoff.
Other structures must qualify for `repeated=True`. Unsupported graphs and out-of-range deformations raise
`ValueError`. To include independent atomic displacements, relaxation of
internal coordinates or a changing composition, use `model.compute(atoms)`.

## Compare or combine potentials

`Committee(["m0.tmace", "m1.tmace"])` from `turbomace.committee` evaluates several models on the same structures. `compute` returns the mean, individual predictions (`*_comm`), population variances (`*_var`), and the per-atom force deviation (`force_dev`) when forces are requested.

On CUDA the members run one after the other and share one workspace: the features of the atoms, the geometry of the edges and the tile buffers. Each further member then adds only its radial tables and its copy of the neighbour list: three more MACE-MPA-0 models take 1.7 GiB more in MD of 40,000 atoms in fp32, where the first takes 4.3. `tm.SumModel` shares it too. `TM_SHARE_WORKSPACE=0` gives every model its own. Do not evaluate two members at the same time from different threads: the second waits for the first.

Members loaded with the same `dispersion=Dispersion(...)` evaluate D2, D3 or D4 once for the whole committee. It is part of every member's values all the same.

Pass `affine=True` to let the committee evaluate a smaller set of members when their final scalar readouts share an exact affine relation. The constructor compares the programs and certifies the readout weights. All member predictions and variances remain available. Full-rank committees and members with different nonlinear features run directly. MD and relaxation compute the force variance from the selected forces. Setting `max_force_dev` uses every member for the stopping decision.

For additive corrections on CPU or CUDA, `tm.SumModel(first, second)` sums the predictions of its component potentials. A fixed-charge `tm.Electrostatics` component supports Ewald, particle-mesh Ewald and damped shifted-force sums. See the [potential API](../reference/modules/turbomace.rst) for charge inputs and boundary conditions.

<a id="scan-continuous-composition-on-the-cpu"></a>

## Scan continuous composition

To vary the fraction of Sr and Ba on the Sr sites of a structure, supply a supported single-head two-interaction model trained on both elements and all other species present. The native scan supports CPU fp64 and CUDA fp32 or fp64. Exact radials in fp64 match the CPU reference to rounding.

```python
from ase.io import read
import turbomace as tm
from turbomace.alchemical import Alchemical

crystal = read("srtio3.extxyz")
model = tm.load("model.tmace", radial="exact")
scan = Alchemical(model, crystal, reference_element="Sr", candidates=["Sr", "Ba"])
mixed = scan.compute([0.7, 0.3])
dE_dx = mixed["dE_dlambda"][1] - mixed["dE_dlambda"][0]
```

Here `dE_dx` is the energy derivative for replacing Sr with Ba while the fractions sum to one. A vector mixes the sites together. A matrix supplies independent fractions per site, with one row per mixed site in atom order. This can require one joint state per candidate assignment (default limit 256). Create a new scan if the positions, cell or atom identities change. A CPU reference implementation accepts a `Program` through `turbomace.reference.AlchemicalReference`. See the [alchemical API](../reference/modules/alchemical.rst).

## Shared memory for forward convolution

When several warps sum contributions for one channel group, CUDA needs a
buffer for their partial sums. A 96-channel layer with three fp64 channels
per lane and 40 outputs per channel needs 120 KiB per block. If that exceeds
the device limit, one warp handles the group and sums the edges directly.
Other layers can still use several warps.

## Inspect radial tables

After a calculation on CPU, CUDA, HIP or Metal, check which radial methods the
engine prepared. The memory report lists each operator separately, so you can
spot a single exact fallback even when other tables fit.

```python
report = model.engine.memory_report()
print(report["spline_tables"])  # total active coefficient bytes
print({k: v for k, v in report.items() if k.startswith("radial ")})
```

Each key gives the radial output index and method (`bspline`, the CPU's
default, `cubic`, `quintic`,
`xtable` for a CPU transformed-distance spline, or `exact`). Exact evaluation
has zero coefficient bytes. Shared tables count in each engine using them.
These figures exclude metadata, temporary buffers and per-edge weights.
On CPU `conv_basis_table` is a further table, that of the radial network's
hidden layer, which the first convolution reads (`TM_CONV_BASIS`).

## CUDA table preparation

CUDA normally prepares radial spline tables on the GPU. If the build needs more scratch memory than is available, it can build on the host and upload the result. This can raise host memory use during the first call.

When an element appears, the CUDA device builder searches the updated grids before reusing unchanged pair tables. If keeping the previous buffer causes an allocation failure, it retries without retaining it.

CUDA uses cubic tables when they fit `spline_mem_budget`. Otherwise it tries the smaller [B-spline tables](../accuracy.md#b-spline-tables) and then six-coefficient quintic tables at the same tolerance before falling back to the exact network. Quintic mode produces weights and derivatives for the active graph or tile, so total GPU memory also depends on the edge count.
