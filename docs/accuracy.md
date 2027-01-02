# Accuracy and validation

Use the original mace-torch checkpoint in float64 as the reference. Compare the same structures, head, charge, spin, dispersion and boundary conditions. For a worked comparison on
your own structures, see [Export a model](guide/export.md).

On CUDA, a forward convolution that exceeds the shared memory limit for a
split reduction uses the single-warp summation order. Comparisons across
GPUs with different limits can differ by rounding. The 96-channel fp64
test checks both staged and unstaged kernels against `TM_FWD_J=1`.

## CUDA forward calibration

During [calibration](guide/interfaces.md#tune-a-cuda-calculator), the calculator
checks each candidate against the same model's ordinary fp32 result
before timing it. The same checks apply to 16-call screens, extended
screens and candidates eliminated early. The search can skip a redundant
timing pair only after checking the candidate.
Limits on absolute differences are 10⁻⁵ eV per atom in total energy,
10⁻⁵ eV/Å in any force component and 10⁻⁶ eV/Å³ in any available
stress component. A nonfinite reference stops calibration. A failed
candidate is excluded. If two neighbour lists are timed, each has its own
reference. Factoring the radial weight into the input before the angular
contraction changes fp32 rounding. The check covers the supplied frame. Each timing comparison repeats the
check, and cached alternatives also need to pass. Include frames on both
sides of a list switch and after a displacement restores the original list
when checking your own trajectories. Validate
other configurations against the original checkpoint before production.

## CPU convolution reductions

The one-pass CPU backward kernel uses the harmonic row directly only
when each component pair has one term, the indices are consecutive
from zero and every coefficient equals one in feature precision.
There is no tolerance for small terms. The [identity proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/DirectHarmonic.lean)
covers exact arithmetic. Bypassing multiplication by one and addition
to zero can change the sign of a zero intermediate.

Within the 16-lane fp32 path the reduction pairs lanes at separations
8, 4, 2 and 1. The AVX-512DQ implementation keeps this order in registers.

AVX-512 backward kernels sum channel contributions to angular derivatives
in wider groups. This can change force and stress rounding. The forward
energy calculation is unchanged. Set `TM_CONV_BWD_ZMM=0` before starting
the process to compare with the narrower reduction.

## Short CUDA force reductions

Mapped host positions reach the same device buffer as the ordinary upload and retain float64 precision. The geometry checks run after the transfer.

On eligible degree-three graphs, each force row recomputes its edge derivatives. The virial pass still owns the stored edge gradients. Both use the same derivative formula and preserve the summation order. With at most 32 virial partials, a single warp can finish the tree by skipping two levels that add only zeros. Compare both paths on the same GPU with deterministic evaluation enabled.

## CUDA angular spline storage

With fp64 and `spline_tol=1e-7`, CUDA can compress the 1,280 angular
columns of two 128-channel layouts. The unpadded table must be at least
64 MiB and fit the original memory budget. The scalar basis retains its
original coefficients. The 1,792-column layout stores the last two
coefficients as floats, with a derivative correction. The 1,794-column
layout uses a 16-byte record with different precision for each term.
It compensates rounding in the lower orders and refines the grid at
short distances. Both evaluate the polynomial and derivative in fp64.

The builder checks the decoded values and scaled first derivatives at
the sampling points. A failed check retries ordinary storage. Passing the
sampled spline check does not guarantee a force tolerance on every
configuration. Check energy, forces and stress against the original model,
including short contacts. Set `TM_SPLINE_PLANES=0` before loading to
compare with interleaved coefficients. Deterministic execution, alchemical
models and non-default tolerances skip this compression.

In layers with l = 0 and 1 features, harmonics up to l = 3 and ten paths,
the forward kernels read each coupling as a product of the unit vector with
the feature and share these products between paths. Constant factors are
applied to the sums instead of every edge. Before use, the engine solves
for the factors from the model's coefficients and requires a residual below
1e-12. Results change by rounding, as they do with another summation order.
fp32 uses them together with the [half-size forward
records](#half-size-forward-records). Set `TM_CONV_LEAN=0` to compare with
the general kernel.

Small fp32 and mixed projections can change the summation order. The
engine tests for exact zeros in feature precision and accumulates the
projected radial derivative in double precision. It never discards a
nonzero column by threshold. The scalar readout and joint force and
virial kernels can also change rounding.

For a three-element fp64 table the first convolution can project a
64-channel basis onto 32 directions for each element pair. This requires
the compatible compact layout and a single system with 4,096 to
4,194,304 atoms. At setup the engine includes intervals within 0.06 Å of
the current distances. The sampled residual must be at most 1.5e-9, and the
existing spline error plus 1.25 times that residual must fit the requested
1e-7 tolerance. The check covers function values and scaled derivatives.
Every subsequent projected call checks interval coverage. An uncovered
edge restores the full basis. This approximation is separate from
grouping atoms by symmetry.

With multiple prepared elements the mixed 1,792-column Bessel table can add
up to 1% more rows near the cutoff within the existing memory limit.
Many small derivative errors there can add coherently to the stress.
Deterministic mode retains the previous mixed grid.

When the angular coupling coefficients match the supported Cartesian
form exactly, the receiver can evaluate its adjoint directly. This works
on single systems from 2,048 atoms in fp32 and mixed precision. The
automatic fp32 path also covers eligible smaller dense systems.
At 64 atoms, compare dense two-species inputs against the separate
receiver with `TM_CONV_ATOMIC=1`, including replay and a sparse control.
Both read the original fp32 spline coefficients for the reverse pass.
For dense two-species CUDA fp32 graphs, grouping the first layer by
sender species changes the order of the sums. Check both sides of
64 and 200 atoms against the same model with `TM_CONV_BASIS_MIN=200`.
The full spline fit and validation are unchanged.

In the fp32 joint kernel and the compact SM100 mixed receiver, factoring
the radial terms changes rounding within a channel. The SM100 compact
path also uses adjacent warp lanes and can pair sender and radial updates.
Compare forces and stress with `TM_RECV_RADIAL=0` and
`TM_RECV_COMPACT_GY=0` in fresh processes. The six-block virial finish
preserves the original FP64 reduction order.
Floating-point accumulation order can affect components close to the
tolerance. Test distorted and hot structures as well as crystals.

For fp32 spline graphs with up to four atoms and 12 directed edges,
the engine keeps geometry and spline lookup separate. The sparse
receiver also retains its full reduction on this path. Changing the
summation order caused intermittent force errors above tolerance
on a three-atom Si₂O structure.

## Half-size forward records

The fp32 forward kernels of layers with l > 0 features read a second copy
of their radial columns, except on SM100 cards such as the B200, where it
saves no time. Each half of a cubic interval holds a quadratic
about its middle: the value as a float, and 20 bits of the slope and 12 of
the curvature in one word. The cubic term is replaced by the multiple of
the linear one that is closest to it. Columns are scaled by powers of two,
and slope and curvature by the largest of their row.

The GPU compares every record with the cubic at five points. All values
must agree within 2e-7 of the largest value of their column, with the
rounding of fp32 included, or the forward keeps the cubic. Distances below
the table's shortest enforced distance are left out. The records double
the intervals, so they take the same memory as the columns they replace
and count against `spline_mem_budget`. The derivative of a quadratic is
not accurate enough for forces, so the backward pass always reads the
cubic. Forces are then the derivative of the cubic's energy, which differs
from the forward's by the tolerance above. Set `TM_CONV_PACK=0` to compare.

## B200 density and basis derivatives

The small fused density kernel keeps the original radial coefficients.
On SM100 with CUDA 13, the fp64 basis derivative permutes both operands
of each 16-term dot product in the same way. This preserves the products
and can change the last bits of a sum. Compare against the scalar path
with `TM_CONV_BASIS_J=1`, including partial tiles, inactive edges and
multiple species. Use `TM_CONV_ORDER=1` to disable automatic density
location sharing when checking that optimisation.

The [SM100 compiler comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/sm100-basis-registers-2026-12-26.md)
reports different spills for single and grouped fp32 basis kernels
across CUDA 13 releases. Check the exact compiler version, view and
term count before attributing a performance change to the model.

The B200 mixed 64-row linear tile retains the same 32-channel summation
chunks. The ordered mixed forward kernel can use fp32 spline coefficients
in place of compact rows. Check energies, forces and strain derivatives
against the exact radial model around three and four receivers per SM.
For grouped harmonic copies, compare with `TM_CONV_BASIS_SEG=0` on
structures with partial warps and inactive skin edges.

## CUDA projections with zero weights

In eligible fp32 and mixed models, the Python loader checks which angular
weights would round to zero in float32. The exact midpoint at `2^-150` in
magnitude rounds to zero. The next larger float64 magnitude keeps the full
projection. The test reads stored float32 bits and compares float64
magnitudes directly so host denormal flushing cannot change the decision.
The engine's `TM_FLUSH_SUBNORMAL` setting still governs parameter handling.
This check makes no guarantee about arithmetic on subnormal values.

See the [eight-export CPU screen](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/angular-projections-2026-12-26.md).
The reduced convolution retains
the original scalar paths and radial offsets. Different kernel choices
can change the summation order, so compare forces, stress and energy per
atom within tolerance. The fp64 loader uses the original weights.

In CUDA fp32 exact mode, shortening the final radial matrix preserves
the dot product for each retained weight and its distance derivative.
The [Lean check](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialPrefix.lean)
assumes independent output columns and fixed dot product order. The
loader excludes final layer normalization, which couples the columns.
CUDA may choose a different matrix multiplication kernel for a narrower
matrix. The usual fp32 tolerances still apply.

For CUDA fp32 cubic splines the full projection still determines the
grid and sampled error. Packing copies four stored coefficients per
retained column without rounding. It leaves the interval indices and
column offsets unchanged. The same deterministic test compares packed
and full rows for exact equality of energy, forces and stress.

On eligible three-species graphs the CUDA fp32 backward pass adds
two radial derivatives and three pairs of angular derivatives before
projecting them onto Cartesian coordinates. The projection is linear
in these inputs for a fixed edge. The [Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/EdgePullback.lean)
uses exact arithmetic. Adding in fp32 before projection and changing
the virial reduction order can affect rounding. Deterministic mode
keeps the separate projections.

With `TM_PACK_ANGULAR=1`, the eligibility test uses the same rounding
boundary. Reordering channels can change rounding. A 192-frame B200
check including strain found a peak force-component difference of
6.43 × 10⁻⁶ eV/Å from ordinary fp32. With the additional sparse contraction,
a second check against full TurboMACE fp64 measured peak differences of
7.85 × 10⁻⁶ eV/Å in fp32 and 6.72 × 10⁻⁶ eV/Å in mixed precision.

For mapped ASE outputs on SM100, test changing positions, replacing the
pinned host buffer, interleaving graph calls and retaining earlier results.
A geometry failure must still be reported before returning any arrays.
Recheck your own export and structures.
The offline [benchmark for approximate fp64 projection](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/approximate_angular_projection.py),
now in the TurboMACE data store, writes a different model and bounds only the local contraction error.

## CUDA convolution on B200

The paired fp32 and mixed forward kernels may factor a shared coupling
magnitude out of the sum over neighbours. For eligible large fp64 graphs,
the reverse basis kernel contracts the spline values and their derivatives
with the same 16-by-64 gradient using fp64 tensor cores. These operations
change summation order. Deterministic mode retains the previous reductions.

The automatic paired fp32 and mixed forward kernels can multiply the
radial weight by the input before accumulating angular components.
This changes rounding. Deterministic execution retains the previous
contraction order. The grouped fp64 receiver keeps the original spline
arithmetic and accumulation order. For a complete single-element view,
the fused reverse basis kernel can store the radial derivative in the
unused gradient slot of the constant spherical harmonic. Check energy,
forces and stress against the same model with exact radial evaluation.

## Split fp16 linear layers

An A100 computes the eligible fp32 linear layers on its fp16 tensor cores
above 1,024 atoms. A B200 does with `TM_LIN_TC=3`, in place of the products
of the next section. `TM_LIN_TC=0` turns this off. Each operand is scaled and split into a leading
fp16 number and the fp16 number nearest to the rest. The leading product and
the two cross products go to two separate fp32 sums per 32 channels. The
product of the two rests is left out, being about 2⁻²² of the whole.

The tensor cores cut off the last bits of their sums instead of rounding
them, which would pull every result towards zero. The leading sum is
therefore raised by one unit in the last place unless its last two bits are
zero. That gives back the three quarters of a unit that it loses on average.

Atoms of one element have nearly the same scalar features, so the rounding
errors of their products would be nearly the same too and would add up in
the energy. A tile of 128 atoms therefore multiplies the scalars of its
first atom in fp64, with the weights of the fp64 model, and those of the
others as differences from it, which are small.

The table compares each setting to fp64 on a B200 over twenty systems: SrTiO₃,
copper, TiO₂ and water with MACE-MPA-0, MACE-MP-0 and MACE-OMAT-0 medium,
and water with MACE-OFF23 small, 1,536 to 8,640 atoms. Each entry is a mean.
The errors of the energy and of the stress's trace are the sizes of the
mean signed errors of each system, and forces are RMS errors as a multiple
of those of plain fp32. An A100 has the same errors to within 5%.

| | Energy (eV/atom) | Trace of the stress (eV/Å³) | Forces |
| --- | ---: | ---: | ---: |
| fp32 kernels of other cards | 3.9 × 10⁻⁸ | 1.7 × 10⁻⁸ | 1.00 |
| fp32 with split products | 3.6 × 10⁻⁸ | 1.2 × 10⁻⁸ | 0.80 |
| mixed | 1.5 × 10⁻⁷ | 6.9 × 10⁻⁸ | 1.12 |

Single systems can have larger errors than with plain fp32, whose errors
cancel in part: the energy of MACE-OMAT-0 on SrTiO₃ was 7 × 10⁻⁸ instead of
5 × 10⁻⁸ eV/atom from fp64. MACE-OFF23 small on water had an energy error of
1.3 × 10⁻⁸ instead of 5 × 10⁻⁹ eV/atom, and twice the largest error in the
stress, 5 × 10⁻⁹ eV/Å³.

## fp32 linear layers on data-centre Blackwell

B200, GB200, B300 and GB300 have a tensor-core instruction of their own, `tcgen05.mma`, which adds fp16 products in
fp32. From 512 atoms the linear layers and the matrix products of the first convolution use it in fp32. Each feature
and each weight is written as three fp16 numbers: a whole number of at most 2⁸ or 2⁹, a multiple of 2⁻¹² and the rest.
The products of whole numbers add without rounding, and those of the smaller parts are added apart from them. Exact
sums matter here because `tcgen05.mma` rounds towards zero, which would otherwise shift every energy the same way. The
weights come from the fp64 model and keep more than the 24 bits of fp32, so that no rounding error of a weight repeats
on every atom. An output depends on its own row of features alone.

Only a B200 has been tested so far. Against fp64 on the same eight frames per row (mean signed error of the energy ± its standard error):

| Model, system, atoms | Energy, mean error, neV/atom: fp32 | `tcgen05.mma` | Forces, rms, 10⁻⁷ eV/Å: fp32 | `tcgen05.mma` | Stress, rms, 10⁻⁹ eV/Å³: fp32 | `tcgen05.mma` |
|---|---:|---:|---:|---:|---:|---:|
| MPA-0 medium, SrTiO₃, 8,640 | −9.3 ± 5.0 | +1.2 ± 3.4 | 7.35 | 4.94 | 3.59 | 3.18 |
| MPA-0 medium, Cu, 2,048 | +23.2 ± 4.0 | +26.1 ± 3.4 | 2.46 | 2.03 | 9.07 | 7.75 |
| MPA-0 medium, TiO₂, 2,058 | −73.9 ± 67.1 | −75.2 ± 86.5 | 6.83 | 5.36 | 7.60 | 13.01 |
| MPA-0 medium, water, 5,184 | +32.9 ± 9.2 | +48.5 ± 13.0 | 24.20 | 24.17 | 8.16 | 9.86 |
| MP-0 medium, SrTiO₃, 8,640 | −57.6 ± 2.9 | −34.2 ± 1.7 | 9.08 | 6.39 | 1.58 | 0.95 |
| MP-0 medium, water, 5,184 | −42.3 ± 2.0 | −35.7 ± 1.3 | 3.17 | 2.06 | 1.34 | 0.47 |
| OMAT-0 medium, SrTiO₃, 8,640 | −49.5 ± 2.6 | −63.3 ± 2.0 | 8.77 | 6.02 | 7.41 | 5.10 |
| OMAT-0 medium, Cu, 2,048 | −29.8 ± 2.9 | −34.2 ± 3.1 | 3.68 | 3.32 | 1.94 | 2.17 |
| OMAT-0 medium, TiO₂, 2,058 | −70.4 ± 8.6 | −48.5 ± 54.8 | 8.59 | 6.49 | 11.33 | 5.31 |
| OMAT-0 medium, water, 5,184 | +33.3 ± 1.9 | +27.5 ± 6.5 | 24.63 | 24.41 | 7.47 | 8.47 |
| OFF23 small, water, 5,184 | −5.1 ± 2.7 | −18.5 ± 1.1 | 2.35 | 1.54 | 0.92 | 1.88 |

Forces are closer to fp64 in every row, the energy in five of the eleven and the stress in six. What remains comes
from the other operations, which stay in fp32. With the same products summed in fp64 and rounded once, the energy of
OFF23 small on 5,184 atoms of water is −18.8 ± 1.3 neV/atom from fp64 and that of OMAT-0 on 8,640 atoms of SrTiO₃
−63.0 ± 2.3, as with `tcgen05.mma`. With the weights rounded to fp32 they are −6.0 ± 1.0 and −54.4 ± 3.1, near the
other fp32 kernels: there the rounding errors of the weights happen to cancel a part of the rest.

`TM_LIN_TC5=0` returns to the fp32 kernels of other cards.

## List reuse during collective motion

For a changing cell, the old list excludes only image pairs originally
at least one list radius apart. Their affine separation is bounded below
by that radius times the smallest singular value of the deformation.
The CUDA MD check bounds its square from below using the rotated Gram
matrix and the remaining off-diagonal row sums. It charges contraction
only, with a numerical margin, and rejects unsafe inverses.

For every system the check subtracts a common translation and adds the
two largest residual displacements of distinct atoms. The residual of
an atom relative to its own periodic image is zero. The largest bound
across systems must stay below the skin. Rebuilds at different steps can
change summation order and roundoff. Use `TM_MD_STRETCH=0` to compare
with the original schedule.

## Fixed-cell NVT scheduling

Compare seeded Langevin and Bussi runs at the same skin, including a
neighbour rebuild inside a speculative chunk. Check logged kinetic energy,
temperature, pressure and stress and compare final positions, velocities,
forces and stress even when the last step is between log records. A change
of skin can change summation order. Recompute each endpoint with fresh
neighbours in fp64. The thermostat exchanges energy with the system, so
total energy conservation is unsuitable as an NVT acceptance test.

## Sparse-output NVE

The automatic SM100 schedule preserves force evaluations and the Verlet
rebuild rule. At a fixed skin, compare pressure, stress and final forces
against a run computing every virial. Changing the skin can change
summation order. Validate the final geometry with a fresh calculation
and track conservation along each trajectory separately. Set
`TM_DETERMINISTIC=1` to retain the ordinary scheduling policy during
reproducibility checks.

## CUDA startup checks

The CUDA preload worker queries compiled code without launching
kernels or touching model weights. The CUDA hidden-basis inverse now
accumulates a contiguous row before transposing it. The product order
for each coefficient and the held-out acceptance checks are unchanged.

The SM100 spline builder accumulates its specialised matrix products in
double precision. The ten-input scalar density projection uses three
partial sums. The usual spline tolerance and error checks apply. A
different cuBLAS release can change reduction order, so compare results
within tolerance when switching table builders.

The SM100 hidden-basis check reconstructs all four coefficients on the
same held-out rows as the host check. It uses double accumulation, rounds
the projection and weights to feature precision and retains the existing
per-column acceptance limits. Contraction of floating-point operations
can change the last digits of the measured error. Other shapes retain the
host check. Loading another model with matching weights can reuse the
hidden projection. The engine checks the new coefficients again and
never reuses an acceptance decision. A cached grid supplies interval counts only. The engine checks
their range and budget, re-evaluates interpolation errors, builds fresh
coefficients and measures storage error. An invalid hint triggers a search.
The same checks apply to six-pair fp64 tables with compact angular coefficients.

For single-system CUDA NVE, a non-finite force or energy still triggers
the failure path. The velocity check includes the final half kick.
The multi-block pre-step saves the original state before writing updated
coordinates and velocities. It combines displacement maxima with NaN
propagation. Log calculations retain the per-system kinetic-energy
reduction. Small rounding differences in observable sums are possible
with different PyTorch releases.

On SM100, a single NVE system can use a native segmented reduction
with a double-precision addition operator. It reproduced the PyTorch
kinetic and mass sums exactly in the tested CUDA versions. The reduction
tree may change between toolkit releases.

## CUDA host table storage

The fp32 host builder computes coefficients in double precision and rounds each to float before measuring the stored error. Filling in upload order leaves this rounding unchanged.

## Partial CPU spline tables

With `TM_TABLE_REACH=1`, each stored segment uses the original grid search,
full-range column scales and error tolerance. Missing segments have no rows.
The CPU checks every in-range distance before evaluation and extends the tables
on a miss. Native lookup rejects a missing segment. When a smaller table fits
`spline_mem_budget` and a full table would exceed it, the two settings can use
different radial methods and produce different round-off and interpolation errors.

## B-spline tables

The CPU stores a radial function as quintic B-splines: one coefficient per
interval and column in fp64, and that coefficient with its difference to the
next one in fp32. An evaluation reads six neighbouring intervals. Cubic tables
store four coefficients per interval and need several times more intervals for
the same tolerance.

Within a stretch of equally spaced intervals the table has four continuous
derivatives. Between stretches the value and the slope are continuous. The
sampled error of value and slope is held to `spline_tol` relative to each
column's maximum, as for cubic tables. When it fits `spline_mem_budget`, the
grid is built to a tenth of `spline_tol` in fp64, for about 1.5 times the memory,
and to half of it in fp32, where the rounding of the stored numbers comes on top.

The first convolution on the CPU reads a table of the last hidden layer of the
radial network instead of its weights, held to a quarter of these limits, which
gives forces with the same errors.

The table lists RMS errors against `radial="exact"` on the CPU over eight
crystals, from 0.94 to 1.08 times the lattice constant (61 volumes each, 21 for
MACE-MPA-0), at the default tolerance.

| Model | Tables | Size (MB) | Energy (eV/atom) | Pressure (eV/Å³) |
| --- | --- | ---: | ---: | ---: |
| MACE-MP-0 small, fp64 | cubic | 76.7 | 2.2 × 10⁻⁹ | 4.3 × 10⁻⁸ |
| | B-spline | 5.9 | 2.8 × 10⁻¹⁰ | 1.8 × 10⁻⁹ |
| MACE-MP-0 medium, fp64 | cubic | 306 | 2.7 × 10⁻¹⁰ | 8.6 × 10⁻⁹ |
| | B-spline | 21.0 | 1.4 × 10⁻¹⁰ | 1.4 × 10⁻⁹ |
| MACE-MPA-0 medium, fp64 | cubic | 2,962 | 4.2 × 10⁻¹⁰ | 1.3 × 10⁻⁸ |
| | B-spline | 360 | 4.0 × 10⁻¹¹ | 3.8 × 10⁻¹⁰ |
| MACE-MPA-0 medium, fp32 | cubic | 2,006 | 6.4 × 10⁻⁷ | 1.2 × 10⁻⁷ |
| | B-spline | 286 | 6.1 × 10⁻⁷ | 1.2 × 10⁻⁷ |

On CUDA, B-spline tables replace cubic tables that exceed the budget. Set
`TM_BSPLINE=0` for cubic tables on the CPU or `TM_BSPLINE=1` for B-splines at
any size on CUDA.

## Bessel tables

An interpolation error near the cutoff can accumulate when many neighbours
have similar distances. At `spline_tol=1e-7` the fp64 builders of cubic tables
on the CPU and the GPUs recheck coarse active segments of a single shared,
untransformed Bessel table with a cutoff. They propose 16 intervals for
segments with fewer than 16. The full proposal must fit
`spline_mem_budget` and add at most 1% to the interval count. Only
segments whose sampled errors decrease and meet the tolerance change.
In mixed precision, CUDA can refine the outer eighth of the range to
12 intervals per segment for a 1,792-column table with several elements.
This requires ordinary species and the default non-deterministic mode.
Plain fp32 and pair-dependent tables keep their original grids.

The table lists RMS errors of cubic tables against `radial="exact"` on the CPU, over
eight crystals at 61 volumes each, from 0.94 to 1.08 times the lattice
constant. MACE-MP-0 small would need 2.4% more intervals, so its grid
does not change.

| Model | Intervals | Energy (eV/atom) | Pressure (eV/Å³) |
| --- | ---: | ---: | ---: |
| MACE-MP-0 medium, not refined | 7,408 | 1.5 × 10⁻⁹ | 3.5 × 10⁻⁸ |
| MACE-MP-0 medium | 7,464 | 2.8 × 10⁻¹⁰ | 9.6 × 10⁻⁹ |
| MACE-MP-0 small | 3,272 | 3.2 × 10⁻⁹ | 7.6 × 10⁻⁸ |

The sampled error test does not bound the total energy, forces or stress.
Validate strongly distorted and compressed structures against a float64
reference. Compare with `radial="exact"` to isolate interpolation effects.
The exact radial network still uses the selected feature precision.

## Changing composition on CUDA

The fp32 device builder can pad each 1,794-column cubic spline row
to 1,800 columns. It selects intervals and checks interpolation error
using the same 1,794 columns in both layouts. Padding changes addresses
only. Use deterministic mode to compare outputs bit for bit.

For deterministic comparisons across different call orders, predeclare all
species with `elements=` and set `TM_DETERMINISTIC=1`. A new species can
change the spline grid for earlier species in MPA-0. Selecting only active
first-layer basis columns does not change how those grids are prepared.

For 1,794-column Agnesi tables on SM100, the device search evaluates a
common knot once when the two radii compare equal within the same pair,
segment and batch. All interior test points still contribute to the error
check. A different batch shape can change cuBLAS rounding. The first
convolution can copy a subset of columns to the host for fitting, with
the original coefficient precision and reconstruction checks.

On smaller CUDA fp32 graphs the joint angular derivative can change
rounding in forces and stress. On SM80 the two-block schedule and
four-warp reduction within a 32-edge tile can also change summation
order. Exercise both sides of the 12-atoms-per-SM and 32-edges-per-atom
thresholds. Deterministic mode excludes this atomic path. Check replay
across changes of size and neighbour count.

On SM80 the fp32 image-list replay test changes the positions, cell and stream
and rebuilds the list. It compares forces, energies and stresses with automatic
replay limited to graphs below 1,280 atoms.

The fixed-width SM80 linear kernels keep the fp32 multiply-adds and reduction
order of the generic 64-column kernels. Compare with `TM_LIN_BIG_BN=64` in
deterministic mode for full and partial species tiles.

SM80 forward tiles, including fp32 tiles from 1,024 atoms (896 on eligible
dense two-species graphs) and the larger
fp64 tiles, change the order in which blocks are scheduled. Each channel retains its spline coefficients, arithmetic and
neighbour order. The backward pass retains its usual atomic rounding.

Grouping receivers by channel in SM86 fp32 forward convolution preserves
each receiver’s edge order, including partial single-species tiles from
216 atoms. The two halves of a warp share
no edge data, even with unequal neighbour counts or only one active
receiver in the final warp. Reusing the last spline row also
preserves the local coordinate and polynomial evaluation for each edge.
Compare energies exactly against
`TM_FWD_CPT=1` and allow for the usual atomic reduction order in derivatives.
In fp32 and default mixed precision, splitting SM86 receivers across
edges or groups of 32 or 64 channels can also change that order. The ordered receiver uses the original edge
index for each sender, harmonic and gradient. Only the order of atomic
additions can change. Set `TM_RECV_STAGE=32` to compare against the
single-block receiver. Include skin lists on either side of the mean
limits of 64 edges for large silicon cells and 100 for SrTiO₃.
For single-species fp32 cells with 216–511 atoms, check both sides of
48 edges per atom where the ordered receiver changes its grouping.

On SM80 and SM86 the fp32 device builder first tries 1,792 intervals for a
single 1,794-column Agnesi table at the default tolerance of 1e-7
over 0.4 to 6 Å. Both the interpolation check and the sampled error
after storing the coefficients in fp32 must pass. If either fails or
the table exceeds the budget, the ordinary search runs. The grid can
change rounded outputs. Use `TM_GRID_STEPS=1` to skip the trial.

On SM100, `TM_GRID_STEPS=2` lets the fp64 device builder test an intermediate interval count
for a single 1,794-column Agnesi table. A prediction based on cubic
interpolation error only proposes the count. Acceptance still requires
the sampled value and radial derivative checks at the requested tolerance.
The stored coefficients are checked as usual. Interpolation on a different
grid can change energy, force and stress results even in deterministic mode.

For the same B200 table in fp32, mixed or fp64, `TM_GRID_STEPS=3` tries
a fixed total of 1,792 intervals at the default tolerance of 1e-7 over
0.4 to 6 Å. The local spacing varies between segments. Both the interpolation
estimate and the sampled error of the stored coefficients must pass. If
either exceeds the tolerance, or the proposed table does not fit, the
builder runs the ordinary search with its existing memory and warning rules.
This is a sampled check. Changing the grid can change the outputs.

For a split MPA-0 medium export, B200 checks each table separately
with `TM_GRID_STEPS=3` in fp32, mixed and fp64. A table that misses the
sampled tolerance after rounding falls back to the adaptive search.
The two tables can select different intervals
for the same distance. Compare energy, forces and stress against the
original model with `radial="exact"`. Expect small interpolation differences.

On B200 the fp64 linear kernels can share the result of a double-precision
division across lanes that scale the same row. This preserves the
normalisation formula and the order of the matrix products.

## Degree-three CUDA force derivatives

For an aligned row of 16 spherical harmonic gradients in the standard
axis order, the force kernel differentiates the summed polynomial before
projecting it onto the unit sphere. The gather still sums contributions
in the original order. Compare force components and strain derivatives
at fixed precision and reduction mode. Expect some rounding differences
from the earlier per-term projection.

## Automatic CUDA neighbour lists

A padded list can include extra edges beyond the physical cutoff and
change the order of fp32 reductions. Compare current energy, forces
and stress against a fresh search with `skin=0`. The
[Verlet proofs](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean)
cover fixed cells and a bound on contraction under strain. For MP-0,
MPA-0 and OMAT-0, reuse requires a check of the full geometry,
species and periodicity. The proofs use exact distance inequalities.
Test the floating-point guard
and the effects of extra edges on the reductions separately.

## Shorter ASE neighbour lists

The CUDA calculator's optional 0.1 Å inner skin normally limits each
Cartesian component of displacement to less than 0.025 Å at fixed cell.
The change in pair distance is below 2 × √3 × 0.025 Å, which leaves every
omitted pair beyond the cutoff. At 2,048–65,536 atoms with the 0.5 Å
outer list, when one scan can validate both lists and the rounding allowance is below 0.01 Å, the limit
is on distance instead. Twice the largest Euclidean displacement must fit
within 0.1 Å after that allowance, which gives the same guarantee. Different lists can change floating-point summation
order. The same checks apply at every
[trial size and delay](guide/compute.md#ase-calculator-lists).
Deterministic mode disables this optimisation.

## Repeated environments

Grouping compares species and directed edge vectors, including periodic images.
A hash match alone cannot merge rows. Ordinarily the dictionary compares
the original displacements exactly in float64.

For a regular lattice the classifier can instead use integer displacements.
On each axis the smallest positive coordinate must be between 0.5 and 6 Å.
One construction must reproduce **every** coordinate on that axis exactly
in float64, using either integer multiples of this spacing or a cell
translation plus a half-cell or quarter-cell basis offset. Positions must
lie in [0, 256] Å. Every signed image component must be an exact multiple
of the spacing in float64 and at most 256 Å in magnitude.

The compact graph converts integer differences back to Å. This avoids
cancellation between translated coordinates. If any component changes by
more than `2^-44` Å, the lattice path declines. It also declines if a changed
vector is shorter than 1 Å or its squared length lies within `1e-10` Å² of
the 6 Å cutoff squared. These limits apply to geometry only. The engine keeps
the original arrays for bitwise change checks.

Four rounds cover the forward and reverse dependencies
of a two-interaction force on a symmetric graph. Two more preserve the
endpoints needed to differentiate translations of a whole force class.
The engine sums each class's forces and divides by its population.
The three components have independent dictionaries.
If any one axis exceeds the dictionary capacity the full evaluation runs.

The grouped and original paths can use different kernels, reduction orders
and weights. Their floating-point outputs can differ even with
`TM_DETERMINISTIC=1`. That switch concerns repeatability within one path.
A weighted representative can receive thousands of edges after grouping.
For deterministic fp64 gradients the engine sums these contributions by
sender to avoid overflowing a fixed-point accumulator.
In fp32 and mixed precision the defect path splits large groups into chunks
of at most 128 members to reduce rounding in weighted gradients. Use the
ordinary graph (`repeated=False`) when comparing against an existing bitwise reference.
The default skips automatic grouping in deterministic mode. A positive CUDA
skin can also change the reduction order relative to a freshly built list.

For [homogeneous strain](guide/compute.md#homogeneous-strain), the same
linear map acts on every edge. Two identical vectors therefore stay
identical, and the engine evaluates the radial functions again at their
new lengths. If the spectral norm of `F - I` is at most `s`, no distance
shrinks below `1 - s` times its original length. Preparing neighbours to
`r_max / (1 - s)` with an additional rounding margin includes shells
that can cross the cutoff. A different summation order and transforming
edge vectors directly can change the last bits.

The SM100 stable bin sort preserves the full list's indices and integer
images in order. A compact first call can form shifts from those images
on the GPU. SM100 fp32 linears and the mixed 20-channel readout can
use different product accumulation orders. Compare within the precision
tolerance, including forces and stress. The readout retains fp32 products.

Automatic slab recognition keeps all layers along the open axis and
checks every copy in the periodic plane. Cached plans include periodic
flags. For isolated defects the local classifier must verify lattice
coordinates, shifts and neighbourhoods before reducing the graph.
A changed coordinate invalidates the static plan. No prior energy,
force or stress is returned for a new geometry.

Automatic neighbour-list reuse uses the same cutoff and displacement
and strain checks as explicit list reuse. A position sample can inform the
padding width. At 8–215 atoms, include a displacement beyond
half the skin, using an unsampled atom where available. At 13,825–32,768 atoms, check
that an out-of-memory retry discards the failed padded list. Only a check
covering every position, the cell, periodicity and atomic numbers can
authorise reuse. At a fixed cell, the fast check tests each
squared displacement against one quarter of the squared padding, with
a margin for rounding. If that fails, the ordinary
bound can remove a common translation and use the sum of the two
largest residual lengths. For a fixed cell that sum must fit strictly
inside the skin with a rounding margin. A single atom moving more than
half the padding need not trigger a rebuild.

For a centred list filtered by endpoint bounds, check the first frame
after filtering, a later change within half the skin but outside one
atom's bound and a change of cell. Each omitted pair has an additional
1e-6 Å allowance when comparing reference distances in fp64.

The native CUDA submission uses the same float64 displacement test as
the ordinary fixed-cell path, including the margin at half the skin.
With fp32 features, positions and the cell still use float64. The
binding copies the current positions only after the bound passes.
Check that changing the stream or output layout preserves results and
that later calls leave previously returned arrays intact.

A centred list uses a synthetic search reference. Even on the first
call with that list, all current positions must pass the half-skin
check against the computed midpoints. Distances, forces and stress
use the actual coordinates. Check the transition and a later excursion
against `skin=0`. The changed edge order can affect fp32 rounding.

Rebuilt lists receive new graph versions, including when device tensors
are passed directly. For a changing cell, check integer image offsets
against the current cell and normalise stress by its volume. Include
a wrapped atom that forces a new search. Summation order can
differ from `skin=0`, so compare within the precision tolerance.

[Automatic cell recognition](guide/compute.md#automatic-cell-recognition)
checks a common repeating motif in the supplied order. A stored reference
can also certify a common linear map. Candidate factors may be adjacent
float64 values when division reverses a rounded cell multiplication.
The same rule applies to a diagonal unit cell recovered from a supercell.
Each candidate step multiplied by its copy count must reproduce the cell
entry. A previous mismatch can guide an early rejection. Acceptance still
requires every coordinate to match exactly. The basis search
adds 0.35 Å to the cutoff. For a build radius R, deformation F from the
build cell and maximum non-affine basis displacement d, an omitted
distance is at least R times (1 minus the Frobenius norm of F minus
identity), less 2d. Reuse requires this bound to exceed the cutoff plus
1e-9 Å. Image shifts and positions are updated every evaluation. Short contacts
below 1 Å and shells within 1e-9 Å² of the squared cutoff force ordinary
evaluation. Tilings, reduction order and cancellation in the full
supercell can still give slightly different results.

A prepared periodic basis stores the smallest distance margin to the
cutoff and the 1 Å short-contact limit. A bound on edge-length change
comes from the build radius times the Frobenius norm of the deformation
relative to identity, plus twice the largest internal displacement.
When that bound plus 1e-9 Å lies below both margins, the edge checks
are already satisfied. Otherwise the model checks the current basis
edges directly or rebuilds if the padded list could omit a neighbour.
The bounds always refer to the build geometry.

[Fixed background updates](guide/compute.md#fixed-background-updates)
extend the search radius by twice the maximum displacement plus a rounding
margin. In a local input region, an edge needs one displacement
allowance per mobile endpoint. A frozen pair outside the cutoff and
rounding margin can never enter the cutoff. For two interactions, a moving site can affect site energies up
to two edges away. Their evaluation requires another two layers of input
sites. Subtracting the reference contribution and adding the current one
includes the forces across that boundary and the strain derivative.
Cancellation and reduction order can change the last digits. No Taylor
approximation or force extrapolation is used.

## How close to mace-torch

The table gives the absolute limits of the trained short-range model parity test. Energy differences are divided by atom count, and the other columns use the largest difference over components or atoms. Other tests use different limits. [Trained-model parity test](https://github.com/SMTG-Bham/TurboMACE/blob/main/tests/parity/test_parity_mace_torch.py)

| Network precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) | Atomic energy (eV) |
| --- | ---: | ---: | ---: | ---: |
| fp64, default splines | 5 × 10⁻¹⁰ | 1 × 10⁻⁶ | 1 × 10⁻⁸ | 5 × 10⁻⁹ |
| fp32 | 5 × 10⁻⁷ | 1 × 10⁻⁵ | 5 × 10⁻⁸ | 1 × 10⁻⁵ |

Two limits are wider: 4 × 10⁻⁹ eV/atom for the fp64 energy of MACE-OMAT-0 medium with splines, and 3 × 10⁻⁷ eV/Å³ for the fp32 stress on the CPU.

To check a trusted local export against the original checkpoint, set `TM_OMAT_MODEL` to the MACE-OMAT-0 medium
`.model` file or `TM_MACE_OFF_DIR` to a directory containing `MACE-OFF23_small.model` or `MACE-OFF23_medium.model`.
The CPU selection runs the fp64 and fp32 spline paths and exact fp64 with a CPU mace-torch reference.
Use `-m 'slow and cuda'` for the three CUDA paths and their CUDA reference. Without a matching file the cases skip.

```bash
python -m pytest -q -rs -m 'slow and not cuda' tests/parity/test_parity_mace_torch.py::test_real_models
```

Each comparison checks batch shapes before subtracting. The test compares stress only for fully periodic systems.
The default log is `build/parity/errors.jsonl`. Keep `TM_PARITY_MEASURE` unset to enforce the limits.

Synthetic exact-radial CPU qualification uses absolute limits of 10⁻¹⁰ eV/atom, 10⁻⁹ eV/Å and 10⁻¹⁰ eV/Å³. The shared fp32 contract for other test families uses 2 × 10⁻⁵, 2 × 10⁻⁴ and 2 × 10⁻⁵ respectively, with each limit scaled by the larger of one or the corresponding reference magnitude. The CUDA TF32 smoke test compares against fp32 with a relative error threshold of 10⁻². These are test limits, and actual errors depend on the checkpoint and structure. [Qualification tests](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/qualification/test_q1_parity.py) · [Shared tolerances](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/support/tolerances.py) · [CUDA tests](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/backends/cuda/test_cuda.py)

- **Reference calculation.** Use `precision="fp64", radial="exact"` on CPU or CUDA to evaluate the radial network directly. Short-range models typically agree with mace-torch to floating-point rounding.
- **Default calculation.** `radial="spline"` approximates the radial network. The default `spline_tol=1e-7` targets interpolation error relative to each column's maximum. A warning reports the achieved error if a table misses its target.
- **Lower precision.** `precision="fp32"` changes network arithmetic and spline storage. Host geometry and outputs use float64. Resident Metal tensors use float32. On CUDA, `model.engine.tf32 = True` also lowers the precision of dense matrix products; `precision="mixed"` is the faster compensated variant described below.

On Metal, the [automatic spline limits](reference/configuration.md#metal-spline-memory)
depend on the Mac's memory capacity. Two Macs can select different radial
paths at the same tolerance. Record the `radial` entries in
`model.engine.memory_report()` after the call. Compare energy, forces and
stress against CPU fp64 with `radial="exact"` on the same structure.

## Symmetric contraction compaction

The [Lean theorem](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Symcon.lean)
shows that an accepted remapping preserves every ordered lookup and the result
of any common accumulation step on those lookups. It assumes the selected rows
are copied unchanged and the coefficients stay in order. The pass runs after
the existing relative cutoff of `1e-14` on symmetrised coupling coefficients.
That cutoff, the Python implementation and native forward and backward kernels
are outside the proof. Check energy, forces and stress on the intended backend.

The optional [column merge](guide/export.md#merge-duplicate-contraction-paths)
uses exact equality up to sign for every coupling coefficient, output index
and monomial reference, with no tolerance on coefficient differences.
The [merge proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Merge.lean)
establishes the identity for an exact signed addition and gives the contribution
of a rounded weight's error before evaluation rounding. The `exact` setting
checks every weight sum with TwoSum. The `fp64` setting allows rounding.
Even representable sums can change last bits when a backend distributes
multiplication differently. Neither proof bounds the error of a complete model.

The [moment factorisation proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Moments.lean)
checks each output, weight index and multiset of factors in coefficient
order. It assumes associative, commutative multiplication. The exact
polynomial is unchanged, including repeated factors. Floating-point
evaluation and the order of gradient accumulation can change. Compare
energy per atom, forces and stress with the ordinary export.

## Two-element exports

For [two retained species](guide/export.md#export-for-a-subset-of-elements),
the sender embedding is constant within each species. The
[Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean)
splits the edge sum by species and proves equality of the first message
and its directional derivative for a fixed assignment. Floating-point
rounding can change. Compare energy, forces and stress on mixed structures
and on structures containing only one retained element. Remap species
indices if supplying a prebuilt graph.

## Single-element exports

The [radial basis proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean)
shows that the first message is unchanged in exact arithmetic for a
constant sender embedding. It covers the sums over edges, hidden units
and channels. The directional derivative proof applies the product rule
to the radial and angular inputs with fixed learned weights. It assumes
the exporter has selected the correct element
and weights. The proof does not bound rounding or spline interpolation.

Compare the [restricted file](guide/export.md#export-for-one-element)
with the original on the same pure-element structures. Check energy per
atom, forces and stress with fp64 exact radials first. Repeat at the target
precision and spline tolerance. The CPU loader now interpolates the hidden
activations for eligible models, so the spline grid and rounding can differ.
CUDA exact fp32 and fp64 evaluate those activations directly. Moving
the projection changes rounding, including in the force and stress
derivatives. The CUDA spline and mixed paths keep their existing widths.

## Mixed precision (CUDA)

For large multispecies systems on SM100, splitting the shared scalar
and vector projection into half-precision products can amplify force
rounding. Eligible 128-channel spline projections use compensated TF32
in the forward and reverse passes. The exact readout keeps its existing
arithmetic. Check energy per atom, force components and stress components
against exact radial FP64, including the frames where the list changes.

For lists with a positive skin and a fixed, nonsingular periodic cell, a sufficient
reuse test checks that every Cartesian displacement component is strictly below a
quarter of the skin in magnitude. Twice the largest displacement norm is then below
0.867 times the skin. If this test fails, the full norm determines reuse as before.
A nonfinite displacement cannot pass either test.

The A100 mixed first-layer basis kernel can split and scale an activation once for
all 64 output columns of a tile. It retains the per-row scale, 32-term fragments,
rounding correction and summation order, including on partial row tiles.
The small A100 mixed forward schedule changes the number of channels assigned
to each lane. It keeps the compact spline coefficients and summation order for
each channel. Use the existing mixed precision tolerances.
From 1,536 atoms, eligible mixed linear products reuse each scaled activation
across 128 output columns while retaining the same 32-term summation order.
With default atomic reductions the order of gradient sums can still vary
across calls.

The early mixed linear crossover on A100 (256 atoms) and B200 (512 atoms) applies
at up to 64 directed edges per atom on average. Eligible denser graphs also switch
early, up to 80 edges per atom in the forward pass and 128 in the reverse pass.
Others keep the previous small-row arithmetic through 768 atoms. This limits rounding error
on the compressed Si512 cells tested. Average degree covers the entire
batch. It includes the skin, except where
[`TM_SKIN_ROWS`](reference/configuration.md) leaves it out. It cannot identify individual close contacts or
guarantee an error bound. A compressed Si1000 cell exceeded 1e−6 eV/atom
against exact fp64 with both the earlier and current mixed schedules.
See the [measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/mixed-crossover-2026-12-15.md).

To test a batch on either side of the scheduling cutoffs, run
`turbomace bench cuda-workloads --model MODEL.tmace --revision REV --section mixed-density --precision mixed`.
Each Si512 batch contains four 128-atom structures. The first compressed
structure stays fixed as the number of compressed structures increases
from one to four. With a 6 Å cutoff and 0.015 Å skin its mean degree is
about 98, while the whole batch starts at about 59. Check each component
of `max_abs_error` by structure against the exact CUDA fp64 calculation.
The study also includes an ambient batch, a short contact and compressed
single crystals up to 4,096 atoms.

On A100, eligible mixed linear layers can switch kernels at 256 atoms. The different products
and sums can change rounding. In fp32 and mixed precision, splitting a receiver across two
blocks can also change the order of floating-point atomic additions. Compare energy per atom,
forces and stress with a CUDA fp64 calculation using `radial="exact"`. Setting `TM_DETERMINISTIC=1`
keeps both previous A100 schedules. The spline tolerance is unchanged.

A100 forward warp counts and receiver block counts can change the reduction order in fp32 and fp64. Eligible fp32
and mixed atomic receivers reuse intermediate values when evaluating a cubic and its
derivative. Both changes can affect rounding. With no explicit atomic override, deterministic mode keeps the original order.
On SM80, four-wide staging in the fp32 joint receiver copies the same
16 harmonics in the same order. The [Lean check](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/ReceiverLoads.lean)
covers indices and offsets. It assumes aligned bases. The atomic
additions can still round differently between runs.

On B200, the packed density specialisation fixes both column indices
and the default ZBL arithmetic. For a cutoff exponent of five and a
prepared pair table, the forward kernel can use a fixed loop count. It
keeps the multiplication order. When that pass supplies convolution
locations, ties retain input order and skin edges sort last on rows of
up to 256 edges. Longer rows retain input order throughout. The density
sums keep their original accumulation order.
A different arithmetic setting keeps the
general kernel. For the experimental split export, check the fused pass
against separate repulsion using the same file. Changing the radial grid
itself can change interpolation error.

The B200 density copy keeps the coefficients and interval lookup of the
main table. In fp64 it interleaves the two planes without
changing precision. The two sums retain their original order. To check the
copy, compare deterministic output with a budget that covers the padded
table alone and with a budget that also covers the copy. With a single
prepared element the one-warp kernel uses that element for both ends of
each edge. The repulsion cutoff, spline evaluation and reduction order
remain the same. The general lookup resumes if the element set expands.

The 128-channel B200 density tree uses the block index directly as the atom
index in fp32, mixed and fp64. Threads still sum the density gradient in the same warp and block
order. This does not change the reproducibility limits of atomic reductions
elsewhere in the model.

On A100 and B200 the two-warp fp32 and mixed density pass can share per-edge spline indices and interpolation
coordinates with the convolution. It preserves the original index as the tie-breaker
for equal rows. Lists longer than 256 edges keep their input order.
For SM100, test graphs just below and above the mean degree limit
(64 for fp64, 96 for fp32 and mixed) with an active repulsive pair.
Include steps that cross the covalent cutoff and compare the energy,
forces and virial against the standard block kernel.
The two-warp density and ZBL pass retains the forward reduction order. The fused backward pass can change gradient rounding.
Scheduling the same channels across neighbouring receivers on A100 keeps the
edge order within each output channel. It does not change the interpolation or
combine distinct environments. The usual caveats about backward atomics still apply.
Aligning MPA-0 rows preserves the logical columns. To check table padding independently,
compare deterministic outputs with a tight spline budget and a budget that allows padding.

On SM100 the automatic linear kernel can start using compensated products at 512 atoms. Comparing runs across that boundary or against a different kernel can show roundoff differences even in deterministic mode. Test near contacts as well as equilibrium geometries. The 128-column mixed linear specialisation keeps the 32-term scale, rounding correction and accumulation order for each output, including partial row tiles. The mixed forward convolution pairs independent channel operations while retaining the per-channel accumulation order. Padding a device spline table changes its storage stride and leaves the grid and error target unchanged.

`precision="mixed"` (CUDA only; `pair_style turbomace ... precision mixed` in LAMMPS) is the float32 engine with
faster arithmetic in two places, each compensated so the error stays at float32 level:

- **Linears** on tensor cores: each float32 operand is split into two fp16 halves (scaled per row and per weight
  block), three half-precision products per tile are summed in float32, and the products' round-toward-zero bias is
  corrected. The linear of the species embedding stays in float32: its rows are the same for every atom of an
  element, so its rounding would not average out.
- **First-layer convolution**: the basis path from 300 atoms (for eligible graphs from 128 on a full A100 and 208 on a B200), its products on the same split-fp16 kernel.

Energies are summed in float64. For full K tiles the specialised CUDA kernel uses the same
per-row scales and rounding correction as the general mixed kernel. The floating-point atomic
receiver can accumulate in a different order on SM100. Use `TM_DETERMINISTIC=1` when checking
repeatability with fixed inputs and a fixed execution plan.

On B200, the automatic small fp32 matrix kernel can change summation order at 769–1,024 atoms. The previous cutoff still applies in deterministic mode. Paired fp32 instructions update two independent sums. The automatic four-warp forward schedule changes how neighbour contributions are grouped. Compare forces, energy per atom and stress to fp64 when crossing a scheduling boundary. Deterministic mode keeps its existing forward split. Direct writes to mapped host buffers change where the final results are stored and retain the same arithmetic. Each grouped linear output retains its term order. The single-system virial reduction distributes the nine components across four warps with the same binary addition tree. These changes preserve the spline tolerance. The default atomic receiver still allows run-to-run variation.

The B200 first-layer basis kernels pair independent fp32 harmonic sums. Each sum retains its scalar
fused multiply-add order. The radial dot product and warp reduction are unchanged. In deterministic
replay, all 288 energy, force and strain-derivative arrays matched the scalar build byte for byte.

The host checks the first-layer basis using coefficients rounded to the feature precision. Storing each column contiguously preserves the order of its dot product and leaves the acceptance thresholds unchanged.

The B200 mixed forward kernel uses the existing midpoint polynomial when reading ordered spline records. In eligible fp64 receivers, lane zero writes the radial derivative and the other active lanes write angular derivatives. This changes scheduling in the atomic path. Use deterministic mode when checking whether the same inputs give identical outputs.

For eligible B200 fp64 atomic receivers, the derivative of the cubic uses
intermediate values from Horner evaluation. A different grouping of products
and sums can change the last bits. The deterministic receiver retains its
previous evaluation order. The fp32 and mixed receiver layout changes the
placement of the inputs in shared memory and preserves their precision.

Complete 128-channel fp32 matrix tiles on A100 and B200 preserve the accumulation order
within each output. B200 can reuse the same inputs for two adjacent groups of columns.
The rest of the calculation can still involve unordered floating-point additions.
Writing directly to pinned host memory preserves the output types and geometry checks.
Reusing launch arguments never reuses coordinates or results across calls.
An invalid geometry still raises an error, and a later valid frame can reuse the graph.

The B200 small fp32 matrix kernel pairs independent output columns and keeps each column's accumulation order. The fp64 grouped kernel checks the channel dimensions of every term before specialising, and masks incomplete row tiles. Direct fp64 spline reads preserve the order of the polynomial evaluation. For bitwise comparisons, enable deterministic mode on both builds.

The [dense scheduling proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/DenseSchedule.lean)
checks channel indexing and shows how four receiver walks interleave
eight walks with the same exact sum. Floating-point atomic additions can
round differently. Compare energy per atom, force components and stress
on identical frames. Spline fitting, validation and cutoffs are unchanged.

The medium and large fp32 schedules on SM100 change which channels a warp processes.
Above six and up to ten atoms per SM, the paired fp32 kernel still sums
each channel in one warp. Rounding can change, so check energy per atom,
forces and stress against fp64 across the six-atom boundary. Deterministic
runs retain the previous medium schedule. The grouped basis backward pass
reduces the radial derivative in the slot for the constant spherical harmonic.
The CUDA replay test compares deterministic results with one channel per thread
and ungrouped basis edges, and checks floating-point atomics separately.

On B200, skipping the initial compilation attempt leaves the mixed kernel arithmetic unchanged. The deterministic startup checks compare all outputs byte for byte.

On SM86 and SM100 the ordered mixed forward kernels can evaluate the original fp32 cubic
in place of the compact midpoint polynomial. This changes rounding without changing
the spline grid or tolerance. Deterministic calls keep compact coefficients.
Compare against exact fp64 with the mixed error bounds.
For padded MPA-0 tables the compact scale is computed only from
the logical columns. The fp64 linear schedule may switch from cuBLAS to a grouped kernel
for 16,385–32,768 atoms. Its reduction order can change the last bits. To compare
with the earlier size limit, set `TM_LIN_BIG_N=16384` before loading the model.
The four-stage kernel for eligible 128 by 128 products preserves the reduction order.

Measured against fp64 of the same model, worst over the structures below (Si 64-32,768 atoms, BaTiO₃ 20,480 atoms
and two close-contact cells, A100): relative force and stress errors and energy per atom.

| Model | Precision | Force | Stress | Energy (eV/atom) |
| --- | --- | ---: | ---: | ---: |
| MACE-MP-0 | fp32 | 1.3 × 10⁻⁶ | 2.9 × 10⁻⁷ | 1.1 × 10⁻⁷ |
| MACE-MP-0 | mixed, `TM_MX_K32=0 TM_MX_H16=0` | 8.9 × 10⁻⁷ | 3.3 × 10⁻⁷ | 1.0 × 10⁻⁷ |
| MACE-MPA-0 | fp32 | 1.5 × 10⁻⁶ | 4.1 × 10⁻⁷ | 1.3 × 10⁻⁷ |
| MACE-MPA-0 | mixed, `TM_MX_K32=0 TM_MX_H16=0` | 1.1 × 10⁻⁶ | 6.2 × 10⁻⁷ | 1.1 × 10⁻⁷ |
| MACE-MP-0 | mixed, `TM_MX_K32=0 TM_MX_H16=1` | 1.0 × 10⁻⁶ | 6.2 × 10⁻⁷ | 1.0 × 10⁻⁷ |
| MACE-MPA-0 | mixed, `TM_MX_K32=0 TM_MX_H16=1` | 1.3 × 10⁻⁶ | 6.2 × 10⁻⁷ | 1.1 × 10⁻⁷ |

The plain float32 rows are for comparison; the mixed rows were measured with `TM_MX_K32=0 TM_MX_H16=0` (the
linears' rows scaled per 16-wide K chunk, the float32 spline table everywhere). Mixed precision's defaults are
`TM_MX_K32=1` (the linears' rows scaled per 32-wide K chunk) and `TM_MX_H16=2` (the layer convolutions'
forward generally reads a compact radial spline table with the quadratic and cubic terms in fp16, with the SM86 and SM100 exceptions above; `=1` also its K-form receivers;
see the configuration reference). With these defaults the largest force error on Si 64-32,768 atoms and BaTiO₃ (no
close contacts) is 3.6 × 10⁻⁶ eV/Å (MACE-MP-0; 3.0 × 10⁻⁶ with `TM_MX_K32=0 TM_MX_H16=0`) and 3.1 × 10⁻⁶ eV/Å
(MACE-MPA-0), stress 1.7 × 10⁻⁶ and 9.9 × 10⁻⁷ relative, energy 1.1 × 10⁻⁷ eV/atom. For comparison, symmetrix `float32-mixed` against its own fp64 on those structures: MACE-MP-0 forces 5.0 × 10⁻⁶ eV/Å at most, stress 1.9 × 10⁻⁶, energy 1.2 × 10⁻⁷ eV/atom; MACE-MPA-0 5.7 × 10⁻⁶ eV/Å, 3.8 × 10⁻⁶, 4.2 × 10⁻⁸ eV/atom. Plain fp32 and fp64 results are unchanged by the mode. `TM_LIN_TC=0`
keeps the linears and the basis products off tensor cores. Results are identical between
runs with `TM_DETERMINISTIC=1`, as for fp32. Use fp64 for Hessians, phonons and other finite-difference work.

## Check your own model

Run the foundation-model scan from the checkout with a trusted short-range checkpoint.
It compares dimer and crowded-environment energies, forces and directed edge counts
around the cutoff. Set `TM_QUAL_HEAD` to select a named head.

```bash
TM_QUAL_CHECKPOINT=/path/to/model.model TM_QUAL_DIR=scan-results \
  python -m pytest tests/qualification/test_q1_parity.py -k foundation_model_bond_scan
```

The suite also checks finite-difference forces and stress, periodic images, model heads
and batch composition. [Qualification tests](https://github.com/SMTG-Bham/TurboMACE/tree/main/tests/qualification)

## Quartic integration

The public schedule was checked on 4,096-atom diamond Si at 300, 450 and 600 K
and diamond Ge at 600 K with MPA-0 medium in CUDA fp64. Two independent 48 ps
runs per condition passed the criteria below. See the
[validation protocol and measured errors](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-quartic-nve-780.md).
The estimates apply to the sampled observables and conditions.

The [opt-in split integrator](guide/md.md#opt-in-quartic-nve) changes the numerical
integration protocol. It checks that every atom remains less than 1 Å from its reference
site at full evaluations, keeping the fixed 2 Å neighbour skin valid. Each run checks
finite forces and total energy, energy excursion below 0.1 meV/atom from step zero and,
from 3 ps onward, an absolute fitted drift below 0.01 meV/atom/ps at completion.

Qualification additionally compares against full-force 1 fs Verlet from the same
equilibrated state. Use an 8 fs observation grid, 128 sampled sites and a Hann window.
Require velocity-spectrum total variation below 0.05, relative mean temperature
difference below 2% and relative RMS displacement difference below 5%. These
offline checks are independent of the runtime guards. Verify new observables and
longer trajectories against full-force controls. Passing endpoint energy checks alone
cannot establish agreement of dynamical observables.

## PLUMED walkers on MPI ranks

With `TM_PLUMED_MPI_KERNEL` set to the MPI and OPES enabled kernel, run
`python -m pytest -q tests/pimd/test_plumed_replicas.py`. The integration test
uses four CPU ranks.

- **Shared histories.** Two groups of two ranks share an OPES and a metadynamics
  history, with one and eight beads. Each group replays the measured centroids
  directly through PLUMED. The test checks the bias within 1e-11 eV, the bias forces
  within 1e-10 eV/Å, and the times and centres of the shared kernels or hills. Each
  walker's bias must also differ from an independent replay. Resuming after step four
  must reproduce the bias, beads, printed values and shared records through step
  eight. The test also rejects a model cutoff mismatch before the first force call,
  a missing rank checkpoint, an altered history and one with extra records.
- **Replica exchange.** Four windows on four ranks must match the same windows in one
  process: the same swaps, with the beads within 1e-12 Å and the logs within 1e-10.
  At every attempt, PLUMED's own GREX interface must give both bias differences
  within 1e-12 eV. `tests/pimd/test_opes_protocol.py` repeats the comparison without
  MPI, and with a restart on, after and before an exchange.

This tests the interface on harmonic models. It does not establish
free-energy convergence.

## Classical umbrella sampling

For a matched comparison between separate and batched windows, keep the
initial velocities, seed and each window's `structure_ids` entry fixed and
set `noise="hash"`. Compare the CV, bias energy and trajectory per window.
The harmonic-trap test also checks the profile against the analytic result
with both MBAR and WHAM after reading the COLVAR files.

## Known limits

- **Relaxation Hessians.** On eligible large CUDA batches automatic compact RFO and trust-region updates keep the initial curvature outside the basis and can change rounding. Compare accepted steps, trust radii and convergence to the same force threshold against dense steps.
- **Hessians and phonons.** Check a displacement sweep with fp64 exact radial evaluation before interpreting a soft mode. Splines have piecewise curvature, and small displacements amplify force errors. See [Vibrations, phonons and thermochemistry](guide/vibrations.md).
- **Cutoff and basis.** Some attention or nonlinear models already have a jump at the cutoff. The export preserves it. For the Chebyshev basis, TurboMACE differentiates the radial term that mace-torch omits from its forces.
- **Stress on open axes.** TurboMACE divides the strain derivative by the supplied cell volume. In a slab or a molecule in a box, mace-torch may extend the cell before dividing. Compare virials or use the same volume when checking stress.
- **Polar models.** Atomic energies include electrostatic terms and sum to the total. Open-boundary dipolar models inherit an [orientation dependence](https://github.com/ACEsuit/mace/issues/1719) from the finite charge displacement used in real space. [Check open molecules](guide/polar.md#check-the-orientation-of-open-molecules) in fp64 before interpreting small energy differences or torques. For checkpoints trained with pair repulsion, select the export convention used during training. See [Run a MACE-POLAR model](guide/polar.md).
- **Polar stress in small cells.** With MACE-POLAR-1-M or L, rounding in the local features can affect fp32 stress and forces in compressed periodic cells. [Use fp64 and check precision](guide/polar.md#check-precision-in-compressed-cells) before relying on those derivatives.
- **Polar slabs.** With the slab dipole correction, shifting all atoms together along z can change the energy and leave a net force. This also occurs in mace-torch 0.3.17 with graph_longrange 0.4.4. For [water on MgO(001)](https://github.com/SMTG-Bham/TurboMACE/issues/1079), a 1 Å shift changed the MACE-POLAR-1-S energy by −0.193 eV. [Keep a common height when comparing slabs](guide/polar.md#compare-polar-slabs).
- **AMD GPUs.** The synthetic suite passed on the MI210. Of 60 trained-model cases, MACE-OFF23 small passed all 20. MP-0 and OMAT-0 medium each passed 13 of 20. See issue #202 for the investigation and the cases that also failed on CPU. Radeon coverage remains unqualified. [MI210 qualification investigation](https://github.com/SMTG-Bham/TurboMACE/issues/202)
- **Intel Gaudi2** (`device="hpu"`, float32, in development; [Gaudi2 guide](guide/gaudi.md)). Against the fp64 CPU engine: MACE-MP-0 medium 3-5 × 10⁻⁸ eV/atom and at most 1.3 × 10⁻⁶ eV/Å; MACE-MH-1, MACE-OFF23 small and MACE-OMOL-0 extra large at most 6 × 10⁻⁷ eV/atom and 4 × 10⁻⁶ eV/Å. An NVE run follows the CPU trajectory to 5 × 10⁻⁸ Å over 200 steps (MP-0) and 10⁻⁵ Å over 40 steps (MH-1). Results are bitwise repeatable within a process and across processes, with a warm or a cold recipe cache (#164). Every synthetic variant except attention is validated, plus these four trained checkpoints.

For repeated calls, use numerical tolerances where reductions can change summation order. For example, the CUDA D3 three-body force is reproducible to rounding, with reported differences up to 3 × 10⁻¹⁷ eV/Å.

CUDA fp32 and fp64 results vary in the last bits between runs by default: the backward pass adds some gradients with atomic operations, whose order varies, in cells that run in [tiles](guide/large-systems.md) too. In tiles of MACE-MPA-0 on 200,000 to 11 million atoms, forces differed by up to 1.7 × 10⁻⁶ eV/Å in fp32 and 1.1 × 10⁻¹⁴ eV/Å in fp64. Repeating a calculation, or an MD step, can then give forces that differ at the level of rounding, and long trajectories diverge from each other as any chaotic system does. Set `TM_DETERMINISTIC=1` before launching Python for runs that are identical bit for bit, at about 2 ms (fp32) or 3 ms (fp64) per call at 20,000 atoms. Calls in tiles take 15 to 60% longer with it. Model evaluations on CPU and on Metal are identical between runs by default.

SM80 graph replacement keeps the current geometry, neighbour list and
output addresses for the eager call. Capture records the same operations
for later use. A changed key still invalidates replay.

On SM80 cards other than a whole A100, which takes the
[split fp16 products](#split-fp16-linear-layers) there, eligible
single-species fp32 spline graphs with folded density scaling use three TF32
products per input pair in wide linear layers. Each operand is split into a
rounded high part and a rounded residual. The kernel sums the high product
and both cross products in fp32. This changes rounding.
The species embedding and exact readout keep their usual arithmetic.
Use `TM_LIN_TC=0` to disable the automatic choice.

Explicit tuning covers more models. The compensated TF32 linears (`TM_LIN_TC=1`) are 6-8% faster per call from 4,096 atoms on an A100, but their sums truncate. There, on MACE-MP-0 Si the energy error against fp64 rises about 2x and the stress error 8x; on MACE-MPA-0 BaTiO3 the energy error rises about 30x and the stress error 2.5x.

From 200 atoms in fp32 (at every size in fp64), CUDA evaluates the first interaction layer through the radial MLP's hidden layer, which sums in a different order. Some eligible fp32 graphs start earlier: from 128 atoms for one species or 180 for three on an A100 with 108 streaming multiprocessors, and from 64 atoms for two species at 80–128 edges per atom. See the [size and density limits](reference/configuration.md). On MACE-MP-0 and MACE-MPA-0 its largest fp32 errors against fp64 are within 1.2 times those with `TM_CONV_BASIS=0`, which turns the path off.

For trajectories and free energies, convergence also depends on the timestep, system
size, sampling and, for path integrals, the bead count. See [Molecular dynamics](guide/md.md),
[Path-integral molecular dynamics](guide/pimd.md) and the [qualification tests](https://github.com/SMTG-Bham/TurboMACE/tree/main/tests/qualification).

## CUDA reduction order and local calculations

For distributed runs, compare forces by global atom ID after rebalancing.
Staggered cuts preserve halo coverage but can change floating-point summation
order. Verify energy and stress as well as ownership after a restart.
For automatic cuts check both split orders and a return to shared planes.

With a fixed edge order, the serial buffered sender pass carries the running sum across receiver chunks when the destination starts at zero and no other gradient has contributed. The tested fp32 and fp64 calls reproduced the full-buffer bytes. Tiles, checkpoints, halos, recomputation, alternate kernels and other devices may use different reduction orders.

Check grouped displacements against individual displacements before and after the acoustic sum rule. Check local relaxation energies and mobile forces at rebuilds against full evaluations. Differences at rounding level are possible even when support is exact. No accuracy threshold is relaxed.

### CUDA device table reuse

The device builder recomputes the column scales and interval counts for the current element set. It carries unscaled sampled errors with retained rows and applies the new scale. Changes in cuBLAS batch dimensions can affect the last bits.

### CUDA quintic tables

Each interval fits the radial value and first derivative at both endpoints and the midpoint. The search samples interior fractions 0.1, 0.2, 0.8 and 0.9. The stored-error check includes coefficient rounding and the endpoints. As with cubic tables, the reported error is a sampled estimate.
