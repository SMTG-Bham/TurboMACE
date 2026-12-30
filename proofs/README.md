# Checking symmetric contraction compaction

Each sparse term names an output component, a monomial row and a weight
slice. The term's position selects its coefficient. The exporter keeps the
rows used by the retained terms, including intermediate monomials needed
to evaluate longer products. It packs each table in its original order.

[Symcon.check_sound](Symcon.lean) proves that if the checker accepts a pair
of term streams, applying the compact stream to the selected rows gives the
same result as applying the original stream to the original rows. The proof
uses induction over the stream. It permits arbitrary table contents, initial
accumulators and deterministic per-term operations. For example, a step can
multiply the coefficient, weight and monomial and add to the output component.
No reassociation of floating-point operations is needed.

## Run the check

Use Lean 4.24.0 with its standard distribution. The optional certificate
generator requires NumPy and safetensors. Run from the repository root with
a trusted export made **before** compaction. A newly compacted file exercises
the identity mapping. Pick an unused output filename.

```sh
lean proofs/Symcon.lean
python proofs/certify_symcon.py original.tmace symcon.json
lean --run proofs/Symcon.lean symcon.json
```

The first command checks the theorem and positive and negative examples.
The Python script runs the checkout's compaction function on every block.
It verifies byte-for-byte table selection and parent availability, then
writes the original and remapped term indices and the two selectors.
The final command checks those indices against the selectors. A wrong
output, missing term or wrong lookup fails the check.

## Scope

This checks one transformation after the exporter's existing coefficient
filter. The proof assumes the original indices are valid, the two tables
are selected as specified and both evaluations use the same coefficient
sequence and step. It does not verify Python, file parsing, monomial
construction, backend scheduling or the handwritten derivatives. The JSON
describes indices only and does not authenticate a model file.

Run the numerical checks in a TurboMACE development environment.

```sh
python -m pytest -q tests/export/test_symcon_compaction.py
python -m pytest -q tests/qualification/test_q1_parity.py -k test_cpu_against_mace
```

## Checking equal and sign-reversed columns

Use a trusted ordinary export from before optional column merging. Choose
the same mode as the intended export. Both checks use Lean 4.24.0.

```sh
python proofs/certify_merge.py model.tmace exact.json --mode exact
python proofs/certify_merge.py model.tmace fp64.json --mode fp64
lean --run proofs/Merge.lean exact.json fp64.json
python -m pytest -q tests/export/test_symcon_merge.py
```

The generator runs the merge on each block and replays every accepted weight
addition or subtraction with Python fractions. It checks the new weights,
retained coefficient stream and indices. The certificate contains the two
sparse coupling columns and sign for each accepted step. A count of zero
means the file supplied no examples in that mode.

[Merge.merge_sound](Merge.lean) checks equality of the complete columns up
to sign, including output and monomial indices. The generator writes each
block's binary64 coefficients as integers at a common power-of-two scale.
The theorem works on integers, allowing independent scales for features
and weights. For any element and channel, write the representative column
evaluated at the input as `P`. Then `P a + (±P) b = P (a ± b)`. This holds
for each output component by selecting that component in the feature function.
For several duplicates, apply the identity once per update to the representative.

`Merge.merge_error` shows that storing `s` instead contributes exactly
`P (s - (a ± b))` to the discrepancy at that step in exact arithmetic.
In `exact` mode the exporter requires zero addition residual under ordinary
round-to-nearest binary64 arithmetic. In `fp64` mode the residual can be
nonzero. Both modes skip nonfinite sums and conservatively exclude nonzero
weight operands smaller than 2⁻⁹⁷⁰ in magnitude. The theorem covers the
algebraic step. It assumes valid input tables and does not verify the
generator, NumPy arithmetic, model evaluation order or backend derivatives.

## Identity angular paths

Run `lean proofs/DirectHarmonic.lean` with Lean 4.24.0. Under the stated
identity laws, one unit term per component returns the harmonic itself.
The reverse map adds the gradient to the corresponding component of
the existing row. This assumes indices in component order. The CPU tests
cover scaled, repeated and permuted terms separately.

## Two-element convolution

Run `lean proofs/RadialBasis.lean` with Lean 4.24.0. `binary` partitions
the neighbours with a Boolean species label and applies `factor` to
each sum. `binaryTangent` proves the corresponding product rule with
fixed species, including when one species has no neighbours. This
assumes the sender mask selects the matching group of hidden channels.
The proof concerns exact arithmetic.

## Single-element convolution

Run `lean proofs/RadialBasis.lean` with Lean 4.24.0. The file has no
external dependencies. For a constant sender and one angular component,
`aggregate` moves the radial projection outside the sum over edges.
`factor` composes this projection with one output column of the message
map. `factorTangent` proves the product-rule expressions agree for
arbitrary perturbations of the angular and radial inputs with fixed weights.
This covers the contribution of positions and cell strain to the first
message. The arithmetic laws are explicit and hold for real numbers. The
proof assumes the correct weights and angular coefficients. The export
tests check element selection, graph rewrites and numerical derivatives
separately. Floating-point and interpolation errors remain empirical.

## Checking the CUDA angular receiver

Run `lean proofs/AngularReceiver.lean`. For one channel on one edge,
`diagonalDifferential` checks the product rule against the radial,
sender and angular gradients of the scalar coupling. `shared` checks
combining the three coefficients of the same vector in paths 1, 4 and 7.
`joint` checks one row of the weighted matrix applied to the sender
in paths 6, 7 and 9. Signs and multiplicities are part of its scalar inputs.

These are exact algebraic identities. The proof assumes the input
couplings and Cartesian tensors. CUDA tests check path selection,
floating-point accuracy and graph replay separately.

Run `lean proofs/ReceiverRadial.lean` for the radial sum. `channel`
allows arbitrary other terms between scalar paths. `vectorStep`
accumulates a vector coefficient before taking its dot product with
the sender. `jointStep` separately accumulates the coefficient of the
shared projection in paths 1, 4 and 7. These identities hold over
rationals. See the [measurements](../bench/baselines/cuda-receiver-radial.md)
for fp32 effects.

## Checking dense CUDA scheduling

Run `lean proofs/ReceiverLoads.lean` to check how four-wide loads cover
each 16-component row of the SM80 joint receiver, including partial
stages. The offset alignment assumes aligned base pointers. Check
dispatch and numerical parity with `tests/backends/cuda/test_cuda_sm80_joint.py`.

Run `lean proofs/DenseSchedule.lean` to check the 128-channel paired
indexing, the four-warp slab mapping and the interleaving of eight edge
walks into four. The sum identity assumes exact ring arithmetic. Use
`tests/backends/cuda/test_cuda_dense_schedule.py` for dispatch and
replay checks and the [MgO measurements](../bench/baselines/cuda-dense-schedule.md)
for floating-point differences.

## Checking factored moment products

Use two trusted programs from the same export, differing only in
`--factor-symcon`. Choose an unused certificate filename.

```sh
python proofs/certify_moments.py original.tmace factored.tmace moments.json
lean --run proofs/Moments.lean moments.json
```

The generator compares metadata, unchanged tensors (including coefficients
and weights), parent availability and sparse row lookups. It expands the
two term streams using their respective monomial tables. The Lean checker
verifies a permutation of factors for every term with identical output and
weight indices. Multiplicities matter, so `a*b*b` cannot become `a*a*b`.

[Moments.check_sound](Moments.lean) proves equality for any deterministic
accumulation over this stream when multiplication is associative and
commutative. Choose polynomial multiplication to get equality of formal
polynomials. The proof assumes correct extraction of the term streams and
does not model backend scheduling, floating-point error or gradient code.

## Exact radial columns

Run `lean proofs/RadialPrefix.lean` with Lean 4.24.0.
`projectPrefix` shows that projecting only the first columns produces
the corresponding prefix of the full values and distance derivatives.
`channel` proves this preserves every in-bounds instruction read,
including reads into earlier groups. The proof assumes independent
columns and the same ordered dot product. The loader checks the consumer
ranges and final layer, and the [GPU tests](../tests/backends/cuda/test_zero_projection.py)
check numerical agreement when the matrix shape changes.

`packedCoefficient` checks the address arithmetic for CUDA cubic rows.
Every coefficient read in the first 768 columns of a 776-column row lies
inside the copied region and maps back to the same coefficient in a
1,792-column row. It assumes a successful pitched copy.

## CUDA convolution algebra

Run `lean proofs/EdgePullback.lean` with Lean 4.24.0. For a fixed edge,
`foldLow` proves that the radial and first-harmonic gradients of a
second interaction can be added before the first interaction's projection.
The other harmonics contribute an arbitrary direction gradient.
`owner` recovers the sender species, split and edge offset from the
warp and scan indices. It assumes a single species label per sender.
The CUDA guards check for a shared radial input and exclude other gradient
writers. See the [measurements](../bench/baselines/cuda-edge-pullback.md)
for rounding and timing.

Run `lean proofs/Convolution.lean` with Lean 4.24.0. The file checks
the following identities used in the CUDA experiments.

- `harmonicEuler` recovers three times a weighted cubic harmonic from
  its three partial derivatives. The coefficients include the harmonic
  normalization. `contractedTrace` and `jointTrace` use zero trace to
  reconstruct one diagonal entry of the angular derivative.
- `sharedHorner` checks the cubic value and derivative together.
  `cachedRadial` also checks interval reuse, including missing edges,
  under the assumption that the lookup key is unchanged.
- `tileBounds` bounds the index in a 16-harmonic, 64-channel tile.
  `localTile` preserves the result for any multiply-add operation if
  the two memory layouts give the same values in the same order.

The exact polynomial results leave floating-point rounding, CUDA
dispatch, synchronization and the lookup key checks to implementation
tests. See the [measurements](../bench/baselines/cuda-convolution-trials.md)
for the timing and accuracy limits of these experiments.

## Compact basis spline records

Run `lean proofs/BasisLocation.lean`. This extends the lookup check in
`Convolution.lean` to an integer sentinel for excluded edges and a
compact fp32 coefficient table. `gather` uses the original edge index,
`stage` preserves species filtering in edge order and `address` checks
the four-coefficient row offset using the compact pitch. `derivative`
checks the cubic slope scaled by inverse spacing over the rationals.
Current geometry, provider identity and device rounding still need
separate checks. See the [CUDA trials](../bench/baselines/cuda-basis-location.md).

## Reusing a neighbour list

Run `lean proofs/Verlet.lean`. For each omitted image pair the reverse
triangle inequality bounds contraction by the sum of both endpoint
motions. Given that bound, `Verlet.omitted` proves the pair remains
outside the cutoff when each motion is below half the skin.
`Verlet.strained` allows a cell deformation whose fractional contraction
is bounded by ε ≤ 1. The sum of the two residual motions plus ε times
the list radius must be less than the skin. Both proofs use exact
rational distances. The implementation checks all atoms and applies
floating-point margins separately.

For a fixed cell, `Verlet.prunePair` shows that an omitted pair stays
outside the cutoff when each endpoint obeys its individual bound.
The runtime also checks the original list's half-skin criterion.

`Verlet.midpoint` checks the minimum covering radius in one coordinate
of a box. `Verlet.relative` recovers the current separation from an
arbitrary reference and the two endpoint movements. These exact
identities make no prediction about later frames. The runtime checks
the current positions against the rounded centre before use.

`Verlet.centered` checks that removal of a common translation
preserves relative motion. `Verlet.twoLargest` takes the bounds on two
distinct endpoints as hypotheses. Their sum can fit inside the skin
even when the larger exceeds half of it. The implementation still
has to find those bounds and account for floating-point error.

`Verlet.currentCell` checks one Cartesian component of a periodic
shift for any edge ordering and current cell. `Verlet.endpoints`
checks that identical per-atom labels give identical endpoint labels
on a newly built list. The implementation must still verify the
labels, device, graph version and buffer identities. Compare forces
and stress on sheared and wrapped frames against a fresh search.

## Portable CUDA spline trials

Run `lean proofs/PortableSpline.lean`. The four checks cover reuse of
coefficients across edges, scalar input sharing, preserving the order of
fixed-width linear terms and a conservative strain budget. The first
check assumes a single table and channel with cutoff filtering already
complete. See the [measured trials](../bench/baselines/cuda-portable-screen.md)
for the limits of each simplification.

## B-spline radial tables

Run `lean proofs/BSpline.lean` with Lean 4.24.0. `value_split` and `slope_direct`
prove that the fp32 rows (one coefficient and five differences) and the fp64 rows
(six coefficients) give the same value and slope. `slope_cell` shows that this
slope is the derivative of the value, and `knot` that neighbouring intervals agree
in the value and four derivatives for any coefficients. `stored` applies this to a
column of the table. The definitions use the kernels' polynomials in exact
arithmetic. Rounding, the fit of the coefficients and the choice of the grid are
measured, see [accuracy](../docs/accuracy.md#b-spline-tables).

## Placing node arrays

Run `lean proofs/ArenaPlacement.lean` with Lean 4.24.0. `place_valid` proves that
first fit (`place_in_order` in [arena_plan.hpp](../cpp/src/arena_plan.hpp)) never lets
two arrays overlap that are alive at the same time, whichever order it places them
in. So the planner can try several orders and keep the smallest. `peak_le` proves
that no valid placement is smaller than the arrays alive at one time, which is where
the search stops. Sizes include their padding. The proof assumes correct lifetimes,
which the [memory tests](../tests/backends/cuda/test_cuda_memory.py) check.

## Leaving out tiny weights

Run `lean proofs/TinyWeights.lean` with Lean 4.24.0. In the last layer of MACE-MP-0 the
weights of all angular components are below 1e-96, and the loader leaves these
components out ([_zero_projection.py](../python/turbomace/_zero_projection.py)).
`dot_within` bounds a component by its largest weight. `energy` proves that all terms
left out of a scalar change it by at most `e * e` times what they could give with weights
of one, if no weight is above `e` and every such term has two of the components.
`forces` proves the same for the derivative along any change of the positions or the
cell. The loader allows `e = 2⁻¹⁵⁰`, whose square is below 1e-90, and checks both conditions.
For fp64 on the CPU the loader also sets all other weights of at most `e` to zero.
`flushed_within` proves that a component changes by at most `e` times what weights of
one could give, whatever the size of the other weights.
These bounds are in exact arithmetic and depend on the size of the other factors.

`prod_scaled` and `tangent_scaled` show why the scale of a message counts
once per factor, including repeated indices. In a degree-`k` monomial,
scaling every message and its derivative by a constant `s` multiplies the
value and its directional derivative by `s^k`. By `compensate`, changing
the coefficient from `w` to any `c` with `c * s^k = w` preserves both.
For example, a coefficient of 2⁻¹⁶⁵ rounds to zero in fp32. Multiplying
it by 2⁵⁵ once gives less than 2⁻⁵³, but in a cubic term the same factor
occurs three times and the product is one. The example in the proof
checks these inequalities in Lean's kernel.

The [CPU tests](../tests/backends/cpu/test_cpu_zero_projection.py) check bitwise
agreement on examples, including models that must fall back to the full calculation.
The fp64 loader's scale check cannot bound every intermediate value or exclude
cancellation. Use `TM_ZERO_PROJECTION=0` for an unmodified reference.
