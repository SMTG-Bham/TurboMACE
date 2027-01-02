# Which POLAR terms change the stress in fp32?

For [#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119), the
local-electron energy accounts for most of the stress discrepancy in the
compressed H/O tests. In 104 of 105 failed predictions, its contribution
alone exceeded the same numerical limit. The earlier
[input study](polar-inputs-2026-12-26.md) shows that small changes in the
first embedding can reach this part of the model. These cases still need
fp64 for stress-sensitive calculations.

## Separate strain derivatives

The diagnostic varies only the inputs of the final energy operation. In
each precision it runs a separate backward pass for the scaled short-range
terms, the local-electron energy and the direct electrostatic energy.
All features and all charge updates remain in the graph. Atomic offsets
and shifts have zero strain derivative. Do not add the energies from
these runs, which repeat the offsets.

Use the [same 101 cells per model](polar-tables-2026-12-30.md) and
the original fp64 exports. The scale of **every** term is the larger of
one and the maximum absolute stress of the **full** fp64 reference on the
frame. The threshold on the full prediction remains 2e-5 eV/Å³.
The term comparisons use the same scale for diagnosis.

| Checkpoint | Failed full stress, first 37 / next 64 | Local-electron term over limit | Worst short-range change | Worst total change | Largest fp32 sum residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 0 / 0 | 0 | 6.68e-7 | 5.88e-7 | 5.27e-7 |
| M | 15 / 32 | 47 | 2.03e-6 | 5.98e-2 | 2.44e-6 |
| L | 18 / 40 | 57 | 1.36e-6 | 2.12e-1 | 4.81e-6 |

The direct electrostatic stress was zero in these tiny periodic boxes.
The result does not cover larger cells. A separate synthetic test includes
nonzero electrostatic stress. Across 303 predictions the native fp64 sum
reproduced the full PyTorch reference to 3.84e-10 or better on this scale.
The diagnostic fails if this residual exceeds 1e-8.

Separate backward calls change the order of fp32 operations. The last
column measures their sum against one native fp32 call. For L on
`nearby-0.001-seed-31`, the local-electron discrepancy was 1.91e-5
while the full discrepancy was 2.07e-5. This is the one failure that
would disappear if we judged only the largest individual term.

## Change the source of a single charge update

The normalized factor for atom i and each spin is fᵢ / Σf, except at
exact zero where the denominator is one. On eight selected cells per
model, measure the fp32 and fp64 input sums at the initial projection and
at each of the two subsequent updates. In an otherwise fp64 run add
`(sum32 - sum64) / N` to that source's two bias entries, then try the
opposite change in a separate run. This shifts each numerator as well as
the sum. No weights are fitted. Each shift needs the answers from that
frame and cannot be used to correct new predictions.

Below, take the component with the largest absolute discrepancy between
the two native stresses. All entries are signed changes from native fp64
in units of 1e-5 of the full stress scale. The columns for an update give
the positive and negative perturbation, in that order. The displaced
cell is `rattle-0.02-seed-2` and the numbered cells are displacements of it.

| Frame | Full fp32 | Initial projection | First update | Second update |
| --- | ---: | ---: | ---: | ---: |
| L, base | −2.666 | −0.007 / +0.007 | −2.418 / +2.418 | −0.005 / +0.005 |
| L, displaced | +70.48 | −5.75 / +5.75 | +274.95 / −278.20 | −55.88 / +55.87 |
| M, seed 103 | −5,983 | +1,383 / −1,366 | −6,167 / +6,527 | −5,889 / +6,267 |
| L, seed 111 | −21,207 | +615 / −617 | −25,450 / +23,022 | +5,092 / −4,994 |

The first update is sensitive even on the original cell. On L, seed 111,
one input sum at this stage is about −0.03830 and the fp32 change about
−0.000358. Later updates depend on the earlier ones. Adding the columns
would count some changes twice. A mixed-precision experiment needs to
check the inputs as well as the updates and the readout. The CPU already
sums the normalization factors in double precision.

## Reproduce

One thread on a shared AMD EPYC 9V74, GCC 14.2 Release, native OpenBLAS
build, exact radial weights. The [data store](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/a2bdc6db394cafe5b8e2e5a697884d95c349550e/bench/baselines/polar-channels-2026-12-30)
has the signed matrices, all two-sided probes, binary and model hashes,
and an offline checker. The bias probe disables arena sharing to retain
the intermediate values and checks the full fp32 stress against the
ordinary planned run before making any change.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m bench.polar_precision --model polar-L.tmace --split-stress --nearby --output L-nearby.json
python -m bench.polar_precision --model polar-L.tmace --split-stress --holdout --output L-holdout.json
```

Repeat for M and S. On this host both commands wrote the report and
returned status 1 for L and M because of the full fp32 failures.
