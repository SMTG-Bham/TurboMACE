# MPA-0 medium radial grids on B200 (#807)

The first-neighbour shell in silicon goes against the proposed explanation
for the MP-0 to MPA-0 slowdown. It uses fewer spline rows in MPA-0.
The outer two shells account for 39.1% of the active directed edges and
touch 153 rows in MPA-0 versus 21 in MP-0. In this experiment, letting the
last convolution choose its own grid reduced its total from 322 to 226
rows. The change saved time on large cells and cost time on small ones.
The default engine and exported models are unchanged.

## Reproduce the experiment

Use the original medium exports and run from the repository root.

```sh
python -m bench.spline_shells mp0_medium.tmace mpa0.tmace
python -m bench.split_radial mpa0.tmace mpa0-large.tmace
python -m pytest -q tests/bench/test_spline_shells.py tests/bench/test_split_radial.py
```

The [converter](../split_radial.py) requires a new output path. It copies the
op descriptions and keeps the same weight tensors. The first radial op
retains the first convolution and both density sums in 514 columns. The
second op owns the last convolution's 1,280 columns. Both still use the
standard adaptive spline search at the requested tolerance. The change
also affects column alignment, eligibility for density fusion and how
the two grids are built. Each op has its own table budget. Check total
memory and first-call cost before using the derived file for a long run.
Keep the original file for small or variable-size graphs. Only the medium
MPA-0 layout and the workloads below were evaluated.

The input file SHA-256 digests on Baskerville were
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`
for MP-0 and
`786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f`
for MPA-0.

## Which shells drive the row count?

CPU job 1012020 used the [reference executor diagnostic](../spline_shells.py)
in fp64. Its forward-mode derivatives are with respect to physical distance.
It sampled a 32-segment grid with powers of two from 4 to 4,096 intervals
per segment. Each trial used the column scales from 600 points, a 0.4 Å
lower bound, a 6 Å cutoff and the usual 1e−7 sampled tolerance on values
and 0.1 Å times derivatives. The last-convolution estimate keeps the
original column scales. For the Agnesi comparison, the physical knots stay
fixed within each trial and the polynomial uses the transformed coordinate.
The chain rule converts the derivative back to physical units.

| Ideal shell (Å) | Active edges | MP-0 | MPA-0 | MPA-0 in Agnesi coordinate | MPA-0 final convolution alone |
|---|---:|---:|---:|---:|---:|
| 2.3513 | 131,072 | 152 | 82 | 82 | 82 |
| 3.8396 | 393,216 | 26 | 42 | 45 | 42 |
| 4.5023 | 393,216 | 23 | 45 | 45 | 23 |
| 5.4300 | 196,608 | 11 | 81 | 81 | 42 |
| 5.9172 | 392,504 | 10 | 72 | 72 | 37 |
| Distinct rows over all active edges | 1,506,616 | 222 | 322 | 325 | 226 |
| Intervals in the whole grid | | 7,408 | 2,248 | 2,392 | 1,832 |

Si 32,768 used a conventional diamond cell at 5.43 Å repeated 16 times
on each axis. ASE rattle used 0.02 Å and seed 0. The first moving frame
added uniform displacements up to 0.003 Å per component with seed 29.
The 6.012 Å list contained 1,507,172 directed edges. Each shell uses the
distance before rattle. The row counts measure the data accessed in one
frame. No hardware cache counters were available.

## Paired calls

Baskerville jobs 1012024 and 1012035 used the CUDA 13.3 build of
`825ffee3` on separate B200s. Each process loaded the two models in
opposite order to the other job. They alternated timing order for six
pairs with 32 warm calls and 36–100 timed calls per block. The inputs
changed on every call with the same displacement bounds as above.
Both engines returned energy, forces and strain derivatives on the host.
BaTiO₃ 8,640 also used an ASE rattle of 0.08 Å with seed 9.

Median paired percentage time change is relative to the shared grid.
Negative values favour the split. The [individual measurements](b200-spline-pairs-2026-12-15.csv)
include both orders and the number of timed calls. Si 8,000 and Si 13,824
appeared only in job 1012035. All nodes were shared.

| System | fp32 | mixed | fp64 | Split wins across precisions |
|---|---:|---:|---:|---:|
| Si 512 | +4.18% | +4.27% | +1.49% | 0/36 |
| Si 4,096 | +0.52% | +0.27% | +0.04% | 6/36 |
| Si 8,000 | −0.30% | −0.17% | −0.52% | 16/18 |
| Si 13,824 | −0.41% | −0.22% | −0.63% | 18/18 |
| Si 32,768 | −0.50% | −0.93% | −1.01% | 36/36 |
| BaTiO₃ 20,480 | −0.56% | −0.61% | −1.12% | 36/36 |
| Displaced BaTiO₃ 8,640 | −0.23% | −0.22% | −1.05% | 36/36 |

The split won 108 of 108 pairs across the last three rows, but the
magnitude varied with run order and GPU. For example, mixed Si 32,768
saved 1.63% in the first job and 0.47% in the second. An unconditional
switch would regress Si 512 by more than 3% in fp32 and mixed.

## Kernel profile

Job 1012038 used CUPTI with 35 warm calls and 20 recorded calls per
process, in shared, split, split, shared order. The table gives mean
device time per call in µs for the forward and receiver convolution kernels.

| System | Precision | Forward shared | Forward split | Receiver shared | Receiver split |
|---|---|---:|---:|---:|---:|
| Si 32,768 | fp32 | 1,830.06 | 1,778.05 | 3,015.03 | 3,015.75 |
| Si 32,768 | mixed | 1,923.11 | 1,879.62 | 3,009.00 | 3,009.86 |
| Si 32,768 | fp64 | 3,619.22 | 3,534.64 | 6,477.11 | 6,475.97 |
| BaTiO₃ 20,480 | fp32 | 1,786.28 | 1,736.70 | 3,008.21 | 3,009.39 |
| BaTiO₃ 20,480 | mixed | 1,892.25 | 1,862.37 | 3,006.66 | 3,007.81 |
| BaTiO₃ 20,480 | fp64 | 3,649.56 | 3,530.10 | 6,460.69 | 6,459.86 |

Earlier explicit L1 and L2 prefetch experiments in job 1011998
increased median wall time by 1.65–4.16% in fp32 and 5.15–7.45% in
fp64. Those kernels remain outside the branch.

## Numerical checks

Job 1012038 compared both programs to the original CPU exact fp64 result
on eight structures, including compressed and displaced silicon and
displaced oxide. The two CPU exact programs had zero maximum absolute
difference in energy, forces and strain derivatives on those inputs.
Job 1012042 compared three moving frames each of Si 13,824, Si 32,768,
BaTiO₃ 20,480 and displaced BaTiO₃ 8,640 to CUDA exact fp64.

All 36 checks per program passed. Maximum absolute errors of the split
program over both sets are below. Stress uses the strain derivative divided
by volume. Spline results change and sampled float32 storage warnings remain.

| Precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| fp32 | 1.18e−7 | 5.19e−6 | 4.90e−8 |
| mixed | 2.36e−7 | 6.22e−6 | 1.43e−7 |
| fp64 | 6.89e−10 | 8.41e−7 | 1.16e−9 |

The mixed limits were 1e−6 eV/atom, 2e−5 eV/Å and 2e−5 eV/Å³.
The fp32 and fp64 spline checks used the [suite limits](../README.md).
The A100 has not been tested with the derived model.

## Native comparison with Symmetrix

Baskerville job 1012037 used one B200 for MP-0, original MPA-0 and
the split export, then ran the three in reverse order. Each process
compared its model with the corresponding Symmetrix 0.3.1
`MACEFoundation` public evaluator. Both used a 0.012 Å skin, positions
changing every call and energy, force and virial outputs. Each of four
alternating rounds used 30 warm and 40 timed calls. Times are means of
the two process medians in µs. The Symmetrix column uses the two runs
paired with the split MPA-0 program. The [process results](b200-spline-native-2026-12-15.csv)
include the other comparisons, output differences, throughput, peak host
RSS and device memory snapshots with both engines loaded.

| System | Precision | MP-0 | MPA-0 shared | MPA-0 split | Symmetrix MPA-0 | Split vs Symmetrix |
|---|---|---:|---:|---:|---:|---:|
| Si 32,768 | fp32 | 8,940.70 | 9,156.67 | 9,104.37 | 9,905.78 | -8.09% |
| Si 32,768 | mixed | 7,634.24 | 7,828.62 | 7,782.66 | 8,784.44 | -11.40% |
| Si 32,768 | fp64 | 15,729.32 | 16,189.42 | 16,052.57 | 17,495.17 | -8.25% |
| BaTiO₃ 20,480 | fp32 | 8,137.18 | 8,311.98 | 8,272.83 | 9,341.05 | -11.44% |
| BaTiO₃ 20,480 | mixed | 7,229.28 | 7,381.31 | 7,357.72 | 8,245.81 | -10.77% |
| BaTiO₃ 20,480 | fp64 | 14,727.90 | 15,115.32 | 14,974.14 | 16,473.29 | -9.10% |

The split program took less time than the original MPA-0 in both orders
for all six cases. Every TurboMACE process median was lower than its
Symmetrix counterpart. The remaining MP-0 to MPA-0 cost is visible even
after splitting. Process comparisons include clock and load variation.
The paired measurements above are the better estimate of the change
from the model conversion.

On Si 32,768 fp64 the incremental cost over MP-0 fell from 460.1 to
323.3 µs. For BaTiO₃ 20,480 fp64 it fell from 387.4 to 246.2 µs.
The corresponding Symmetrix differences in the split comparisons were
−5.8 and +37.2 µs. Peak process RSS was 2,323.3 MiB. The largest device
snapshot was 11,753 MiB. The A100 model-to-model gap in the
[original comparison](cuda-single-call-2026-12-15.md) remains open.
