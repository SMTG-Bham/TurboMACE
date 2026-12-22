# Larger periodic motifs on B200 (#877)

The extended basis search reduced warm wall time in all 24 newly
eligible static cases. The median speedup was 5.66× over 46dd32f9
and 6.15× over the experimental Symmetrix 0.3.1 CUDA calculator.
A single independent motion breaks
the complete repeat. The algorithm checks a previously failing site
early, then checks every site before accepting any repeat.

## Warm calls on static inputs

| Structure | Atoms | Previous ms | Candidate ms | Symmetrix ms | vs previous | vs Symmetrix |
|---|---:|---:|---:|---:|---:|---:|
| Open slab | 4,608 | 1.386 | 0.432 | 1.537 | 3.396× | 3.768× |
| Repeated vacancy | 18,368 | 5.330 | 0.517 | 5.706 | 10.650× | 11.400× |
| Si/O substitutions | 17,280 | 4.861 | 0.680 | 5.676 | 7.151× | 8.351× |
| Eight copies with vacancy | 8,184 | 2.744 | 0.923 | 2.678 | 2.992× | 3.109× |
| One displaced site | 17,280 | 4.862 | 4.883 | 5.677 | 0.996× | 1.107× |
| Independent displacements | 4,096 | 1.279 | 1.278 | 1.443 | 1.000× | 1.079× |

[Measurements for all 36 static cases](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-general-877.csv).
The worst slowdown on the two controls was 0.48%.
The previous code ran unchanged in the same interpreter by importing
the original Python recognition module alongside the candidate.
Both used the same CUDA binaries, neighbour policy and model.

## Changing inputs

| Structure | Atoms | Previous ms | Candidate ms | Symmetrix ms | vs previous | vs Symmetrix |
|---|---:|---:|---:|---:|---:|---:|
| One moving atom | 17,280 | 4.912 | 4.966 | 5.699 | 0.995× | 1.100× |
| Homogeneous strain | 17,280 | 5.049 | 0.896 | 88.166 | 5.714× | 98.070× |
| Motion shared by copies | 17,280 | 4.883 | 0.947 | 5.692 | 5.155× | 6.010× |

[Measurements for all 18 moving cases](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-general-877-motion.csv).
Changing the simulation cell is particularly costly for the Symmetrix
evaluator in this test. That ratio applies to these changing-cell calls
only. Moving an individual atom requires the full calculation. Its worst
paired slowdown was 2.11%.
An earlier version deferred the failing-site probe until after the
full input check, costing up to 4.06% on this control. The final
version checks the last mismatching index first. Passing that probe
alone can never enable reduction.

## Measurement protocol

Baskerville B200, 16 December 2026. Jobs 1015679–1015684 (static)
and 1015685–1015690 (moving) ran on shared nodes. MP-0 medium and
MPA-0 each ran in fp32, mixed and fp64. Each job used a single GPU.
Times cover synchronised host-returning energy, forces and stress calls
using ordinary TurboMACE compute on ASE structures and the public
`symmetrix.experimental.MACEFoundation` evaluator on the corresponding host arrays.
Each implementation manages its own neighbours. No model loading is
timed. The first call may include compilation or initialise shared
resources. Its time appears separately in the CSV.

Use six blocks in previous, candidate, Symmetrix, Symmetrix, candidate,
previous order. Clear TurboMACE geometry plans between blocks.
Discard the first 30 frames per block. Average each pair of block
medians over the next 40 frames. Aggregate the six per-case timings
and paired speedup ratios by median. The CSVs include atom-steps/s,
process peak RSS and peak PyTorch allocations. Across these processes
the highest RSS was 1,524,584,448 bytes and
peak PyTorch allocation was 36,861,952 bytes.
The latter omits native CUDA allocations.

Use conventional eight-atom diamond Si with a 5.43 Å lattice. The slab
has 3 × 3 × 4 conventional cells, 4.5 Å vacuum on each side along
open z, repeated 4 × 4 × 1. The vacancy removes site 15 from a
4 × 3 × 3 basis, repeated 4 × 4 × 4. For the 640-site basis,
replace sites 1, 4, 13 and 21 of a 4 × 4 × 5 basis by oxygen and use
ASE rattle with standard deviation 0.01 Å and seed 3. Repeat 3 × 3 × 3.
The cell division differs by one ulp on z. Each recovered axis must
reproduce the cell and every site exactly. For the 1,023-site basis,
subtract 14 Å from z in a 4 × 4 × 8 cell, remove site 64 and repeat
2 × 2 × 2. Static controls move the last Si/O site by 0.00001 Å in x
or rattle an 8 × 8 × 8 Si cell by 0.02 Å with seed 42.

For moving frame i from 0 to 69, use the Si/O structure. Either advance
site 5,767 by 0.0003 i Å along y, scale the cell and all positions by
1 + 0.003 sin(i / 8), or advance basis site 7 by 0.0003 i Å along y
before repeating the cell.

## Accuracy and additional checks

The reference was a full TurboMACE calculation with TM_CRYSTAL_AUTO=0
and skin=0. Check frames 0 and 69 on static inputs and frames 0, 2, 42
and 69 on moving inputs. Across static checks the maximum absolute
differences were 4.7e-07 eV/atom,
1.31e-06 eV/Å and 2.82e-08 eV/Å³.
Across moving checks the maximum over those three absolute errors
in their respective units was 1.77e-06. All stayed below
1e-10 for fp64 and 2e-5 for fp32 and mixed. These compare numerical
paths of the same potential. They do not establish physical accuracy.

Job 1015677 passed 135 recognition and CUDA tests. In a separate
TM_PROFILE=1 run (1015678), MPA-0 mixed on the Si/O structure took
about 1.03 ms in forward convolution and 1.83 ms in reverse convolution
after warmup on the full cell. The reduced basis took 0.078 and
0.105 ms respectively.

All [12 end-to-end performance comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-general-877-suite.csv)
passed on the same GPU per paired run (jobs 1015675 and 1015676).
The greatest warm slowdown was 0.61%.
The repository suite supports fp32 and fp64 for these checks. Mixed
precision was measured separately in the static and moving matrices.
