# Portable CUDA changes on moving structures for #929

Baskerville B200, 16 December 2026. The new default saves 17.50% on
native calls and 21.42% through ASE at the median against experimental
Symmetrix 0.3.1. Twelve cases reach 50%. All were already at target.
The principal gain is in short ASE calls. MPA-0 Si 32768 mixed still
takes 7.610 ms native against a 4.415 ms target.

## What changed

A fixed-cell ASE call can validate both lists in a single scan. At inner
list creation the maximum component shift between anchors must be below
`(outer skin − inner skin − roundoff allowance) / 4`. Each subsequent hit permits
less than a quarter of the inner skin per component. The triangle
inequality then gives the outer component bound. Species, atom count,
periodicity, cell, automatic width and determinism are checked each time.
A miss runs the ordinary outer validation. A device rebuild retains the
fixed cell condition and recomputes the position scale at its new anchor.

For pinned slots the host asks for the current stream address on every
call. It constructs a torch stream object only for staging. Job 1017478
observed 32 launches and 32 stream synchronisations in 32 warm fp32 ASE
calls per model on Si 512, without recapture. Disabling graph replay or
static IO added 11.5% or 9.7% on MP-0 Si 512 fp32 ASE in separate runs.
A second CUDA change projects the summed degree-three angular derivative
before the existing force and virial gather. The reduction order stays
fixed. There is no new hardware dispatch or approximation.

## Warm comparison

[All timings](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-portable-symmetrix-929.csv) come from array 1017476.
Native uses a resident graph and the public evaluator. ASE uses calculators.
Match precision and request energy, forces and stress or equivalent virial.
Each model sees Si 64, 512 and 4096, BaTiO₃ 20480, then Si 32768.
Use seeded uniform coordinate offsets within ±0.003 Å. Cycle through all
six orders of the default, optional packing and experimental MACEFoundation.
Take 30 warm-ups per round and 96 timed frames up to 4096 atoms or 32 above.
Report the median of round medians. Savings are 100 × (1 − ours / theirs).
The comparator is distinct from Symmetrix XL.

| Interface | Cases faster | Median saved | At least 50% | With angular packing, median |
| --- | ---: | ---: | ---: | ---: |
| Native | 30/30 | 17.50% | 6/30 | 17.73% |
| ASE | 30/30 | 21.42% | 6/30 | 22.04% |

The [paired runs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-portable-paired-929.csv) isolate the change against
3dd7ba79 on the same GPU, alternating process order over eight rounds
(jobs 1017479 and 1017480). ASE improved in 30/30 cases, median 1.89%.
Native improved in 23/30, median 0.20%. The largest slowdown was 0.55%.
MP-0 Si 512 fp32 ASE fell from 202.13 to 185.01 µs and mixed from
207.09 to 187.93 µs. The median of pairwise changes differs from the
change between two medians against an external comparator.

[Suite results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-portable-suite-929.csv) for job 1017497 passed all
eight comparisons in `bench.suite compare`. MPA-0 Si 512 fp64 ASE fell
from 497.76 to 477.86 µs, or 1.029 to 1.071 million atom-steps/s.
Worst regression was 1.40% on SrTiO₃ fp64 end-to-end. Maximum process
RSS was 3540.41 → 3536.65 MB. Peak Torch allocation was 14.24 MB for
both. Torch excludes native CUDA allocations. The suite used shared
nodes with `controlled=false`. Treat small differences as provisional.
Job 1017475 lacked the provenance record and was excluded. The rerun
used the original matching compiler record and reversed the order.

## Trajectories and accuracy

Jobs 1017507 and 1017509 used a seeded Langevin run with MPA-0 fp64,
1.5 fs steps, 2400 hot steps, a 2000-step cooling ramp and 300 steps at
300 K. Save 64 consecutive frames at each temperature. Compare both
builds on the same Al 500 and Si 512 frames with neighbour rebuilds.
Time the last two of three passes, including stalls. Across 24 comparisons
the median saving was 1.91%, with 23 wins. Peak force difference was
9.40 × 10⁻⁷ eV/Å or less.

[ASE against experimental Symmetrix on Si](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-portable-replay-929.csv)
uses the first 32 frames as warm-up and times the next 32 as one interval.
Alternate the calculator order for six rounds and use the median of means.
MP-0 hot Si saved 53.35% in fp32 and 53.45% in mixed. Quenched Si saved
44.79% and 45.54%. These 12 rows are separate from the main matrix.
Output differences in the replay table refer to the last frame.

In the original 60 paired cases energies agreed and the largest force
and stress differences were 1.02 × 10⁻⁶ eV/Å and 1.87 × 10⁻⁹ eV/Å³.
An additional 42 checks included alloy, strongly displaced structures
and 767–769 atoms. A highly distorted Si input reached 6.35 × 10⁻⁴
eV/Å between ordinary mixed runs. With deterministic reductions the
largest difference over the 42 cases was 9.10 × 10⁻¹³ eV/Å. Do not infer
bitwise equivalence under unordered reductions.

[Checkpoint checks](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-portable-oracle-929.csv) use mace-torch float64
on two frames each of Si 512, displaced 513 and 768 atom fragments,
BaTiO₃ 2560 and Si 4096. Jobs 1017493 and 1017494 recorded all frames
including failures. Energy per atom, force and stress limits were
5 × 10⁻¹⁰, 10⁻⁶ and 10⁻⁸ in fp64, and 5 × 10⁻⁷, 10⁻⁵ and 5 × 10⁻⁸
for the fp32 and mixed screen, in eV and Å units.

Both builds passed 48/60 default spline rows, failing on the same
frames. MP-0 fp64 energy differences reached 1.081 × 10⁻⁹ eV/atom
and two stress differences exceeded 10⁻⁸ eV/Å³. Both mixed BaTiO₃
frames exceeded the stress limit, peaking near 5.55 × 10⁻⁸ on the new
build. Exact radial evaluation removed these misses and failed 12
MPA-0 fp32 or mixed rows on both builds. The default stays unchanged.
Full numerical qualification remains open.

## Build identity

CUDA 13.3, driver 610.57.04. The default has angular packing off.
The optional arm sets `TM_PACK_ANGULAR=1` before loading. SHA-256 hashes
identify the exported programs and native extensions.

| File | SHA-256 |
| --- | --- |
| MP-0 medium | `da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2` |
| MPA-0 medium | `786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f` |
| Extension at 3dd7ba79 | `d01b84ed1cabb8043b3fdd17d16c8ea70e98d4870ea543432691c7c950999371` |
| New extension | `c729fd6e0f39ef74e66162cb2f535c4c65ebc61d12c1222180c9642cc3b1400e` |
