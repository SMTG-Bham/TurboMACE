# Filter dense centred lists with endpoint bounds

19 December 2026. Existing CUDA fp32 spline exports, automatic native
`compute([atoms])` with forces and stress. Use the [motion gate](cuda-auto-motion.md#reproduce-the-motion-gate)
with 1,000-atom MgO, seed 13, 64 warm-up calls and nine samples of 32.
Run `python -m bench.suite compare base.json trial.json` on each GPU
and export with separate build records. The reference is the same
binary and Python package as the [early basis](cuda-early.md) trial,
committed as `da39846d0f54501c333b0631ef615964d8234467`.
Recompile the binding and link to the same CUDA library. The two
candidate files have SHA-256 hashes

- `cpp/bindings/module.cpp` `18d4d1b219d6022f643910bcd1e7419e502daf9079efbd2a537e3188d73b72bb`
- `python/turbomace/_auto_skin.py` `7386c7ade017500ffc59194be2e4ebe4db70bb20b92061c9519fdb1f7b203067`

## Decision

The fast periodic trajectory retained 94,566 of 122,000 edges after
recentering. The jump trajectory retained all 122,000. The second
trajectory has larger observed ranges. The Si-512 and sheared controls
also kept their lists. The [full measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-compact.csv) include
CUDA events, separate `TM_PROFILE=1` timings without graph replay,
224-call means including setup and peak process RSS before CPU validation.
Device snapshots measure total device use at the end of timing.
They do not give the peak GPU allocation.

| GPU | Export | Case | ms | Atom-steps/s | Peak RSS MiB | Time change |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | jump | 8.8371 → 8.8843 | 113159 → 112559 | 4448 → 4457 | 0.53% |
| RTX 3060 | MPA-0 | fast | 7.9849 → 7.7567 | 125237 → 128921 | 4457 → 4458 | -2.86% |
| RTX 3060 | OMAT-0 | jump | 8.2046 → 8.1822 | 121882 → 122217 | 4473 → 4479 | -0.27% |
| RTX 3060 | OMAT-0 | fast | 7.3603 → 7.2141 | 135863 → 138618 | 4475 → 4478 | -1.99% |
| A100 | MPA-0 | jump | 1.6009 → 1.5965 | 624649 → 626351 | 1040 → 1040 | -0.27% |
| A100 | MPA-0 | fast | 1.5947 → 1.5559 | 627089 → 642714 | 1041 → 1040 | -2.43% |
| A100 | OMAT-0 | jump | 1.5896 → 1.6031 | 629087 → 623802 | 1064 → 1065 | 0.85% |
| A100 | OMAT-0 | fast | 1.5704 → 1.5688 | 636770 → 637413 | 1058 → 1062 | -0.10% |
| B200 | MPA-0 | jump | 0.6803 → 0.6803 | 1469893 → 1469893 | 987 → 987 | 0.00% |
| B200 | MPA-0 | fast | 0.6745 → 0.6377 | 1482678 → 1568222 | 989 → 991 | -5.45% |
| B200 | OMAT-0 | jump | 0.6690 → 0.6695 | 1494680 → 1493723 | 989 → 987 | 0.06% |
| B200 | OMAT-0 | fast | 0.6682 → 0.6362 | 1496559 → 1571807 | 990 → 990 | -4.79% |

All 12 comparisons passed. Runs rtx-compact, BlueBEAR 65147495 and
Baskerville 1023954. The fast trajectory improved in all six gates,
although A100 OMAT-0 was effectively flat. Across both models, the
224-call means including setup improved by 1.3–2.3% on RTX, 0.7–1.9%
on A100 and 1.7–2.0% on B200. Jump varied within 0.9% either way.
The MPA-0 fast profile showed forward convolution falling from
2.378 to 2.251 ms on RTX, 0.442 to 0.426 ms on A100 and 0.188 to
0.172 ms on B200. The largest trial gate errors were 1.11e-7 eV/atom,
2.34e-6 eV/Å and 6.90e-9 eV/Å³.

## Correctness and cost

Start at the existing centred search on hit 32. For eligible fixed
orthorhombic cells, take half each observed box diagonal plus 0.006 Å.
A mean below 0.15 Å selects a single host filtering pass. Preserve the
order of the surviving edge rows, including their periodic images.
Omit an edge only if its reference distance exceeds the cutoff plus
both radii and an additional 1e-6 Å for rounding. Keep the original
half-skin check. A later radius violation or cell change prevents reuse.

[Verlet.prunePair](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) proves the bound in exact
arithmetic given the displacement inequality. The reference positions
and distances are rounded and the filtered graph can change floating-point
reduction order. The cutoff, spline fitting and validation are unchanged.
Check `test_portable_prune` and `test_portable_centre` in
`tests/backends/cuda/test_cuda_auto_compute.py`. All ten focused
cases passed on each GPU. Cycle errors use all 32 frames against fresh
CUDA searches. Gate errors use the CPU exact radial engine.

## Rejected device filter

The [earlier trial](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-prune.csv) used torch GPU operations on top of
`df16730addcca22946c531e2ca357aba4566ec14`, with only
`python/turbomace/_auto_skin.py` changed to SHA-256
`bd26ad56791a7ce8c4656028f9c3c52bd7bb3cf5e9f3b6569c8d93bd8ea155ac`.
Runs rtx-prune, 65147109 and 1023953. A100 OMAT-0 fast slowed 4.09%.
The B200 MPA-0 mean including setup rose from 0.722 to 1.261 ms over
224 calls even though the steady-state gate improved 2.54%. The native
filter avoids the expensive first use of those device operations.
