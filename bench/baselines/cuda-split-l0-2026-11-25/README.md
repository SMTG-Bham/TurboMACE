# fp64 conv receiver: one channel per thread only for convs with l >= 1 inputs (#501 follow-up)

#501's conv measurements found the automatic fp64 conv rule (`TM_CONV_SPLIT` unset) 6-8% slower than
`TM_CONV_SPLIT=0` on two L0 small models (MACE-MP-0a and MP-0b small, 128x0e) while 10-11% faster on MP-0 medium.
This set finds which part of the rule costs time on the small models and measures the per-conv rule that replaced it.

- **Hardware:** one A100-SXM4-80GB, BlueBEAR, 25 November 2026; jobs 62931954 and 62935243.
- **Code:** main `7870f036` (`dissect`) and the branch `cuda-split-l0` (`ab`: the new rule against
  `TM_RECV_NARROW_L0=1`, the rule before it, in one build).
- **Models:** MACE-MP-0a small (2023-12-10, 128x0e, L0), MP-0b small (agnesi, 128x0e, L0), MP-0 medium (128x0e+128x1o),
  MACE-OMAT-0 medium, MACE-MPA-0 medium; fp64, spline radial functions.
- **Script:** `tcall.py` (from `cuda-kernels-501-2026-11-24`): `compute()` on rattled SrTiO3 of >= N atoms with forces
  and stress, a new neighbour list every call (positions jittered), 2 warm-up and 7 timed calls, the median; job
  scripts `split-dissect.slurm` and `split-ab.slurm` (paths replaced by `<...>`). Variants alternate in every round
  and their order reverses each round. Records: `dissect-62931954.jsonl`, `ab-62935243.jsonl` (`tag` =
  model-atoms-precision-variant-round, `med_s`, energy `e` and force abs-sum `fabs`).

## 1. Which part costs time (`dissect`, main, ms per call, median of two rounds)

The automatic fp64 rule does two things: the receiver pass with one channel per thread where it would use two
(`recv2` undoes it: `TM_RECV_CPT=2`), and the sender pass split from 4096 rows (`nosend` undoes it:
`TM_CONV_SPLIT_MIN=1e12`). `off` is `TM_CONV_SPLIT=0` (neither).

| Model | Atoms | auto | off | recv2 | nosend |
|---|---|---|---|---|---|
| MP-0a small | 10240 | 24.47 | 24.64 (+0.7%) | 23.97 (-2.1%) | 25.32 (+3.5%) |
| MP-0a small | 102400 | 205.71 | 190.53 (-7.4%) | 190.22 (-7.5%) | 205.82 (+0.1%) |
| MP-0b small | 10240 | 27.18 | 26.75 (-1.6%) | 24.90 (-8.4%) | 27.42 (+0.9%) |
| MP-0b small | 102400 | 223.29 | 207.18 (-7.2%) | 207.20 (-7.2%) | 223.06 (-0.1%) |
| MP-0 medium | 10240 | 43.57 | 49.10 (+12.7%) | 47.98 (+10.1%) | 43.30 (-0.6%) |
| MP-0 medium | 102400 | 387.44 | 432.97 (+11.8%) | 432.94 (+11.7%) | 387.18 (-0.1%) |

The sender split is neutral on all three. The one-channel receiver is the whole cost on the small models and the whole
gain on the medium one. It was introduced for register pressure (OMAT-0 medium layer 2: 255 registers and spills with
two channels), which comes from the l >= 1 input components; a conv on scalar features has none of it.

## 2. The per-conv rule (`ab`, branch, ms per call, median of two rounds [rounds])

New rule: one receiver channel per thread only for a conv whose input irreps have an l >= 1 block. Medium models'
first layer (input: the scalar embedding) now takes two; their l = 1 layer keeps one.

| Model | Atoms | earlier rule | new rule | change |
|---|---|---|---|---|
| MP-0a small | 10240 | 24.64 [25.7 23.6] | 22.37 [22.7 22.1] | -9.2% |
| MP-0a small | 102400 | 203.45 | 188.82 | -7.2% |
| MP-0b small | 10240 | 26.36 | 24.86 | -5.7% |
| MP-0b small | 102400 | 221.00 | 205.01 | -7.2% |
| MP-0 medium | 10240 | 42.35 | 41.45 | -2.1% |
| MP-0 medium | 102400 | 385.29 | 371.58 | -3.6% |
| OMAT-0 medium | 10240 | 46.14 | 44.75 | -3.0% |
| OMAT-0 medium | 102400 | 416.09 | 401.75 | -3.4% |
| MPA-0 medium | 10240 | 46.56 | 44.55 | -4.3% |
| MPA-0 medium | 102400 | 417.31 | 403.65 | -3.3% |

Every run is repeatable bit for bit; between the rules the energies are identical and the force abs-sum differs in
the last digit in two of ten cases (the channel grouping changes a sum's order: rounding level). fp32 is unchanged
(the rule is fp64 only). **Kept** (default; `TM_RECV_NARROW_L0=1` restores the earlier rule).
