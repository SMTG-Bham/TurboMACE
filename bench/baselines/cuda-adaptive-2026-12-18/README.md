# Adaptive CUDA calibration on three GPUs

18 December 2026 · fp32 splines · repeated ASE energy, forces and stress

Use calibration on representative structures and compare the chosen
schedule on independent frames. The change reduces screening work.
It does not change any native kernel or the ordinary untuned path.
Total calibration time can increase if a close candidate triggers
more confirmations.

## Fixed-geometry checks

The baseline was `ba6cdecd2f83ead665db287211816a0a86095bd1`.
[Final comparisons](final.csv) used
`0aee5e911122d737b793f52e58021ae79c6abf90` on the same GPU within
each job. Each case used a fresh worker for each variant. A fresh
calibration and the first matching cache hit in a separate process are
separate runs. The untuned default is a third control. The
`setup_autotune_s` column includes any initialization paid during
the call, separate from the wall time of the following calculations.

The final comparison passed 33 of 36 case pairs at the 3% limit.
All 12 B200 pairs passed. Two A100 pairs exceeded the limit despite
running identical schedules and the same native binary. Si216 took
3.87% longer after a fresh search and Si1728 took 9.54% longer after
a cache hit. Both sides used `auto` in each comparison.

[Six further A100 comparisons per case](a100.csv) used 96 warm-ups.
The two implementations matched schedules on every pair. Si216
used `auto` and Si1728 used `slab`. Median changes were +0.15% and
−0.16%. Two individual results still exceeded the limit (+13.06%
and +4.70%). The timed calls do not execute any of the changed Python
code. This variation prevents interpreting small differences as speedups.

On the RTX 3060 the fresh 625-atom SrTiO3 comparison was 8.09% slower.
The prior tuner chose `reuse` while the adaptive one kept `auto`.
Both gave `reuse` a full 32-call screen. The measured saving in the
adaptive search was 1.30%, below the 1.5% confirmation threshold.
The same cached choices differed by 1.04% on replay.
[Eight independent searches per case](rtx.csv) reversed timing order
between pairs. All 16 comparisons passed. The median time change was
+0.11% for SrTiO3 at 625 atoms and +0.38% for Si at 512 atoms. This
does not guarantee that any individual calibration is optimal.

The [first adaptive comparison](fixed.csv) used
`ab00a6a09aafcb937684678a49dc5625dd286a18` with the new screen
and the original confirmation rule. It exceeded the 3% limit on
A100 Si216 (+5.14%, both `auto`) and cached RTX 3060 Si512 (+4.50%,
`reuse` versus `auto`). All [six follow-ups per case](repeat.csv)
passed with `auto` on both sides. These measure run-to-run variation
with the same choice. They do not test every possible choice.

## How much time did shorter screens save?

The [moving-frame comparison](moving.csv) used `ab00a6a0` against the
baseline with identical native extensions. The updated public docstring
was added after staging the tuner for this run. The SHA-256 of the
measured `_cuda_tune.py` was
`6aa770eaa67f376ab5c91063071877f026e6236f0b0a265ec5462c24ae791aaa`.
Each row gives medians from four searches alternating which policy ran
first. Use [the same models and trajectory generator](../cuda-autotune-2026-12-18/README.md).
The two calculators used the same 144 positions. We checked each
frame against the untuned output, then timed a separate replay of
the last 96 calls after 48 warm-ups. All cases stayed within 10⁻⁵
eV/atom in energy, 10⁻⁵ eV/Å in forces and 10⁻⁶ eV/Å³ in stress.

| GPU | Median change in search time | Range by case | Median change in step time |
|---|---:|---:|---:|
| RTX 3060 | −2.40% | −17.42% to +37.77% | −0.10% |
| A100 80 GB | −0.53% | −1.51% to +3.29% | +0.01% |
| B200 | −4.52% | −7.75% to +0.11% | +0.08% |

These are medians of six per-case changes. The [12-pair RTX 3060
follow-up](refresh.csv) shows why the number of confirmations
matters. At 1,715 SrTiO3 atoms, the adaptive procedure ran 15 pairs
instead of eight. Median search time rose from 2.12 to 2.71 seconds.
At 1,728 Si atoms it ran ten pairs instead of fifteen. Median search
time fell from 2.07 to 1.23 seconds.

The final revision skips a second confirmation when neither completed
comparison saved at least 2%. Replaying all 148 recorded adaptive
neighbour-list decisions with the final rule kept every schedule and
eliminated three pairs of 32-call measurements. The search times above
were measured before that shortcut.

## Measurement details

The fixed runs use the ASE worker from `bench.suite`, 48 warm-up calls
and five samples of 36 synchronized calls. The `si` and `sto` prefixes
identify MPA-0 silicon and OMAT-0 SrTiO3 respectively. Use 5.43 and
3.905 Å unit cells, repeated along three axes and rattled with 0.03 Å
at seed 0. The suffix gives the atom count. Stages run in separate
processes with a shared cache directory per variant. The report pairs
were checked with `python -m bench.suite compare`. Negative changes
mean faster. The GPU was idle at the start of each comparison job.
These measurements do not control GPU clocks or shared host load.

The tables include median wall time, atom-steps/s, process peak RSS,
PyTorch peak allocated memory and device memory after timing. The
device reading is a snapshot. PyTorch excludes native allocations.
