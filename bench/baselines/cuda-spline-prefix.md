# Default CUDA spline storage after projection pruning

18 December 2026. On the tested MP-0 medium export, the Python fp32 loader
had already removed eight convolution paths. CUDA still constructed
1,792 columns for the adaptive grid. The new layout copies the first
768 columns of validated cubic coefficients, with eight columns of
padding so successive rows stay 128-byte aligned and avoid a multiple
of 4 KiB. Inference reads the same coefficients at the same offsets
within each row.

The two convolution ranges must be [0, 512) and [512, 768). Keep full
rows when the 256 angular columns fit in L2, when the temporary copy
would exceed the budget, or when its allocation fails. Mixed, fp64,
host-built, per-pair grid and quintic paths retain their existing layouts.
The [Lean check](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialPrefix.lean) covers the address
mapping. The [focused test](../../tests/backends/cuda/test_zero_projection.py)
compares normal and tight budgets, including the sampled error and
deterministic energy, forces and stress on three geometries.

## Reproduction

Control `3376e5257e32a92e521c931bc75c56f82c4b7651`. The candidate
changes only `cpp/src/cuda/cuda_radial.cu` for the measured path,
Git blob `96c0adf89288ef9d40cf26e540085986e5ef82b1`. The incremental
builds recompiled the fp32 wrapper. The unchanged fp64 implementation
was reused. Both used the same Python loader and native build settings
on each GPU. MP-0 medium SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.
Control extension hashes are in the [exact comparison](cuda-radial-prefix.md).

| GPU | Run | Candidate extension SHA-256 |
|---|---|---|
| RTX 3060 | WSL2 | `5fd6cf2fa504f5945627335fe382263bc8808af277de751c602f1cc9a2df20be` |
| A100 SXM4 80GB | BlueBEAR 65091664 | `6f3bae48535adc9363f37f789a2af0b0da9d2b960133960fd1308fdf51d45cbc` |
| B200 | Baskerville 1022711 | `63efa8e120e5596f06c4f3356edb1dfd680faefd465c01004be418b8cf823509` |

Run the [same configuration](../configs/cuda_zero_projection_spline.json)
on each build, setting `tag` to `baseline` or `candidate`.

```sh
python -m bench.suite run --config bench/configs/cuda_zero_projection_spline.json \
    --model mp0_medium.tmace --require-all --output "$tag.json"
python -m bench.suite compare baseline.json candidate.json
TM_REPEATED_MP0=mp0_medium.tmace python -m pytest -q tests/backends/cuda/test_zero_projection.py
git show 1d37e3a67:proofs/RadialPrefix.lean | lean --stdin
```

## Results

One cached graph, one system, energy, forces and stress, CUDA fp32
with default cubic spline tolerance. Each median covers nine synchronized
samples of 35 calls after 100 warm-ups. These measurements exclude
neighbour construction and host transfers. The first run on each device
measured the control first. No other GPU compute process was listed at
launch. The desktop also drives a display.

| GPU | Atoms | Wall ms before → after | Time change | Atom-steps/s before → after | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 64 | 0.2940 → 0.2863 | -2.61% | 217,677 → 223,510 | 4565 → 4379 | 2036 → 1920 |
| RTX 3060 | 216 | 0.4655 → 0.4486 | -3.63% | 464,022 → 481,515 | 4493 → 4384 | 2048 → 1932 |
| RTX 3060 | 512 | 0.9342 → 0.8950 | -4.19% | 548,077 → 572,052 | 4495 → 4377 | 2066 → 1950 |
| RTX 3060 | 1000 | 1.6308 → 1.5787 | -3.19% | 613,207 → 633,420 | 4493 → 4379 | 2114 → 1998 |
| A100 | 64 | 0.1585 → 0.1594 | +0.55% | 403,694 → 401,490 | 1120 → 1053 | 656 → 656 |
| A100 | 216 | 0.2430 → 0.2439 | +0.40% | 889,063 → 885,498 | 1053 → 1054 | 668 → 668 |
| A100 | 512 | 0.3757 → 0.3760 | +0.08% | 1,362,774 → 1,361,626 | 1057 → 1057 | 686 → 686 |
| A100 | 1000 | 0.6185 → 0.6393 | +3.37% | 1,616,872 → 1,564,139 | 1052 → 1050 | 734 → 734 |
| B200 | 64 | 0.0838 → 0.0839 | +0.05% | 763,510 → 763,144 | 931 → 929 | 918 → 918 |
| B200 | 216 | 0.1202 → 0.1201 | -0.09% | 1,797,010 → 1,798,623 | 931 → 932 | 930 → 930 |
| B200 | 512 | 0.1692 → 0.1695 | +0.15% | 3,025,135 → 3,020,527 | 933 → 930 | 948 → 948 |
| B200 | 1000 | 0.2363 → 0.2363 | -0.02% | 4,231,859 → 4,232,713 | 933 → 931 | 996 → 996 |

Peak RSS is the worker high-water mark before CPU validation. Device
memory is a device-wide snapshot after timing. The suite excludes native
CUDA allocations from its PyTorch peak, which was 1,507,840 bytes for
1,000 atoms in both builds on all three devices.

The 7,408-row angular slice occupies 28.94 MiB. On RTX 3060 the full
table of 212,402,176 bytes becomes 91,977,728 bytes after preparation.
The copy temporarily holds both tables (about 290 MiB total), so this
saves steady-state memory and adds a one-time copy. A100 and B200 kept
the full table and the same inference kernels.

In reverse order on RTX 3060 the candidate saved 2.13%, 4.21%, 5.28%
and 2.16% of wall time in ascending size order. A separate moving-silicon
ASE check on the same builds used a 0.1 Å skin, 30 warm-up frames and
32 timed frames per run, ordered control, candidate, candidate, control.
At 1,000 atoms the median of the two run medians fell from 1.3605 to
1.2949 ms (4.8%). At 512 atoms it fell from 0.7583 to 0.7212 ms (4.9%).
These single-species timings include calculator overhead and use a
different fixture from the graph matrix.

The 3% comparison passed on RTX 3060 in both orders and on B200.
The initial A100 run failed at 1,000 atoms. Repeats on the same GPU
(BlueBEAR 65091942 and 65092010) confirmed overlapping timings. Across
seven paired comparisons the 1,000-atom wall-time changes were +3.37%,
+10.14%, −5.63%, −8.98%, +0.12%, +9.78% and −0.20%. The median paired
change was +0.12%. Comparing the two separate medians gave 0.6191 to
0.6392 ms (+3.25%), above the 3% threshold with overlapping samples.
At 512 atoms one repeat was 5.80% slower, with a median paired change
of +0.09% over five runs. The A100 did not pack any rows. Its forward
and backward convolution profiles were unchanged at the reported
precision. The A100 timing gate remains noisy.

To distinguish drift from a persistent slowdown, BlueBEAR job 65092206
kept both builds warm in separate processes on the same A100 and ran
one at a time. It alternated order over 40 pairs per size with 10
warm-up calls before each timed block of 80 calls with synchronization
at the boundaries on a cached Si diamond geometry with H, C and O labels. At
1,000 atoms the medians were 0.5797 → 0.5830 ms. Paired changes ranged
from −0.76% to +0.97% (median +0.49%). At 512 atoms the medians were
0.3403 → 0.3398 ms with a median paired change of −0.15%. This follow-up
did not reproduce a persistent regression above 3%. No speedup is
claimed for A100 or B200.

Separate `TM_PROFILE=1` runs on 1,000 atoms and 44,536 edges showed
median forward/backward convolution times of 0.305/0.558 ms before
and 0.293/0.548 ms after on RTX 3060 over the last 30 of 41 calls.
A100 stayed at 0.100/0.160 ms and B200 at 0.050/0.074 ms.
All initial cases passed CPU exact parity. Candidate maximum absolute
differences were below 1e-7 eV/atom, 2.09e-6 eV/Å in force components
and 4.8e-9 eV/Å³ in stress components. The focused tests passed on
all three GPUs (29 passed with eight SM100 skips each on RTX 3060 and
A100, 37 passed on B200).

## Alternatives screened

An exploratory fp32 build based on the control with radial source
SHA-256 `7e9bca186ba268216321f39dcb5628beecf901e1b844928538d1f1713a32659e`
compared full rows against 768, 776 and 800 columns in alternating order.
The 776-column variant reduced RTX 3060 CUDA event time across 64,
216, 512 and 1,000 atoms with both one and three species. Forcing it
on BlueBEAR (65091384) and Baskerville (1022708) gave mixed results.
That motivated the L2 check.

An independent screen on the control compared eight existing receiver
and backward settings. For example, setting `TM_CONV_BWD_FUSE=2` on the
three-species 1,000-atom case reduced RTX 3060 time from 1.613 to
1.491 ms but raised B200 time from 0.236 to 0.262 ms (1022710).
A100 (65091583) varied from 0.620 to 0.638 ms on repeated controls.
No receiver or fusion defaults changed.
