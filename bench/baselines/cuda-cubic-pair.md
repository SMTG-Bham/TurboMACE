# Shared cubic derivative in the CUDA reverse pass

19 December 2026. A separate trial against
`de04bb5c2006b85f6ef989e88a67623ca84b9942` on MP-0 medium.
The first convolution's basis kernel evaluates a cubic and its
derivative for each active radial channel. The trial shares two Horner
intermediates in the fp32, 16-harmonic, 64-channel reverse pass
(`k_basis_bwd`, `nY == 16 && KPL == 2`). The existing fp64 tensor
path already uses this factorisation. Table fitting, validation,
storage, search, edge selection and reductions are unchanged.

**We kept the existing kernel.** All 18 suite comparisons
passed the 3% regression gate. At 8,000 atoms on MgO the trial won
22 of 24 pairs, saving 0.24–0.55% by GPU. At 1,000 atoms it took
slightly longer on the A100 and B200. The small, size-dependent
benefit does not justify a default change.

## Exact identity

Set y = c + td and z = b + ty. The value is a + tz and the derivative
z + t(y + td) expands to b + 2tc + 3t²d. The following was checked with
Lean 4.24.0. This allows scaling by the inverse interval width and
arbitrary adjoints. Intermediate rounding and FMA contraction can
change fp32 results.

```lean
/- Value and derivative of one cubic on a fixed spline interval.
   q is the inverse interval width. The forward and backward contractions
   use arbitrary weights g and h. This identity is over an exact ring. -/
namespace CubicPair

variable {R : Type} [Lean.Grind.CommRing R]

def pair (a b c d t : R) : R × R :=
  let y := c + t * d
  let z := b + t * y
  (a + t * z, z + t * (y + t * d))

theorem shared (a b c d t q g h : R) :
    let p := pair a b c d t
    (g * p.1, h * p.2 * q) =
      (g * (a + t * (b + t * (c + t * d))),
       h * (b + t * (2 * c + 3 * t * d)) * q) := by
  simp only [pair, Prod.mk.injEq]
  grind

end CubicPair
```

## Paired native timings

Use two processes in alternating order, one active at a time, on the
same MgO inputs. Each row summarises eight 32-call block means per
build. Positive savings indicate lower wall time. The wins column counts
pairs with a lower trial time.

| GPU | Atoms | Base ms | Trial ms | Saved | Wins |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | 1,000 | 2.2479 | 2.2376 | +0.46% | 5/8 |
| RTX 3060 | 8,000 | 18.6174 | 18.5158 | +0.55% | 7/8 |
| A100 | 1,000 | 0.7824 | 0.7826 | -0.02% | 3/8 |
| A100 | 8,000 | 4.1184 | 4.1087 | +0.24% | 7/8 |
| B200 | 1,000 | 0.3100 | 0.3109 | -0.29% | 1/8 |
| B200 | 8,000 | 1.6711 | 1.6666 | +0.27% | 8/8 |

## Suite and profiles

Change in median wall time, relative to base. Negative values indicate
lower trial time. Each comparison used `python -m bench.suite compare
base.json trial.json` with the default 3% regression threshold.

| GPU | Full 512 | Full 1,000 | Full 4,096 | Full 8,000 | Graph 1,000 | Graph 4,096 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| RTX 3060 | -0.90% | -0.43% | -1.63% | -0.86% | -0.34% | -0.02% | pass |
| A100 | +0.03% | +0.12% | -4.75% | +0.14% | -0.24% | -4.70% | pass |
| B200 | -0.29% | -0.07% | +0.04% | -0.09% | -0.12% | -0.07% | pass |

The A100 full-call baseline at 4,096 atoms shifted during the run.
Its first three block means were 1.849–1.856 ms and its last three
were 1.695–1.701 ms. Treat the apparent 4.75% gain with caution.

Separate `TM_PROFILE=1` runs on MgO, medians over the final 30 of 46
calls, in µs. The receiver is part of backward convolution. Timings
include both convolutions. The profile disables graph capture.

| GPU | Atoms | Backward conv | Receiver | Device total |
|---|---:|---:|---:|---:|
| RTX 3060 | 1,000 | 859.5 → 834.5 | 676.5 → 652.0 | 2856.5 → 2797.5 |
| RTX 3060 | 8,000 | 8530.5 → 8538.0 | 7245.5 → 7258.5 | 24577.5 → 24555.0 |
| A100 | 1,000 | 272.0 → 271.0 | 184.0 → 185.0 | 1057.0 → 1057.0 |
| A100 | 8,000 | 1752.0 → 1593.5 | 1239.0 → 1129.0 | 5441.0 → 4971.0 |
| B200 | 1,000 | 115.0 → 115.0 | 68.0 → 68.0 | 469.0 → 468.0 |
| B200 | 8,000 | 621.0 → 619.0 | 441.0 → 441.0 | 2019.0 → 2017.5 |

## Parity and provenance

Maximum absolute component differences across the runs.

| Trial reference | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| Suite, CPU exact radial | 7.662e-08 | 2.577e-06 | 3.448e-09 |
| Paired MgO, base CUDA | 0 | 5.607e-07 | 2.058e-09 |

| GPU | Job | Arm | Extension SHA-256 |
|---|---|---|---|
| RTX 3060 | WSL2 | base | `2fc5d1e5fe8a6afa82bd159d850261a67bbb6b283f49e17ab4d8b6500b6ad6d3` |
| RTX 3060 | WSL2 | trial | `a080d48675a3fd3477b960a3deb59a53416eb2b3078c79adcbbece26f087e070` |
| A100 | 65124418 | base | `917604c7456122be24e7418255b3b20f0b49adcecf9997bd9f16cf7b70979196` |
| A100 | 65124418 | trial | `74d5293d1cada5e7401f1976d4c43bd4c63db8d26510e7664f0fd6f47de5fc3e` |
| B200 | 1023456 | base | `62141e4599300739f69fc14b6eb95ba7800c403a8cde34c0b332d8759e3330c3` |
| B200 | 1023456 | trial | `271c90c411319c383088dc2056da706b885e7ea385fbbc8b731d0b7317d5a58a` |

The [timing data](cuda-cubic-pair.csv) include per-block times, rates,
peak process RSS before validation and PyTorch peaks for suite cases.
Device snapshots include other resident allocations. Isolated peak
native GPU use was unavailable. The paired measurements record timings
and errors only. Trial and base rows for a given MgO size show the
same pairwise error, maximised over the 32 validation frames.

### Reproduction

- Use the [same MP-0 medium export](cuda-mp0-native-symmetrix.md#reproduction).
  Both builds used the Python implementation at the revision above.
  Recompile only `cuda_conv_f32.cu` and relink in a separate directory.
  In the scalar loop of `k_basis_bwd` replace the two expressions for
  v and dv with the pair above only for `sizeof(fp) == 4 && nY == 16 && KPL == 2`.
  SHA-256 of `cuda_conv.cu` was
  `651555ca905bb52fe9b2d539dbe77739b5be0ff978f3e067b85aa7d0151cc805`
  before and
  `5819a4697e3cfc19c63830ce1a3cdaf6cb2f367045cdaf21e0ccd0402e2634b7`
  after. The trial had no separate Git revision.
- For the suite use one host thread, CUDA, fp32 spline, energy, forces
  and stress. Use bulk H/C/O, seed 13, repeats 4, 5, 8 and 10 for e2e,
  repeats 5 and 8 for graph, 40 warm-ups and seven blocks of 30 calls.
  Run the entire base matrix then the trial matrix on the same GPU with
  separate build provenance. Input config file SHA-256 was
  `4670b6e929dab655803517a9fae767a3aca61da1bc3342e16429aac56022b308`.
  The cluster runs used isolated source snapshots. Jobs 65124380 and
  1023455 exited before compilation due to an incorrect directory in
  the launcher. Only the corrected jobs above contributed results.
- For paired timings and profiles start with cubic rocksalt at 4.21 Å,
  repeat 5³ or 10³, ASE rattle 0.02 Å with seed 13. Apply cumulative
  uniform increments of ±0.003 Å per coordinate from NumPy
  `default_rng(29)`. Use `compute([atoms], forces=True, stress=True)`.
  Warm each arm over all 64 frames, then start each block with 32
  warm-ups. Time the last 32 calls using `perf_counter_ns` with CUDA
  synchronization at both ends. The RTX 3060 served a desktop.
- The RTX 3060 trial passed `test_mp0_spline_prefix` and
  `test_mp0_shared_angular_projection` in
  [test_zero_projection.py](../../tests/backends/cuda/test_zero_projection.py).
  The Lean identity and the CPU reference checks address different
  questions. Only the latter measure numerical error after rounding.
