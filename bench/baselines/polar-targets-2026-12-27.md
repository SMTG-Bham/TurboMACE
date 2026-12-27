# CPU targets and compressed MACE-POLAR cells, 27 December 2026

Use fp64 for stress-sensitive work on these cells. Changing a kernel can bring
the [original L case](https://github.com/SMTG-Bham/TurboMACE/issues/1119)
under the limit while **increasing** the number of other failures. On the
portable base module, requesting the packed linear kernel reduced the original
scaled stress error from 2.09 to 1.61 × 10⁻⁵ eV/Å³. Across 25 frames the number
of failed L stress checks rose from five to eight.

## Compare the modules

One AMD EPYC 9V74 thread, Linux x86-64, Python 3.12, GCC 14.2, OpenBLAS
0.3.29, exact radial evaluation. Both clean builds used Release mode and
`TURBOMACE_ISA_VARIANTS=AUTO`. The native build (`TURBOMACE_NATIVE=ON`,
`3e149b09`) called its only module `base`. The portable build
(`TURBOMACE_NATIVE=OFF`, `35a34e49`) supplied three modules. Only test code
changed between the two revisions.

Each S, M or L entry counts **force failures / stress failures** out of 25
fp32 calculations. Stress errors in the last two columns are for L, in
units of 10⁻⁵ eV/Å³ after scaling. The worst frame was `rattle-0.02-seed-2`
in every row.

| Build, module and override | S | M | L | Original L | Worst L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native base | 0 / 0 | 2 / 3 | 3 / 7 | 2.67 | 70.48 |
| Portable base | 0 / 0 | 2 / 3 | 2 / 5 | 2.09 | 24.13 |
| Portable v3 | 0 / 0 | 2 / 3 | 3 / 7 | 2.67 | 70.48 |
| Portable v4 | 0 / 0 | 2 / 3 | 3 / 7 | 2.67 | 70.48 |
| Portable base, `TM_LIN_KERNEL=1` | 0 / 0 | 2 / 3 | 3 / 8 | 1.61 | 61.32 |
| Native base, `TM_LIN_KERNEL=0` | 0 / 0 | 2 / 3 | 4 / 11 | 2.18 | 49.95 |
| Native base, `TM_CONV_TILE=1` | 0 / 0 | 2 / 3 | 3 / 7 | 2.44 | 74.23 |
| Native base, `TM_CONV_BWD_ZMM=0` | 0 / 0 | 2 / 3 | 3 / 7 | 2.67 | 70.48 |
| Native base, last three overrides together | 0 / 0 | 1 / 2 | 3 / 6 | 1.78 | 60.11 |

The reference executor ran in fp64 for all 975 comparisons. Each limit scales
by the larger of one and the largest absolute reference component on that frame.
All energy errors passed at 2 × 10⁻⁵ eV/atom. The force and stress limits were
2 × 10⁻⁴ eV/Å and 2 × 10⁻⁵ eV/Å³. The four default fp64 controls passed all
three limits on every frame, 300 calculations in total. See also the
[input sensitivity study](polar-inputs-2026-12-26.md).

## Reproduce the comparison

Start with kernel overrides unset. On a host supporting v3 and v4, run from the
source root with the portable build and an unmodified export. These fp32
commands return a nonzero status for the observed failures. Keep the JSON
files. Repeat with `--precision fp64` for the controls, and with `TM_ISA=base`
in the native environment for the local build.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
TM_ISA=v3 python -m bench.polar_precision --model polar-L.tmace --output L-v3.json
TM_ISA=base TM_LIN_KERNEL=1 python -m bench.polar_precision --model polar-L.tmace --output L-packed.json
```

Check `cpu_isa`, `cpu_compile_features` and `cpu_extension_sha256` in each
report. The native and v4 modules reported AVX2, AVX-512F and FMA. The v3
module reported AVX2 and FMA. The portable base module reported none of
these features. The exact fp64 exports used here had the following SHA-256
digests.

- S `59d05ca6402bc1e05dff2c150912d61a9d051afb698e50c2ea58425aa35edf61`
- M `ed98fc72c62824ab91b14163c220e4fb0db9a2b0b336c9fff524ee6c039c5ba5`
- L `1f2edcdcc4fe67ee77b7b7d51c6ff36f1b07ab54ee94329e43560d7694f012e5`
