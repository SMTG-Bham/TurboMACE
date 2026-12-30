# POLAR stress checks with CPU radial tables

The fp64 B-splines in [#1299](https://github.com/SMTG-Bham/TurboMACE/pull/1299)
passed all 303 model and frame pairs against the fp32 limits, as did fp64
exact radial evaluation. The two fp64 cubic failures on L were on held-out
cells. At the same user setting the B-spline coefficients for L occupied
145 MiB against 1,207 MiB for cubic.

**Keep fp64 exact for stress-sensitive simulations.** All three fp32 paths
missed force and stress limits on M and L, including exact radial evaluation.
On the original L cell from [#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119)
the scaled stress errors were 2.67e-5 for exact, 9.22e-6 for cubic and
8.82e-6 for B-splines. Either table passes there, but nearby displacements
give a different result.

## Check 101 cells for each model and path

Each triple counts failed **energy per atom / force / stress** checks.
The first 37 cells combine the [original 25](polar-targets-2026-12-27.md)
and 12 nearby displacements. The [64 holdouts](polar-storage-2026-12-29.md)
use separate seeds. The last column covers both sets. For each quantity
divide the maximum absolute difference by the larger of one and the
maximum absolute reference component on the frame, taking energy per atom
first. Apply the same `FP32_CONTRACT` limits of 2e-5, 2e-4 and 2e-5 in
both precisions. Coefficient sizes exclude workspace and model weights.

| Model | Precision | Radial | MiB | First 37 | Holdout 64 | Worst scaled stress |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| S | fp32 | exact | 0.00 | 0/0/0 | 0/0/0 | 5.88e-07 |
| S | fp32 | cubic | 235.04 | 0/0/0 | 0/0/0 | 5.41e-07 |
| S | fp32 | B-spline | 32.82 | 0/0/0 | 0/0/0 | 5.33e-07 |
| S | fp64 | exact | 0.00 | 0/0/0 | 0/0/0 | 2.83e-15 |
| S | fp64 | cubic | 350.28 | 0/0/0 | 0/0/0 | 5.75e-08 |
| S | fp64 | B-spline | 41.90 | 0/0/0 | 0/0/0 | 1.46e-09 |
| M | fp32 | exact | 0.00 | 0/10/15 | 0/29/32 | 0.0598 |
| M | fp32 | cubic | 520.95 | 0/10/13 | 0/27/32 | 0.0789 |
| M | fp32 | B-spline | 62.07 | 0/9/14 | 0/30/32 | 0.102 |
| M | fp64 | exact | 0.00 | 0/0/0 | 0/0/0 | 7.22e-11 |
| M | fp64 | cubic | 774.60 | 0/0/0 | 0/0/0 | 1.05e-05 |
| M | fp64 | B-spline | 81.14 | 0/0/0 | 0/0/0 | 4.24e-06 |
| L | fp32 | exact | 0.00 | 0/11/18 | 1/28/40 | 0.212 |
| L | fp32 | cubic | 809.94 | 0/9/18 | 1/24/44 | 0.344 |
| L | fp32 | B-spline | 114.30 | 0/9/20 | 1/26/43 | 0.387 |
| L | fp64 | exact | 0.00 | 0/0/0 | 0/0/0 | 3.84e-10 |
| L | fp64 | cubic | 1206.86 | 0/0/0 | 0/0/2 | 3.34e-05 |
| L | fp64 | B-spline | 144.96 | 0/0/0 | 0/0/0 | 5.5e-06 |

- All three fp32 energy failures on L were on `rattle-0.02-seed-2-109`.
  The worst L holdout stress for each path was on seed 111 of that family.
- The fp64 cubic stress failures were on seeds 111 and 125, at 3.338e-5
  and 2.214e-5. With `--spline-tol 1e-8` cubic passed all 64 L holdouts,
  with a maximum of 2.384e-6 and 2,708,687,360 coefficient bytes.
  This control matters because at the default `1e-7` the fp64 B-spline
  builder first targets a tenth of the supplied tolerance.
- The engine reported a sampled stored-table error above 1e-7 for all
  three fp32 cubic tables and the S and M fp32 B-splines. Coefficient
  rounding enters this diagnostic. Every frame used the intended path.

## Reproduce

One AMD EPYC 9V74 thread, native CPU module `base` from `60198bf9`,
extension SHA-256 `bb35ffbcc74fb1d4b0e600dc67acebea5cc4a90cfbb03206bb5cc140ced64ee1`.
Use the fp64 exports with the [recorded checksums](polar-targets-2026-12-27.md).
The 1,818 comparisons above used one fp64 reference executor result per
model and frame shared across the six paths. The commands below recompute
that same reference separately. The JSON is written before the nonzero
exit on a failed check. Set `m=S` or `m=M` to repeat the loop on those models.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
unset TM_BSPLINE TM_XTABLE TM_TABLE_REACHABLE TM_LIN_FIXED TM_SPARSE_SPECIES
m=L
for p in fp32 fp64
do
  for s in nearby holdout
  do
    args=(--model "polar-$m.tmace" --precision "$p" "--$s")
    python -m bench.polar_precision "${args[@]}" --radial exact \
      --output "$m-$p-exact-$s.json"
    python -m bench.polar_precision "${args[@]}" --radial spline --require-table bspline \
      --output "$m-$p-bspline-$s.json"
    TM_BSPLINE=0 python -m bench.polar_precision "${args[@]}" --radial spline --require-table cubic \
      --output "$m-$p-cubic-$s.json"
  done
done
TM_BSPLINE=0 python -m bench.polar_precision --model polar-L.tmace --precision fp64 \
  --holdout --radial spline --require-table cubic --spline-tol 1e-8 --output L-cubic-tight.json
```
