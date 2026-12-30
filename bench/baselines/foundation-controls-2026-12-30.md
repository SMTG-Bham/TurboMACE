# Trained CPU controls for the HIP checks

The choice of radial table changes the outcome on MACE-OMAT-0 medium.
At the default tolerance three of five fp64 cubic energy errors exceeded
5e-10 eV/atom. The maximum was 1.14e-9 eV/atom on rutile. All five
passed with fp64 B-splines at the same tolerance. For a cubic comparison
with HIP, require cubic on both sides. Retain the default result alongside
any tighter runs. These are host measurements for
[#202](https://github.com/SMTG-Bham/TurboMACE/issues/202).
AMD device qualification remains open.

## Results

Each entry counts the geometries passing **all** applicable limits out of five.
The profiles include isolated oxygen. The materials profile also covers strained
SrTiO₃, rutile, a nonperiodic cluster and a short triclinic cell. OFF23 uses
water, two organic systems and its own short triclinic cell.

| Precision and table | Tolerance | OFF23 small | MP-0 medium | OMAT-0 medium |
|---|---|---:|---:|---:|
| fp64 exact | — | 5 | 5 | 5 |
| fp64 cubic | 1e-7 | 5 | 5 | 2 |
| fp64 B-spline | 1e-7 | 5 | 5 | 5 |
| fp64 cubic | 1e-8 | 5 | 5 | 5 |
| fp64 B-spline | 1e-8 | 5 | 5 | 5 |
| fp32 exact | — | 5 | 3 | 3 |
| fp32 cubic | 1e-7 | 5 | 2 | 4 |
| fp32 B-spline | 1e-7 | 5 | 2 | 4 |

For each model the exported program, float64 reference arrays and the
exact-mode output arrays matched by hash between the two runs. Every
prediction repeated exactly, including after releasing the workspace.
The fp64 finite differences passed. The fp32 finite differences are
diagnostic. The fp32 stored error estimate exceeded the requested
tolerance on all three cubic tables, even for OFF23 where all five
predictions passed.

* The fp64 OMAT cubic energy misses were on strained SrTiO₃, rutile
  and the triclinic cell. At `1e-8` the maximum fell to 6.94e-11 eV/atom.
  Its fp64 cubic coefficients occupied 464.16 MiB at `1e-7` and 989.31 MiB
  at `1e-8`. The two B-spline sizes were 46.53 and 67.33 MiB.
* In fp32 MP-0 missed the stress limit on rutile for all three paths,
  and also on the triclinic cell for both spline paths. Oxygen missed
  the energy limit on all three. OMAT missed the stress limit on
  rutile for all three and on the triclinic cell for exact evaluation.
  The limit is 5e-8 eV/Å³.
* The separate, exact isolated-atom checks passed for all 188 model and
  element pairs in fp64. In fp32, OFF23 passed 10/10 and OMAT 89/89.
  MP-0 passed 59/89. Its largest discrepancy was 2.25e-6 eV for atomic
  number 91, against 5e-7 eV. Single-system and batch errors agreed for
  every element on this build. All isolated forces were zero.

## Reproduce the controls

The runner was at `8b09c453` with the native CPU extension built at
`157efe69` (GCC 14, AMD EPYC 9V74, AVX-512). The oracle used mace-torch
0.3.17, PyTorch 2.8.0+cpu, NumPy 2.3.5 and ASE 3.30.0. Use a trusted
offline checkpoint. Check the SHA256 independently before loading it.
Supply a fresh output directory for each checkpoint and leave `TM_XTABLE`
unset. All three profiles fitted the budget using the requested method.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for table in cubic bspline; do
    use_b=0
    if [ "$table" = bspline ]; then use_b=1; fi
    TM_BSPLINE=$use_b TM_SPLINE_PACK=0 python scripts/hip/qualify_foundation.py \
        --cpu-control --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
        --output "$OUT/$table" --spline-mem-budget-mib 1536 --require-table "$table" \
        --diagnostics --isolated-elements --extra-spline-tol 1e-8
done
```

Run the commands in a shell that continues after a failed comparison.
Expect exit code 1 for MP-0 and OMAT. Check the failure list and every
mode in `cpu-control.json` before using the reference arrays. The radial
checks covered slot 4 for MP-0 and slot 3 for the others. Each spline
mode recorded 21 inspections, each exact mode 65 for OFF23 and 381 for
each materials model.

| Model | SHA256 of checkpoint | SHA256 of exported program |
|---|---|---|
| OFF23 small | `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` | `4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820` |
| MP-0 medium | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` | `0d86f552fc691a59191d1760b12b68b05e747156874c8f0f9517bd8178f14ed9` |
| OMAT-0 medium | `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a` | `299edc46a57377780c7a2597fc10b49fc9112fdf484df222fc2e4a0bc0538e18` |
