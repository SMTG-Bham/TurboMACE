# Weight precision on compressed MACE-POLAR cells

Rounding the stored tensors alone can break the stress limit in
[#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119). The CPU engine
used fp64 arithmetic and exact radial weights throughout. The original fp64
export supplied the PyTorch reference executor on every frame.

## Compare three storage choices

The first 25 frames reproduce the [CPU target comparison](polar-targets-2026-12-27.md).
Twelve more perturb `rattle-0.02-seed-2` at 0.0001, 0.001 and 0.01 Å with seeds
31–34. Each entry gives the number of failed stress checks out of 37 and the
largest scaled stress error in eV/Å³. The limit is 2 × 10⁻⁵. The scale is the
larger of one and the maximum absolute reference component on that frame.

| Weight round trip | S | M | L |
| --- | ---: | ---: | ---: |
| Original fp64 | 0 / 2.83e-15 | 0 / 4.27e-12 | 0 / 2.58e-11 |
| fp32 only | 0 / 1.99e-8 | 11 / 8.41e-5 | 5 / 4.67e-4 |
| fp32 with a signed byte scaled per tensor | 0 / 8.26e-10 | 0 / 3.15e-6 | 1 / 3.33e-5 |
| fp32 with a signed byte scaled per value | 0 / 9.63e-11 | 0 / 1.36e-7 | 0 / 2.08e-7 |

All energy checks passed. There were two force failures on L with fp32 weights
alone. The single remaining failure with a scale per tensor was on L at
`nearby-0.001-seed-32`. This is why the extra displacements matter.

For each fp64 tensor store its nearest fp32 values. If the cast was exact,
stop there. Otherwise store one signed byte per value, rounding the residual
divided by a scale to the nearest integer in [−127, 127].

- `tensor-int8` stores the maximum absolute residual divided by 127 as one
  fp64 scale per corrected tensor.
- `ulp-int8` infers the scale from each stored fp32 exponent. One unit in
  the last place (ULP) divided by 254 covers both endpoints of the rounding
  interval. Use a spacing of 2⁻¹⁴⁹ at zero and in the subnormal range.
  The correction error before the final fp64 addition is at most 1/508 ULP
  in exact arithmetic.

## Test the per-value scale on new cells

For each model I tested 32 fresh displacements of the base cell (0.01 Å)
and 32 of `rattle-0.02-seed-2` (0.001 Å), using seeds 101–132.
All 192 predictions passed the energy, force and stress limits.
The largest L error rose by a factor of 39 compared with the first panel.
Other cells and models need their own checks.

| Model | Largest scaled stress error (eV/Å³) | Original bytes | Estimated payload bytes | Reduction |
| --- | ---: | ---: | ---: | ---: |
| S | 3.23e-11 | 65,102,456 | 40,014,589 | 38.5% |
| M | 6.38e-7 | 123,320,712 | 74,418,589 | 39.7% |
| L | 8.17e-6 | 208,075,984 | 128,682,151 | 38.2% |

These counts include unchanged tensors and exclude file headers, alignment
and metadata identifying corrected tensors. The benchmark reconstructs fp64
weights in memory. Runtime, workspace savings and device accuracy remain
unmeasured. Use the original fp64 model for stress-sensitive simulations.

## Reproduce

One AMD EPYC 9V74 thread, native CPU module `base`, PyTorch 2.8.0+cpu,
NumPy 2.3.5. Run from the checkout with trusted fp64 exports. Replace L
with M and S for the other models. The command writes the report before
returning status 1 for a failed comparison.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m bench.polar_precision --model polar-L.tmace --precision fp64 --nearby --output reference-L.json
for mode in fp32 tensor-int8 ulp-int8
do
    python -m bench.polar_precision --model polar-L.tmace --precision fp64 \
        --nearby --round-weights "$mode" --output "$mode-L.json"
done
python -m bench.polar_precision --model polar-L.tmace --precision fp64 \
    --holdout --round-weights ulp-int8 --output holdout-L.json
```

| File | SHA-256 |
| --- | --- |
| S | `59d05ca6402bc1e05dff2c150912d61a9d051afb698e50c2ea58425aa35edf61` |
| M | `ed98fc72c62824ab91b14163c220e4fb0db9a2b0b336c9fff524ee6c039c5ba5` |
| L | `1f2edcdcc4fe67ee77b7b7d51c6ff36f1b07ab54ee94329e43560d7694f012e5` |
| CPU extension | `acd0d278ae0f5dfae24a8421fa418fd96b34abb2e205d69fac1d0bcde232dba4` |
