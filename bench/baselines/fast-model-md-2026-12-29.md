# MD with a fitted fast model against longer ordinary steps (29 December 2026)

`MD(model, fast_model=fast, full_every=K)` was timed and checked on one B200.
Against the longest ordinary step that passes the energy, temperature and
structure limits of #1021 it is faster only for water with MPA-0:

| System | Ordinary (fs) | s per ps | Split (fs × K) | s per ps | Ratio |
|---|---|---|---|---|---|
| SrTiO3, 1,080 atoms, MPA-0 | 9 | 0.108 | 4 × 3 | 0.124 | 0.87 |
| Copper, 2,048 atoms, MPA-0, 600 K | 20 | 0.081 | 14 × 2 | 0.076 | 1.06 |
| Water, 1,536 atoms, MPA-0, H of 3.024 u | 2 | 0.769 | 1.5 × 3 | 0.565 | 1.36 |
| Water, 1,536 atoms, MPA-0 | 1.25 | 1.236 | 0.75 × 3 | 1.112 | 1.11 |
| Water, 1,536 atoms, OFF23 small, H of 3.024 u | 2 | 0.410 | none passes | | |

No ordinary step failed in SrTiO3, so its ratio is an upper limit. In copper and
MPA-0 water no split failed, so a longer one may be faster. In fp32 the ratios are
0.75, 0.94 and 1.18 for the first three rows (timed only, checked in fp64).

## At a smaller temperature error

The limits allow a temperature 5% away from the reference. The longest passing
steps use most of that in copper (4.7%) and SrTiO3 (3.7%). These rows are the
fastest settings that pass and stay within 1.2%. This tolerance was chosen after
seeing the results:

| System | Ordinary (fs) | Error | Split (fs × K) | Error | Ratio fp64 | Ratio fp32 |
|---|---|---|---|---|---|---|
| SrTiO3 | 5 | 1.1% | 4 × 3 | 0.4% | 1.56 | 1.35 |
| Copper | 8 | 0.6% | 8 × 4 | 0.6% | 2.45 | 2.06 |
| Water, MPA-0 | 1 | 1.1% | 0.75 × 3 | 0.4% | 1.39 | |

Part of this error is in the velocities that velocity Verlet reports at whole
steps, not in the positions.

## Setup

TurboMACE 3387fce3, CUDA 13.3, PyTorch 2.15.0, fp64 unless noted. Each fast model
was fitted on 135 to 256 atoms with 48 more evaluations: 1.2 to 1.5 s for the fit
and 0.3 to 0.4 s of sampling for the two solids. Its force errors were 0.7% in
copper and 3.6% in SrTiO3.
Timing: Langevin runs of 200 full evaluations, median of three. Checks: NVE from
four starts, 5 ps for SrTiO3, 6 ps for copper and 3 ps for water, against 2, 4, 1
and 0.5 fs. Reproduce a row with

```bash
turbomace bench fast-model-md --model mpa0.tmace --system srtio3 --repeat 2 2 2 \
  --reference-fs 2 --full-fs 2 4 5 6 7 8 9 --splits 2x5 3x4 4x2 4x3 5x2 5x3 \
  --check-ps 5 --starts 4 --output out
```

A wide neighbour list matters. With 0.5 Å instead of 2.0 Å the 4 × 3 split of
SrTiO3 builds 248 lists in 600 steps instead of 2, and its ratio falls from 0.87 to 0.56.
`skin="auto"` takes the width of the full model's own runs.

These are short runs of two solids and one liquid. They do not measure transport
or thermostatted averages.
