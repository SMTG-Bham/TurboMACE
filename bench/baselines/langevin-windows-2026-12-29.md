# Counting verified Langevin steps on a full trajectory

At 1 fs and a friction of 10/ps the fitted intramolecular terms help more
than doubling a four-step window. In the 24-atom water cell, extrapolating
the last two force errors gave 2.58 steps per four-frame batch and 2.64 per
eight-frame batch. A pair fit gave 1.78 at either width. None of the
tested settings warranted a batched CPU integrator here.

These are estimates of work, conditional on short full trajectories. The
force timings include host calls on a shared CPU. No GPU result, wall-time
gain or equivalence of equilibrium averages is inferred.

## What counts as an advance

The reference uses a half drift, a half kick, an Ornstein–Uhlenbeck
velocity update, a half kick at the same position, and a half drift
(ABOBA). For a component with mass m at time step h in ASE units, put
`c = exp(-friction * dt_fs / 1000)`. Draw a standard normal z independently
for each component. The velocity after the two half kicks is

```text
v' = c v + h (1 + c) F / (2 m) + sigma z
sigma² = kB T (1 - c²) / m
```

For a cheap estimate G the same output needs innovation z + d, where
`d = h (1 + c) (F - G) / (2 m sigma)`. The probability of a match under
maximal coupling **given the realised full step** is the smaller of one
and the density for G divided by the density for F. This ratio is reversed
when checking a proposed step. Sum over all atoms and components.

```text
log p = min(0, -sum d (z + d / 2))
```

Use the bare fit, add the previous full-minus-fitted force, or extrapolate
from the two most recent completed steps. The extrapolation at offset j
starting from zero is `last + (j + 1) (last - previous)`. Hold those
anchors fixed within the proposed window. Updating them after each check
would use information the predictor cannot have yet.

Charge one full batch and W fitted calls for a width W, including when
fewer than W steps remain. At a mismatch, emit the corrected step and start
another batch. Only the first W−1 checks can affect the count. With a saved
path of N measured steps, set C[N] = 0. For i going backwards, set
`end = min(i + W, N)` and `rest = C[end]`. For j from end−1 down to i+1
replace rest by `(1 - p) C[j] + p rest` using the check for step j−1
in the window starting at i. Set `C[i] = 1 + rest`.
Report N / C[0]. This accounts for nonuniform restart positions and
correlated errors. Multiplying the global mean match probability by itself
would discard both effects.

[DraftSteps](https://github.com/osoulas/mace-lean/blob/3c92a8e/MaceLean/DraftSteps.lean)
proves both marginals of the finite coupling, maximality, the path weights
and the restart recurrence. Its Gaussian identity gives the density ratio.
The calculation assumes full-dimensional noise, no post-step projection,
and a common covariance. It cannot be used to score a deterministic
trajectory. See also [speculative Langevin dynamics](https://arxiv.org/abs/2606.02455).

## Six paths at each setting

Three pairs of random seeds (1279–1280, 2179–2180 and 3179–3180) use two
held-out starts. Use 64 warmup steps and then 320 measured steps. At each
setting the predictors share all positions, full forces and noise.
The first probability averages a hypothetical first check at every
measured step. The other columns average the steps per batch across the
six paths, counting a corrected failure.

| System | fs | Friction /ps | Predictor | First match | W=2 | W=4 | W=8 | W=16 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Water, pairs | 1 | 10 | none | 0.010 | 1.01 | 1.01 | 1.01 | 1.01 |
| Water, pairs | 1 | 10 | last | 0.406 | 1.41 | 1.45 | 1.45 | 1.45 |
| Water, pairs | 1 | 10 | linear | 0.628 | 1.63 | 1.78 | 1.78 | 1.78 |
| Water, coupled | 1 | 10 | none | 0.043 | 1.04 | 1.05 | 1.05 | 1.05 |
| Water, coupled | 1 | 10 | last | 0.759 | 1.76 | 2.37 | 2.46 | 2.46 |
| Water, coupled | 1 | 10 | linear | 0.844 | 1.84 | 2.58 | 2.64 | 2.64 |
| Water, coupled | 1 | 1 | linear | 0.502 | 1.49 | 1.55 | 1.55 | 1.55 |
| Water, coupled | 1 | 40 | linear | 0.918 | 1.91 | 3.10 | 3.50 | 3.51 |
| Water, coupled | 0.5 | 10 | linear | 0.971 | 1.97 | 3.61 | 4.97 | 5.08 |
| Cu vacancy | 4 | 1 | linear | 0.985 | 1.98 | 3.78 | 5.92 | 6.40 |
| Cu vacancy | 4 | 10 | none | 0.902 | 1.90 | 3.43 | 5.68 | 8.09 |
| Cu vacancy | 4 | 10 | last | 0.984 | 1.98 | 3.83 | 6.84 | 9.94 |
| Cu vacancy | 4 | 10 | linear | 0.993 | 1.99 | 3.90 | 7.07 | 9.80 |
| Cu vacancy | 2 | 10 | linear | 0.999 | 2.00 | 3.97 | 7.73 | 13.62 |

## Cost screen

Let t be a single full call, b a call on W frames, u a cheap call and
n the estimated steps per batch. The comparison uses `n t / (b + W u)`.
For a twofold reduction in force cost, b must be below `n t / 2 - W u`.
Integration, deciding matches, correcting failures and fitting the
surrogate cost extra. Compare equal physical times when changing the step.

With linear extrapolation, 10/ps friction and four frames, the coupled
water fit at 1 fs needed b below 1.16 t to halve the force cost. The
measured median b was 3.80 t. The median fitted call took 173 µs against
5,529 µs for one full frame. In copper at 4 fs an eight-frame batch
could cost up to 3.42 t for the same goal. It took 8.15 t here. The
fitted call took 156 µs against 9,010 µs. Each number is the median of
the corresponding quantity across the six paths.

The largest median force-only ratio in this grid was 1.12 with just two
frames on copper at 4 fs and 1/ps. The range was 1.05–1.15. This leaves
little margin for other costs. For a GPU test try the copper vacancy first.
Holding the last force error also deserves a control. It let a sixteen-frame
batch cover slightly more steps than linear extrapolation at 10/ps. Measure
each device’s own cheap cost and batch budget before deciding.

## Reproduce

One thread per process on AMD EPYC 9V74, TurboMACE CPU fp64,
NumPy 2.3.5 and ASE 3.30.0. Use the [water training and starting files](water-split-2026-12-29.md).
The full models were MACE-OFF23 small (`4324e5ee1631`) for water at
300 K and MACE-MP-0b2 small (`923523bc977d`) for copper at 700 K.
The identifiers are the first twelve hex digits of the exported file
SHA-256. The JSON reports include full hashes of each input file.

For the copper vacancy generate separate fits and starts in a fixed cell.

```python
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.md import GJF, MD, NVT
from bench.liquid_mts import _outer

model = load("mp0b2-small.tmace", device="cpu", precision="fp64", num_threads=1)
for seed, temperature in [(1021, 500), (1032, 900), (1043, 600), (1054, 800)]:
    at = bulk("Cu", "fcc", a=3.62, cubic=True) * (2, 2, 2)
    del at[0]
    at.rattle(.025, seed=seed)
    md = MD(model, ensemble=NVT(GJF(.025)), timestep=3., seed=seed, noise="hash", trajectory_interval=1)
    run = md.run(at, temperature=temperature, steps=576)
    assert not run.failed
    x = run.trajectory[-256:]
    evaluate = _outer(model, at)
    f = np.array([evaluate(xi)[1] for xi in x])
    np.savez(f"cu{seed}.npz", cell=at.cell.array, numbers=at.numbers, dt_fs=3.,
             positions=x, forces=f, velocities=run.atoms.get_velocities())
```

For example, run these two cases from a checkout. Repeat for the seeds,
frictions and time steps in the table. Omit `--water` for the pair control.
Fit both models with 32 intervals and force-change weight 4.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m bench.liquid_windows --train w1021.npz w1032.npz --test w1043.npz w1054.npz \
    --model OFF23-small.tmace --cutoff 3 --water --seed 1279 --friction 10 --dt-fs 1 --output water.json
python -m bench.liquid_windows --train cu1021.npz cu1032.npz --test cu1043.npz cu1054.npz \
    --model mp0b2-small.tmace --cutoff 3.6 --temperature 700 --seed 1279 --friction 10 --dt-fs 4 --output cu.json
```

Each width gets one warm call and nine measured calls on changing path
segments. The order rotates. Every timed full batch is checked against its
individual reference forces. The cheap CPU calls use the first nine
measured frames. For a device study include replayed single steps and
independent walkers at their longest validated steps, as in
[#1279](https://github.com/SMTG-Bham/TurboMACE/issues/1279).
The [CPU walker control](langevin-walkers-2026-12-30.md) measures
independent batches at matched widths and accounts for unused slots.
