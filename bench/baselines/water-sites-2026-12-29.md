# Which water sites are worth their cost?

With ordinary masses, the most accurate fit passed the short energy
checks at 2.5 fs between full calls. The simplest fit at 2 fs finished
slightly sooner. With heavier hydrogen the simplest fit lost that
advantage. Use several starts, including one kept out of model selection.

## The fitted force

Use [the eight-molecule water setup](water-split-2026-12-29.md#setup)
on one CPU thread with MACE-OFF23 small, fp64, ASE 3.30.0 and NumPy
2.3.5. As before, fit seeds 1021 and 1032 (320 and 400 K). Use 1043 and
1054 for model selection. Generate **two new test files** using the same
loop with `[(2060, 290), (2071, 375)]`. The table gives the RMS error
relative to the full force and the RMS error in consecutive differences
relative to the full differences. Each test has 512 frames spaced 0.5 fs
apart. All labels are from the same model.

| Fit | 290 K force | 375 K force | 290 K change | 375 K change | Inner µs at 290 / 375 K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 Å pairs | 28.31% | 31.14% | 12.04% | 13.38% | 83 / 64 |
| 3 Å coupled | 20.33% | 21.88% | 4.14% | 5.68% | 115 / 113 |
| 4 Å coupled | 14.33% | 23.04% | 3.28% | 12.09% | 200 / 204 |
| 4 Å shifted sites | 11.52% | 14.05% | 2.71% | 3.44% | 217 / 287 |

Times are medians over the first 64 frames on a shared EPYC 9V74.
One full call took 3.8–5.1 ms. The two 4 Å fits include all images
of each intermolecular pair within range. A longer cutoff alone gave
the largest 99.9th percentile error at 375 K, 2.01 eV/Å. Shifting the
sites reduced it to 0.82 eV/Å.

In the last fit replace only the **intermolecular** sites. Write u and v
for the two minimum-image O–H vectors from the same oxygen O. Use

```text
O + A (u + v),   O + (1 + B) u,   O + (1 + B) v
```

The linear map from actual atoms to sites has row sums of one. Apply
its transpose to site forces, including every column of the linear fit.
This preserves the total force and differentiates the fitted energy
where the molecule stays intact. The masses, intramolecular terms and
full model always use the physical atoms. The [site identities in Lean](https://github.com/osoulas/mace-lean/blob/f60511053a75e5190756f321c7a3968c141baf82/MaceLean/WaterSplit.lean)
cover hydrogen exchange, total force and work with the periodic images
held fixed.

Screen A in 0.08, 0.12, 0.16, 0.20 and B in 0.05, 0.10, 0.15, 0.20,
0.25 using every fifth frame, a change weight of 0.5 and 32 intervals.
Choose A = 0.12 and B = 0.15 for low force and change errors on both
validation runs. Refit all four methods on all training frames with the
usual change weight of 4. No fit uses the new test starts.

One alternative gave very little. At 3 Å replace the three derivatives
of the intramolecular quartic by independent cubics in the same internal
coordinates. Keep even powers of the difference for the first and third
derivatives and odd powers for the second. With the same loss the RMS
errors on the two validation runs went from 0.16533 and 0.16130 to
0.16523 and 0.16127 eV/Å. The change errors increased slightly. The
remaining checks use the conservative fit.

## Equal simulated time

Each row lists the outer spacings passing the [short NVE checks](liquid-mts-cpu-2026-12-26.md#nve-rejection-checks)
on **both** new starts. At the longest passing spacing take the largest
absolute drift in meV/atom/ps and mean elapsed seconds per 0.48 ps.
Compare only within a mass setting. Repeat both starts twice, once in each
method order, rotating the starting method for the second seed. As in the
[earlier comparison](water-split-2026-12-29.md#held-out-forces-and-nve)
use native NVE for full, and `_integrate` for the split. Include setup of
the run and in-memory records, with model and fits ready. Native full
positions matched direct Verlet within 2e-11 Å.

| H mass | Fit | Passing fs | Drift | Seconds | Range, s |
| --- | --- | --- | ---: | ---: | ---: |
| Ordinary | Full | 0.5, 1 | 0.037 | 3.753 | 3.495–3.907 |
| Ordinary | 3 Å pairs | 1, 1.5, 2 | 0.462 | 1.831 | 1.702–1.944 |
| Ordinary | 3 Å coupled | 1, 1.5 | 0.190 | 2.586 | 2.457–2.721 |
| Ordinary | 4 Å coupled | 1, 1.5, 2 | 0.220 | 2.212 | 1.998–2.371 |
| Ordinary | 4 Å shifted sites | 1, 1.5, 2, 2.5 | 0.340 | 1.891 | 1.788–2.018 |
| 4.032 u | Full | 1, 2 | 0.231 | 2.094 | 1.881–2.181 |
| 4.032 u | 3 Å pairs | 2 | 0.019 | 2.826 | 2.033–4.020 |
| 4.032 u | 3 Å coupled | 2, 3 | 0.323 | 1.445 | 1.310–1.531 |
| 4.032 u | 4 Å coupled | 2, 3 | 0.297 | 1.645 | 1.473–1.862 |
| 4.032 u | 4 Å shifted sites | 2, 3 | 0.312 | 1.440 | 1.196–1.721 |

The earlier starts rejected the 2 fs pair step at ordinary masses.
Including those starts here would have changed the ranking. The shifted fit also has a
clear limit. At 3 fs with ordinary masses its drift reached 5.44
meV/atom/ps at the cooler start. Neither timing nor a passing step on
this cell establishes a production setting. Budget for labels and a new
fit too. Here the 4 Å fits took about 1.4 s each in the force check.

## Consecutive Langevin steps

Repeat [the six-path check](langevin-windows-2026-12-29.md) at 300 K,
1 fs, 10/ps with ordinary masses and the two new starts. Count steps
per batch, including a corrected failure, averaged over the paths.
“Last” holds the last force error fixed and “linear” extrapolates from
the two most recent errors.

| Fit | Predictor | First match | Width 2 | Width 4 | Width 8 | Width 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 Å coupled | Linear | 0.844 | 1.84 | 2.58 | 2.65 | 2.65 |
| 4 Å coupled | Linear | 0.856 | 1.85 | 2.68 | 2.79 | 2.79 |
| 4 Å shifted sites | None | 0.206 | 1.20 | 1.26 | 1.26 | 1.26 |
| 4 Å shifted sites | Last | 0.846 | 1.84 | 2.81 | 3.20 | 3.22 |
| 4 Å shifted sites | Linear | 0.889 | 1.89 | 2.88 | 3.08 | 3.08 |

For shifted sites and linear extrapolation the median four-frame batch
took 4.32 times a single call. To halve the force cost it would have to
take less than 1.22 times a single call. Even the best median force-only
ratio in this screen was below one. More matches alone do not pay for
CPU batching.

## One full energy check per proposed trajectory

Another use of this fit is to propose an entire trajectory and check
the change in the **full** Hamiltonian once at its end. See the [proof
for hybrid Monte Carlo](https://github.com/osoulas/mace-lean/blob/1c14588f/MaceLean/ExactSampling.lean).
Here each starting frame gets the same Maxwell draw across all fits.
Measure the mean acceptance **probability** at three lengths with an
inner step of 0.5 fs and ordinary masses.

| Start | Fit | 5 fs | 25 fs | 50 fs |
| --- | --- | ---: | ---: | ---: |
| 290 K | 3 Å coupled | 0.259 | 0.006 | 0.002 |
| 290 K | 4 Å coupled | 0.325 | 0.081 | 0.035 |
| 290 K | 4 Å shifted sites | 0.464 | 0.195 | 0.115 |
| 375 K | 3 Å coupled | 0.218 | 0.060 | 0.012 |
| 375 K | 4 Å coupled | 0.303 | 0.043 | 0.022 |
| 375 K | 4 Å shifted sites | 0.407 | 0.077 | 0.045 |

These are 64 correlated frames from each test trajectory. They give a
screen for a poor proposal. They cannot establish an equilibrium acceptance
rate or a cost per independent sample. The shifted fit helps here, but the
low probabilities at 50 fs argue against starting with long proposals.
As a reversibility check on the first frame of both starts, negate the final
velocity and run another 100 steps. Positions and reversed velocities were
within 1e-8 of their initial values in ASE units for all three fits.

```python
import numpy as np
from ase import units
from turbomace import load
from bench.liquid_mts import Trajectory, PairPotential

model = load("OFF23-small.tmace", device="cpu", precision="fp64", num_threads=1)
train = [Trajectory.read(f"w{j}.npz") for j in (1021, 1032)]
fits = [PairPotential(train[0].atoms, 3., water=True),
        PairPotential(train[0].atoms, 4., water=True, all_images=True),
        PairPotential(train[0].atoms, 4., all_images=True, water_sites=(.12, .15))]
for fit in fits:
    fit.fit(train)
dt = .5 * units.fs
for seed, T in [(2060, 290), (2071, 375)]:
    sample = Trajectory.read(f"w{seed}.npz")
    atoms = sample.atoms.copy()
    m = atoms.get_masses()[:, None]
    kT = units.kB * T
    rng = np.random.default_rng(seed + 30)

    def energy(x, v):
        atoms.positions[:] = x
        u = model.compute(atoms, forces=False, stress=False)["energy"]
        return np.asarray(u).item() + .5 * np.sum(m * v**2)

    keep = []
    for x0 in sample.positions[::8]:
        v0 = rng.normal(size=x0.shape) * np.sqrt(kT / m)
        start = energy(x0, v0)
        row = []
        for fit in fits:
            x, v = x0.copy(), v0.copy()
            f = fit(x)[1]
            for step in range(1, 101):
                v += dt * f / (2 * m)
                x += dt * v
                f = fit(x)[1]
                v += dt * f / (2 * m)
                if step in (10, 50, 100):
                    row.append(np.exp(min(0., (start - energy(x, v)) / kT)))
        keep.append(row)
    print(T, np.mean(keep, axis=0).reshape(3, 3))
```

## Fitting and inner forces

The measurements above predate two changes. A cubic spline has at most
four active weights per distance. Accumulate these directly into the
Cartesian columns of the fit, retaining the order of the two ends of
each pair. During a kick skip the integral of the spline. For shifted
sites share the wrapped O–H vectors with the intramolecular terms.

Compare `e6a67384` with `ab06dfaf` using the four fits and files above.
All 4,096 training matrices, all fitted coefficients and all 4,096
held-out energies and force arrays agreed exactly. The force-only calls
also matched every held-out force array.

| Fit | Fit before / after, s | Inner before / after, µs |
| --- | ---: | ---: |
| 3 Å pairs | 0.754 / 0.373 | 92 / 86 |
| 3 Å coupled | 0.793 / 0.440 | 197 / 182 |
| 4 Å coupled | 1.663 / 0.637 | 253 / 241 |
| 4 Å shifted sites | 1.834 / 0.680 | 248 / 221 |

Use one thread pinned to one logical CPU on the same shared host.
For each fit construct both `PairPotential` objects and compare
`_design` on all training positions. Time `fit` on the two training
files together four times, alternating order, and report the median.
For the inner column use every fourth test position in file order.
Rotate the order of the old and new energy-and-force calls and the new
`forces` call over 36 passes. Compare the median time per frame for the
old call with the new force-only call. Compare timings **within** a row.

At 4 Å with shifted sites repeat the 0.48 ps NVE runs on both starts at
0.5 fs × 5 and 1 fs × 3 with ordinary and heavier H respectively.
All saved positions, velocities and total energies matched exactly.
At both inner steps `full_path` also matched for 96 Langevin steps
at 330 K, 10/ps, seed 45, including the innovations and scaled errors.
The short NVE timings varied too much to resolve the change in overall
throughput.

## Reproduce the sweeps

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for fit in pairs coupled wide sites
do
    case "$fit" in
        pairs)   options=(--cutoff 3) ;;
        coupled) options=(--cutoff 3 --water) ;;
        wide)    options=(--cutoff 4 --all-images --water) ;;
        sites)   options=(--cutoff 4 --all-images --water-sites .12 .15) ;;
    esac
    common=(--model OFF23-small.tmace --train w1021.npz w1032.npz
            --test w2060.npz w2071.npz "${options[@]}")
    for mass in normal heavy
    do
        inner=(--inner-fs .5)
        if [[ $mass == heavy ]]
        then
            inner=(--inner-fs 1 --hydrogen-mass 4.032)
        fi
        out="$fit-$mass-fresh"
        turbomace bench liquid-mts "${common[@]}" "${inner[@]}" \
            --ratios 2 3 4 5 6 8 --nve-fs 480 --output "$out"
        turbomace bench liquid-mts --assess "$out" --starts 2 \
            --duration-fs 480 --output "$out.json"
    done
    if [[ $fit != pairs ]]
    then
        for seed in 1279 2179 3179
        do
            turbomace bench liquid-mts --windows "${common[@]}" \
                --dt-fs 1 --friction 10 --seed "$seed" --output "$fit-$seed.json"
        done
    fi
done
```
