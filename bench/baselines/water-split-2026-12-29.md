# Coupled water forces between MACE calls (29 December 2026)

For eight water molecules with ordinary masses, a separate intramolecular
fit increased the longest passing interval between full calls from 1 to
2 fs. Over the same 0.48 ps the split ran 1.85 times as fast as the
fastest passing full-force run, before the cost of the fit. With heavier
hydrogen both fits passed at 3 fs and the simpler pair fit was faster.

These are CPU checks on two short starts of a small fixed cell. The
limits can reject settings, but cannot establish long-time transport,
thermostat accuracy or transfer to a different liquid.

## Setup

MACE-OFF23 small (export SHA-256 prefix `4324e5ee1631`), CPU fp64 with
the default radial splines, one thread on a shared AMD EPYC 9V74, ASE
3.30.0. Use the [same water input procedure and rejection limits](liquid-mts-cpu-2026-12-26.md#nve-rejection-checks)
as for MACE-MP-0b2 small. Prepare fresh labels for the new model.

```python
import numpy as np
from turbomace import load
from turbomace.md import GJF, MD, NVT
from bench.liquid_mts import _outer
from bench.pimd import water_box

model = load("OFF23-small.tmace", device="cpu", precision="fp64", num_threads=1)
for seed, temperature in [(1021, 320), (1032, 400), (1043, 280), (1054, 365)]:
    at = water_box(8, seed)
    md = MD(model, ensemble=NVT(GJF(.025)), timestep=.5, seed=seed, noise="hash", trajectory_interval=1)
    run = md.run(at, temperature=temperature, steps=1312)
    assert not run.failed
    x = run.trajectory[-512:]
    evaluate = _outer(model, at)
    f = np.array([evaluate(xi)[1] for xi in x])
    np.savez(f"w{seed}.npz", cell=at.cell.array, numbers=at.numbers, dt_fs=.5,
             positions=x, forces=f, velocities=run.atoms.get_velocities())
```

The pair fit uses 32 spline intervals per element pair and the default
weight of 4 for changes in force. The alternative reserves the three
pairs of each molecule for a polynomial in the sum and difference of
the O–H lengths and the H–H length. Lengths are in Å. Centre the sum at
1.94 and the H–H length at 1.52, then multiply all three inputs by 10.
Retain terms of total degree 1 through 4 with even powers of the
difference. [Each term gives a conservative force with zero net force](https://github.com/osoulas/mace-lean/blob/147660b05d1c1976cf70e5a9b4b8f49cdb8d1a0b/MaceLean/WaterSplit.lean).
The fit uses only intact molecules with consistent periodic images.

On a preliminary fit to 320 K, the 400 K force-change errors relative
to the full changes were 11.2% for pairs, 18.1% for quadratic, 5.0% for
cubic and 4.7% for quartic terms. Select the quartic and fit both
training trajectories before measuring the two held-out temperatures.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for fit in pairs water
do
    for mass in normal heavy
    do
        options=()
        if [[ $fit == water ]]
        then
            options+=(--water)
        fi
        if [[ $mass == heavy ]]
        then
            options+=(--inner-fs 1 --hydrogen-mass 4.032)
        else
            options+=(--inner-fs .5)
        fi
        out="$fit-$mass"
        turbomace bench liquid-mts --model OFF23-small.tmace --cutoff 3 \
          --train w1021.npz w1032.npz --test w1043.npz w1054.npz \
          --ratios 2 3 4 5 6 8 --nve-fs 480 "${options[@]}" --output "$out"
        turbomace bench liquid-mts --assess "$out" --starts 2 \
          --duration-fs 480 --output "$out.json"
    done
done
```

## Held-out forces and NVE

RMS and the 99.9th percentile of absolute component error are in eV/Å.
The last column is the RMS error in consecutive force changes divided by
the RMS change of the reference.

| Held out | Fit | RMS | 99.9th percentile | Change ratio |
| --- | --- | ---: | ---: | ---: |
| 280 K | Pairs | 0.2160 | 0.906 | 12.40% |
| 280 K | Coupled | 0.1653 | 0.636 | 4.70% |
| 365 K | Pairs | 0.2362 | 1.083 | 12.37% |
| 365 K | Coupled | 0.1613 | 0.600 | 4.37% |

Each sweep first checks 12 steps with a full correction every inner step
against direct Verlet. The table gives all passing **outer** spacings,
the largest absolute drift at the longest passing spacing in meV/atom/ps,
and mean elapsed seconds per 0.48 ps there. Run both starts twice in
opposite order, using native `MD` with `NVE()` and logging positions and
energy every step for the direct arm. Use `_integrate` for the split
arms with in-memory outputs. Include integration and setup, with models
loaded and fits ready. Native and direct reference positions at the same
timestep agreed within 1e-9 Å.

| H mass | Method | Passing steps, fs | Maximum absolute drift | Seconds |
| --- | --- | --- | ---: | ---: |
| Ordinary | Full | 0.5, 1 | 0.081 | 2.503 |
| Ordinary | Pairs | 1 | 0.112 | 2.219 |
| Ordinary | Coupled | 1, 1.5, 2 | 0.091 | 1.351 |
| 4.032 u | Full | 1, 2 | 0.028 | 1.241 |
| 4.032 u | Pairs | 2, 3 | 0.451 | 0.797 |
| 4.032 u | Coupled | 2, 3 | 0.214 | 0.952 |

With ordinary masses, the coupled 2.5 fs step failed the drift check
on both starts. With heavier H the 4 and 5 fs steps failed at 365 K.
The 6 and 8 fs runs failed energy checks at both temperatures.

Producing the two training sets took 22.40 s, including the fresh labels.
The fits took 0.71 s for pairs and 0.74 s for the coupled model. At these
rates the coupled fit with ordinary masses recovers its setup cost after
about 9.6 ps. At 4.032 u the pair fit recovers it after about 25 ps.
These extrapolations assume the fit remains applicable throughout.

## Cost of a single inner call

Using the fitted polynomials from commit `1b0938a2` as a reference,
precomputing each spline interval's coefficients and sharing monomials
across derivatives cut the median pair evaluation from 182 to 90 µs and
the coupled one from 247 to 144 µs. Twelve alternating measurements each
used 384 frames drawn with replacement from both held-out runs. Over all
1,024 held-out frames the maximum changes were below 3e-14 eV and
3e-15 eV/Å. All four NVE sweeps gave the same passing steps before and
after this optimisation.
