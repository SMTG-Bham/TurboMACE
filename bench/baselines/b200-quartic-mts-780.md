# Experimental split integration on silicon

Six 24 ps NVE trajectories on shared Baskerville B200 nodes compared
a learned conservative inner potential with the full force field.
The median speedup including fitting and preparation was
2.49× relative to the standard 2 fs MD driver,
2.63× relative to matched Python velocity Verlet at 2 fs
and 1.56× relative to a harmonic split at 4/1 fs.
These measure simulated time per wall second. The trajectories differ.
This experiment has no effect on inference or simulation defaults.

## Reproduction

Use an exported MP-0 medium or MPA-0 medium model with a 6 Å cutoff.
The benchmark uses a fixed 4,096-atom periodic diamond Si cell (5.43 Å)
and CUDA fp64. Run each command separately with that model's path and
the corresponding seed and temperature below.

```bash
for mode in screen driver compare
do
    python -m bench.quartic_mts --experimental --model mpa0.tmace \
        --temperature 600 --seed 2401 --ps 24 --mode "$mode"
done
```

The force screen always takes 1,024 consecutive 1 fs full-force samples.
The compare mode uses four NVE runs from identical coordinates and velocities.
Each arm has its own setup cost, including the common graph build.
The 1 fs reference and 2 fs control are Python velocity Verlet with
a fixed 2 Å skin. The harmonic split folds four 1 fs steps in Fourier
space. The quartic split uses four 2 fs inner steps and full-model
residual half kicks at the ends of every 8 fs interval. Its reported
time includes constructing the harmonic matrix, fitting, capturing
the CUDA graph and all inner and outer steps. Equilibration (512 full
1 fs steps), model loading and offline checks are excluded across arms.

The standard MD control runs `MD(model, ensemble=NVE(), timestep=2.)`
with its own default list and log policy from the same equilibrated state.
It logs energy every 20 fs. The matched Python controls retain additional
velocity and displacement samples. Driver scheduling and diagnostics can
both affect timings. Jobs 1014310–1014315 run the driver and all four arms
in separate processes on the same GPU per seed. Odd and even seeds reverse
the driver and comparison order. Pilot jobs 1014266–1014271 and separate
screen and driver jobs 1014297–1014302 are also in the [CSV](b200-quartic-mts-780.csv).
Only the paired measurements enter the speedup summary. These were shared
nodes with no guarantee of exclusive host access.

## Paired wall seconds and quartic diagnostics

| Model | K | Seed | Full 1 fs | Driver 2 fs | Harmonic | Quartic | Speedup vs driver | Excursion | Spectrum TV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 | 600 | 2401 | 58.80 | 27.79 | 17.58 | 11.16 | 2.49× | 0.07013 | 0.03819 |
| MPA-0 | 600 | 2402 | 58.80 | 27.88 | 17.48 | 11.17 | 2.50× | 0.05774 | 0.03208 |
| MP-0 | 300 | 2403 | 57.32 | 26.86 | 17.07 | 10.93 | 2.46× | 0.02952 | 0.01737 |
| MP-0 | 300 | 2404 | 57.50 | 28.28 | 17.13 | 10.98 | 2.57× | 0.03188 | 0.01836 |
| MPA-0 | 450 | 2405 | 58.90 | 27.68 | 17.50 | 11.29 | 2.45× | 0.06860 | 0.02885 |
| MPA-0 | 450 | 2406 | 58.84 | 28.70 | 17.46 | 11.15 | 2.57× | 0.07264 | 0.02535 |

## Checks and limits

The acceptance limits were fixed before these runs. The table gives worst
absolute results across both sets of six quartic trajectories. Repeating a
seed measures reproducibility and does not add an independent sample.

| Quantity | Limit | Observed |
|---|---:|---:|
| Energy excursion from start, meV/atom | <0.1 | 0.07264 |
| Linear energy drift, meV/atom/ps | <0.01 | 0.000783 |
| Sampled velocity spectrum total variation | <0.05 | 0.03819 |
| Kinetic temperature difference | <2% | 0.163% |
| RMS lattice displacement difference | <5% | 0.246% |
| Maximum displacement at a full evaluation, Å | <1 | 0.7034 |

Energy is checked at every full-force endpoint. Temperature, Cartesian
RMS displacement and the Hann-windowed velocity spectrum on 128 sites
use common 24 fs observations against the 1 fs reference. The maximum
frequency resolved by that velocity diagnostic is 20.83 THz. The script
rejects non-finite or out-of-list positions at every outer evaluation.
It stops on a failed fitted-energy directional derivative check. The
comparison exits unsuccessfully if the reference or quartic diagnostics
fail and records failures for the other controls in the JSON.

## What the fit covers

The shared local site energy contains cubic and quartic polynomials in
the four signed nearest-neighbour displacement differences. Five radial
shells add bond-stretch energies of degrees three through seven. The
linear response uses a central finite difference of the full model on
24 basis coordinates. A separate weighted least-squares fit to residual
forces uses a 512-atom cell, 48 random perturbations and 144 samples from
100, 300 and 550 K trajectories. Validation seeds are held out. The training
and validation materials have the same lattice and species.

The force screen computes spectra for individual Cartesian components
after removing their means and applying a Hann window. At 15 THz and
above the largest ratio of residual to full power was
0.00947 for quartic and 0.53464 for harmonic.
The largest single quartic inner-force residual was
1.227 eV/Å. The inner potential alone is unsuitable
as a substitute for the full model. Short NVE checks cannot certify other
materials, liquids, defects, longer runs, transport or equilibrium sampling.
The broader liquid and mass-repartitioning questions in #780 remain open.
