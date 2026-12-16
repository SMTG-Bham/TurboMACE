# Quartic multiple time stepping on Si, Ge and C

This experimental method is available only through the benchmark with
`--experimental`. Keep it out of production inference and MD. The result
depends on the trajectory length, reference crystal, model and temperature.
On 15 December 2026 we measured full-force and split NVE dynamics on shared
NVIDIA B200 nodes at Baskerville. The initial [silicon screen](b200-quartic-mts-780.md)
used 24 ps. Here Si and Ge ran for 48 ps and C for 36 ps unless an explicit
position guard stopped the comparison.

## Findings

- With MPA-0, 4 of 4 independent Ge trajectories passed at 300 or 600 K.
  Among passing cases, 8 fs full corrections and 2 fs inner steps gave a median
  2.53× speedup against standard 2 fs MD,
  including fitting and preparation. The largest passing energy excursion
  was 0.0382 meV/atom. The largest
  sampled velocity spectral distance was 0.0233.
  The median advantage over the harmonic 4/1 fs arm was
  1.66×.
- MP-0 Ge stopped before any approximate step. Full-model equilibration
  reached the 1 Å bound at 148 fs for 300 K and 108 fs for 450 K.
  A separate 0.25 fs full-force check reached it at 147.25 and 107.5 fs.
  MPA-0 on the same seeds stayed below 0.60 Å during these 512 fs
  checks (job 1014496). The guard protects the fixed reference list.
  It does not establish the physical cause of the motion.
- Si at 750 and 900 K with MPA-0 exceeded the energy limit at 8/2 fs
  (0.329 and 0.723 meV/atom). The 900 K inner-force residual peaked
  at 8.69 eV/Å on the short force screen. MP-0 at 600 K also failed at
  8/2 fs. At 4/1 fs both 750 and 900 K MPA-0 runs passed, reaching
  1.37× and 1.43× the standard driver throughput. Harmonic 4/1 fs passed
  both checks too and was faster, taking about 35 seconds versus 40 for
  quartic. The 48 ps rerun of MPA-0 seed 2401 at 600 K gave
  0.0722 meV/atom at 8/2 fs (fail) and
  0.0183 meV/atom at 4/1 fs (pass). The
  8/2 fs trial exceeded the spectral limit with TV 0.0515.
  The earlier 24 ps run passed. Both trajectory length and spectral
  sampling changed, so this comparison does not isolate either effect.
- For C at 300 K both the 1 fs full reference and the 8/2 fs trial
  exceeded the energy limit. The latter reached 4.13 meV/atom and
  a spectral distance of 0.674. Its short-screen maximum residual
  was only 0.068 eV/Å. A small residual alone does not predict stability.
  With a fine 0.25 fs reference, C at 300 K and 4/0.5 fs met the energy
  criterion but failed the spectral check (TV 0.123). Full 0.5 fs Verlet
  also failed the spectral criterion. For MP-0 C at 600 K, the 4/0.5 fs split
  reached a 37.18 meV/atom excursion despite a 0.007 meV/atom reference.
  Across the fine runs,
  0 of 4 C configurations passed. Two seeds were reused
  at both 4 and 8 fs outer intervals.

## Run table

[CSV with all arms, error checks, force screens and timings](b200-quartic-transfer-780.csv).
Energy columns give maximum distance from the initial conserved energy
in meV/atom. TV is the total variation distance between normalised velocity
power spectra. The split column shows the full-correction cadence followed
by the inner step, both in fs. Speedup divides the standard driver's time
by the total quartic time. Entries with failed checks are measurements
only. A guard ends the comparison without a speed claim.

| Job | Element | Model | K | Seed | Split | Driver fs | Ref. excursion | Split excursion | TV | Speedup | Checks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1014532 | Si | MPA-0 | 600 | 2401 | 8/2 | 2 | 0.0228 | 0.0722 | 0.0515 | 2.63 | fail |
| 1014533 | Si | MPA-0 | 600 | 2401 | 4/1 | 2 | 0.0228 | 0.0183 | 0.034 | 1.37 | pass |
| 1014415 | Si | MP-0 | 600 | 2503 | 8/2 | 2 | 0.0094 | 0.2841 | 0.0441 | 2.7 | fail |
| 1014413 | Si | MPA-0 | 750 | 2501 | 8/2 | 2 | 0.0182 | 0.3291 | 0.044 | 2.75 | fail |
| 1014425 | Si | MPA-0 | 750 | 2501 | 8/1 | 2 | 0.0182 | 0.1133 | 0.0367 | 2.47 | fail |
| 1014467 | Si | MPA-0 | 750 | 2501 | 4/1 | 2 | 0.0182 | 0.019 | 0.0369 | 1.37 | pass |
| 1014414 | Si | MPA-0 | 900 | 2502 | 8/2 | 2 | 0.0222 | 0.7225 | 0.0458 | 2.68 | fail |
| 1014426 | Si | MPA-0 | 900 | 2502 | 8/1 | 2 | — | — | — | — | position guard |
| 1014468 | Si | MPA-0 | 900 | 2502 | 4/1 | 2 | 0.0222 | 0.0317 | 0.0401 | 1.43 | pass |
| 1014421 | Ge | MPA-0 | 300 | 2508 | 8/2 | 2 | 0.0042 | 0.0175 | 0.0088 | 2.52 | pass |
| 1014422 | Ge | MP-0 | 300 | 2509 | 8/2 | 2 | — | — | — | — | equilibration guard |
| 1014508 | Ge | MPA-0 | 300 | 2511 | 8/2 | 2 | 0.005 | 0.021 | 0.0088 | 2.48 | pass |
| 1014416 | Ge | MP-0 | 450 | 2504 | 8/2 | 2 | — | — | — | — | equilibration guard |
| 1014417 | Ge | MPA-0 | 600 | 2505 | 8/2 | 2 | 0.009 | 0.036 | 0.0233 | 2.58 | pass |
| 1014509 | Ge | MPA-0 | 600 | 2512 | 8/2 | 2 | 0.0098 | 0.0382 | 0.0213 | 2.53 | pass |
| 1014418 | C | MPA-0 | 300 | 2506 | 8/2 | 2 | 0.1072 | 4.1274 | 0.6736 | 1.94 | fail |
| 1014423 | C | MPA-0 | 300 | 2506 | 8/1 | 2 | 0.1072 | 2.6742 | 0.0205 | 1.6 | fail |
| 1014459 | C | MPA-0 | 300 | 2506 | 4/0.5 | 0.5 | 0.0065 | 0.0417 | 0.1231 | 3.47 | fail |
| 1014461 | C | MPA-0 | 300 | 2506 | 8/0.5 | 0.5 | 0.0065 | 3.2846 | 0.1122 | 4.83 | fail |
| 1014419 | C | MP-0 | 600 | 2507 | 8/2 | 2 | — | — | — | — | position guard |
| 1014424 | C | MP-0 | 600 | 2507 | 8/1 | 2 | — | — | — | — | position guard |
| 1014460 | C | MP-0 | 600 | 2507 | 4/0.5 | 0.5 | 0.007 | 37.1801 | 0.2395 | 3.58 | fail |
| 1014462 | C | MP-0 | 600 | 2507 | 8/0.5 | 0.5 | — | — | — | — | quartic guard |

## Protocol and acceptance

All simulations used fp64 with a 6 Å cutoff in periodic cubic diamond
cells. Lattice parameters of 5.43 Å for Si, 5.658 Å for Ge and 3.567 Å
for C are fixed test inputs. Si and Ge used 4,096 atoms. C used 512
because its coordination within the cutoff is much higher. Timings
across materials therefore do not isolate a chemistry effect.

The local cubic and quartic energy is fitted independently for each
model and lattice using the original 512-atom training protocol.
The tetrahedral cutoff scales with the conventional cell. Stretch terms
use all complete radial shells inside the model cutoff. The fitting procedure uses no production frames.
Test velocities are drawn independently of the training trajectories. For C the training and test boxes are the same size.
The force screen is a separate 1,024-step segment of 1 fs full dynamics
starting from the equilibrated state. It compares instantaneous forces
and power at frequencies of 15 THz and above.

The common equilibration uses 512 steps of 1 fs. Temperature labels
denote the kinetic initialisation targets. Actual NVE temperatures
are in the CSV. Each arm begins from the same equilibration protocol.
The fixed reference list has a 2 Å skin. The displacement guard requires
every atom to remain within 1 Å of its original site at every full-model
endpoint. A trial cannot continue on a stale list. The first batch of
reports records a generic comparison guard if this bound was crossed
inside a trial. This alone cannot identify which arm triggered it.

Standard rows use a 1 fs reference and 2 fs full controls. Fine rows
use a 0.25 fs reference and 0.5 fs full controls. The matched Python
Verlet, harmonic 4/1 fs and split arms share the trajectory diagnostics.
The separate standard MD driver has its own neighbour policy and
lower-frequency energy logging, recorded separately. Production timings
include graph preparation, fitting, CUDA capture and propagation for
the split calculation. The separate driver timing covers its run call.
Loading, common equilibration, force screening and offline checks are
excluded. Within each Slurm job the standard driver and comparisons
ran sequentially on one GPU. Even and odd seeds reverse their order.

The same thresholds from the original study apply. Both the full reference
and quartic arm must have energy excursion below 0.1 meV/atom and absolute
linear drift below 0.01 meV/atom/ps. The spectrum TV limit is 0.05.
The time-averaged temperature and RMS Cartesian displacement must agree
with the reference within 2% and 5%, respectively. All arms sample
the same 128 atoms for velocity power every 8 fs, resolving up to
62.5 THz. The original 24 fs spacing would alias the higher frequencies
of diamond C. The fitted force must also pass a numerical energy
gradient check before production.

## Reproduce one row

Run each mode separately. A comparison returns a nonzero status when
either the reference or quartic trajectory fails. Repeat rows using
their recorded model, seed, temperature and step choices. A repeated
seed at another split or duration is a paired comparison.

```bash
for mode in screen driver compare
do
    python -m bench.quartic_mts --experimental --model mpa0.tmace \
        --element Ge --repeat 8 --sample-fs 8 --temperature 600 \
        --ps 48 --seed 2505 --outer-fs 8 --inner-fs 2 --mode "$mode"
done
```

For C use `--element C --repeat 4 --sample-fs 8 --ps 36`. For fine rows
add `--fine --inner-fs .5` and use the listed outer interval.
The study does not establish transport properties or physical equivalence
for other models, temperatures, disordered structures or liquids.
