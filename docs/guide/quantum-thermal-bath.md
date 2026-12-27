# Quantum thermal baths

`QTB` and `AdaptiveQTB` add coloured noise to fixed-temperature NVT dynamics. They approximate quantum mode populations with one model evaluation per step. Use a potential that supports the atoms in your structure.

```python
from ase.io import read
from turbomace.md import AdaptiveQTB, MD, NVT

atoms = read("structure.extxyz")
bath = AdaptiveQTB(friction=0.002, cutoff=5000, segment=1024)
md = MD("model.tmace", ensemble=NVT(bath), timestep=0.25, seed=7)
run = md.run(atoms, temperature=300, steps=10000)
continued = md.run(run.atoms, temperature=300, first_step=run.steps, steps=10000)
```

## Choose the noise filter

Set `cutoff` in cm⁻¹ so that the modes of interest lie below 80% of it. The amplitude
falls smoothly to zero over the top fifth of the band. A squared-cosine window
tapers the outer quarters of the time-domain filter, reducing oscillations between
frequency bins. With `cutoff=5000`, the roll-off starts at 4000 cm⁻¹.
The cutoff must fit below the Nyquist frequency for the timestep.

`segment` counts timesteps per noise block. Longer blocks give finer frequency
resolution. Start with an even number of steps covering at least 256 fs and, at
positive temperature, at least $3\hbar/(k_B T)$. For a timestep of 0.5 fs that means
512 steps at 300 K and 2292 steps at 20 K. The driver warns for shorter blocks.
At zero temperature, check the lowest relevant frequency by increasing `segment`.
`friction` is in fs⁻¹. Vary friction and timestep to check sensitivity.

For a 256-step block at 300 K and 0.5 fs, the maximum relative noise-power error
from 3000 to 3800 cm⁻¹ fell from 6.4% to 0.44% or less in a direct filter check.
The filter alone cannot resolve low frequencies in a short block.

Use `smooth=False` to continue an old sharp-cutoff trajectory or reproduce the
older benchmark settings. The endpoint stores the choice. The anharmonic and
liquid-water comparisons below used the sharp cutoff.

## Check for zero-point energy leakage

Anharmonic coupling can transfer too much energy from a stiff vibration to a softer one. `AdaptiveQTB` adjusts the noise spectrum after each segment. `run.log["qtb_fdt"]` reports the residual in the fluctuation–dissipation relation. It becomes available at the end of the first segment. Check mode-resolved observables and compare with a converged [Path-integral molecular dynamics](pimd.md) reference. [Adaptive QTB method](https://doi.org/10.1021/acs.jctc.8b01164)

For continuation, keep the endpoint atoms, thermostat, seed, temperature, timestep, structure ID and centre-of-mass setting. ASE trajectory files preserve the endpoint bath state.

The default bath adapts each atom separately. With
`AdaptiveQTB(group_by="element")`, atoms of the same element in **one structure**
share their feedback. The bath averages the velocity power and cross spectra
before computing the residual. Separate structures never share feedback.
This can reduce noise when several sites have similar spectra. Chemically distinct
sites and different isotopes of an element then receive the same multiplier, so
inspect their observables separately. Domain runs reduce these spectra across
ranks once per segment. Use the same grouping when restarting.

For a reproducible leakage check, run `python -m bench.qtb_anharmonic` from the repository. In its coupled 700 and 1400 cm⁻¹ oscillator pair at 80 K and friction 0.010 fs⁻¹, adaptive feedback raised the high-mode kinetic energy by 3.93 ± 0.51 meV per Cartesian direction and lowered the low-mode energy by 2.77 ± 0.40 meV. These are paired changes from ordinary QTB, with one standard error across 48 pairs. Both baths retained some leakage.

Pass `--replicas 96 --element-pairs 8` to compare the two feedback schemes on
12 independent systems with eight oscillator pairs each. The benchmark averages
pairs that share feedback before computing uncertainties. It reports paired
differences using the same random draws.

For water, `python -m bench.suite qtb-water --model water.tmace --group-by element
--rate 0.03 --memory 0.9 --output build/element.json` selects the grouping, maximum
logarithmic change per segment and weight of earlier spectra. Repeat with
`--group-by atom` as the control. This benchmark reproduces the original sharp
cutoff unless you pass `--smooth`. Keep the filter and segment length the same
in both runs.

Use `--group-by both` to run both adaptive baths with one set of classical,
QTB and PIMD controls. For example, supply an ASE file with four independent,
equilibrated 32-water frames in the same cell. The comparison uses the positions
and cell of each frame, assigns hydrogens to the closest oxygen initially and
draws velocities with the corresponding seed.

```bash
python -m bench.suite qtb-water --model water.tmace --device cuda --precision fp32 \
    --molecules 32 --starts starts.xyz --seeds 13 14 15 16 --group-by both \
    --timestep 0.25 --steps 120000 --discard 20000 --stride 20 --segment 4096 \
    --reference-beads 32 64 --output build/baths.json
```

This is a long run. First check the setup with fewer steps. Without `--starts`
all seeds use the same generated box. A shared start can hide equilibration
errors. The single-seed default keeps `runs` in the report. Multiple seeds
give `replicates` with the results and seed for each start.

- The energy means and radial distributions use the same positive multiples of
  `--stride` at or after `--discard`, measured in steps. Check `observations`.
  The initial state and an off-grid final log entry are excluded.
- `comparison` reports each method minus the largest requested bead count.
  Check the smaller bead counts against it too. `feedback_comparison` gives
  element minus atom feedback. Each difference pairs a starting geometry and
  seed. The standard error `sem` is across pairs and is absent (JSON `null`)
  for a single seed. Kinetic energies use the centroid-virial estimate for PIMD.
- `drift_per_molecule` compares equal first and last windows of each retained
  trajectory, omitting a middle record for odd counts. Treat this as a check
  for changes over time. The two windows can be correlated. Verify that energies,
  the fluctuation–dissipation residual and the RDFs settle over longer runs.
- `oxygen_contacts` counts hydrogens closer to another oxygen than to the
  original one, separately for each saved configuration and bead. This flags
  structures to inspect. A single proximity observation cannot establish
  proton transfer. The RDFs keep the initial molecule assignments.

## Liquid water: check against path integrals

In liquid water, neither bath reproduced path-integral MD at the settings tried. The comparison used 32 waters with MACE-OFF23 small (fp32) at 300 K with a 0.25 fs timestep. Runs were 30 ps with the first 5 ps discarded (the 4096-step run 50 ps), and the reference was 64-bead PIMD.

- **`QTB` leaks.** The total kinetic energy is right, but the potential energy is 20–34 meV per molecule too high and the radial distribution functions are washed out.
- **`AdaptiveQTB` restores most of the structure but loses kinetic energy.** With 256- or 1024-step segments the kinetic energy is 8–26% low. With 4096-step segments it is 5% low, but the structure moves back towards plain QTB's.
- **At the defaults the adaptation had not converged.** The kinetic energy was still falling after 10 ps.
- **Stronger coupling can break the liquid.** `friction=0.01` with 256-step segments put about 6 of the 64 protons on a neighbouring oxygen.

The adaptation works on frequency bins of width 1/(`segment` × `timestep`). At 0.25 fs, the default 256-step segment gives 521 cm⁻¹ bins, so the whole 0–1000 cm⁻¹ translation and libration band gets only two or three couplings. Use longer segments for liquids, run long enough for the couplings to settle, and check the kinetic energy, potential energy and radial distribution functions against [path-integral MD](pimd.md) before relying on either bath. Both baths cost about the same as classical Langevin MD: 0.99× for `QTB` and 1.13× for `AdaptiveQTB` on an A100.
