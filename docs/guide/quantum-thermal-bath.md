# Quantum thermal baths

`QTB` and `AdaptiveQTB` add coloured noise to fixed-temperature NVT dynamics. They approximate quantum mode populations with one model evaluation per step. Use a potential that supports the atoms in your structure.

```python
from ase.io import read
from turbomace.md import AdaptiveQTB, MD, NVT

atoms = read("structure.extxyz")
bath = AdaptiveQTB(friction=0.002, cutoff=5000, segment=512)
md = MD("model.tmace", ensemble=NVT(bath), timestep=0.25, seed=7)
run = md.run(atoms, temperature=300, steps=10000)
continued = md.run(run.atoms, temperature=300, first_step=run.steps, steps=10000)
```

Set `cutoff` in cm⁻¹ to cover the vibrational bands of interest. `segment` counts timesteps in each noise block. Longer blocks give finer frequency resolution. `friction` is in fs⁻¹. Vary friction and timestep to check sensitivity.

## Check for zero-point energy leakage

Anharmonic coupling can transfer too much energy from a stiff vibration to a softer one. `AdaptiveQTB` adjusts the noise spectrum after each segment. `run.log["qtb_fdt"]` reports the residual in the fluctuation–dissipation relation. It becomes available at the end of the first segment. Check mode-resolved observables and compare with a converged [Path-integral molecular dynamics](pimd.md) reference. [Adaptive QTB method](https://doi.org/10.1021/acs.jctc.8b01164)

For continuation, keep the endpoint atoms, thermostat, seed, temperature, timestep, structure ID and centre-of-mass setting. ASE trajectory files preserve the endpoint bath state.

For a reproducible leakage check, run `python -m bench.qtb_anharmonic` from the repository. In its coupled 700 and 1400 cm⁻¹ oscillator pair at 80 K and friction 0.010 fs⁻¹, adaptive feedback raised the high-mode kinetic energy by 3.93 ± 0.51 meV per Cartesian direction and lowered the low-mode energy by 2.77 ± 0.40 meV. These are paired changes from ordinary QTB, with one standard error across 48 pairs. Both baths retained some leakage.

## Liquid water: check against path integrals

In liquid water, neither bath reproduced path-integral MD at the settings tried. The comparison used 32 waters with MACE-OFF23 small (fp32) at 300 K with a 0.25 fs timestep. Runs were 30 ps with the first 5 ps discarded (the 4096-step run 50 ps), and the reference was 64-bead PIMD.

- **`QTB` leaks.** The total kinetic energy is right, but the potential energy is 20–34 meV per molecule too high and the radial distribution functions are washed out.
- **`AdaptiveQTB` restores most of the structure but loses kinetic energy.** With 256- or 1024-step segments the kinetic energy is 8–26% low. With 4096-step segments it is 5% low, but the structure moves back towards plain QTB's.
- **At the defaults the adaptation had not converged.** The kinetic energy was still falling after 10 ps.
- **Stronger coupling can break the liquid.** `friction=0.01` with 256-step segments put about 6 of the 64 protons on a neighbouring oxygen.

The adaptation works on frequency bins of width 1/(`segment` × `timestep`). At 0.25 fs, the default 256-step segment gives 521 cm⁻¹ bins, so the whole 0–1000 cm⁻¹ translation and libration band gets only two or three couplings. Use longer segments for liquids, run long enough for the couplings to settle, and check the kinetic energy, potential energy and radial distribution functions against [path-integral MD](pimd.md) before relying on either bath. Both baths cost about the same as classical Langevin MD: 0.99× for `QTB` and 1.13× for `AdaptiveQTB` on an A100.
