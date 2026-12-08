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
