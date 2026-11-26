# Quantum thermal baths

`QTB` and `AdaptiveQTB` apply a coloured random force during the middle velocity update of fixed-temperature
`NVT` dynamics. Each step uses one physical model evaluation. In the weak-friction harmonic limit a mode of
angular frequency $\omega$ has mean energy $\theta(\omega)=\hbar\omega\coth[\hbar\omega/(2k_BT)]/2$.
The low-frequency limit is $k_BT$. At low temperature the high-frequency modes retain zero-point energy.
[Dammak et al. (2009)](https://doi.org/10.1103/PhysRevLett.103.190601)

```python
from turbomace.md import AdaptiveQTB, MD, NVT

bath = AdaptiveQTB(friction=0.002, cutoff=5000, segment=512)
md = MD(model, ensemble=NVT(bath), timestep=0.25, seed=7)
run = md.run(atoms, temperature=300, steps=10000)
continued = md.run(run.atoms, temperature=300, first_step=run.steps, steps=10000)
```

`friction` is in fs⁻¹, `cutoff` in cm⁻¹ and `segment` in MD timesteps. The bath band should include the
vibrations being studied. The Nyquist limit is $1/(2 c\,dt)$ in wavenumbers and the spacing between frequency
bins is $1/(c\,dt\,\mathrm{segment})$, with $c$ in cm/fs. Resolve distinct vibrational bands on that grid.
Check sensitivity to the timestep, cutoff and friction. Finite friction broadens the vibrational modes.

Anharmonic coupling can transfer energy from stiff to soft modes in ordinary QTB. `AdaptiveQTB` estimates
the velocity autocorrelation and velocity–random-force cross spectrum for each atom, pooling its Cartesian
directions. At the end of each segment it adjusts the noise power in each frequency bin to reduce the residual
$\operatorname{Re}C_{vR}-m\gamma_r C_{vv}$. The drag in the equation of motion stays constant. `memory`
sets the weight of the previous spectrum in the running average. `rate` bounds the change in log coupling
per segment. The relative coupling is bounded between 0.01 and 100. Sustained saturation or nonzero residual
indicates that the feedback needs investigation. [Mangaud et al. (2019)](https://doi.org/10.1021/acs.jctc.8b01164)

The `qtb_fdt` log field is the RMS dimensionless residual over atoms and active frequency bins. It is NaN
until the first segment has completed. The single-device endpoint in `result.atoms.info["turbomace_qtb"]["bath"]`
includes `coupling` and `residual` arrays of shape `(atoms, segment//2+1)` for the adaptive bath.
A positive residual increases the noise power. Counter-based white noise is filtered on the device with
overlapping segments. Storage for the filter and adaptive history scales with atoms times segment length.
Single-device continuations use the endpoint atoms with the same thermostat, seed, temperature, timestep,
structure ID and centre-of-mass setting. ASE trajectory files preserve the endpoint record. A domain-decomposed
run stores each atom's bath state alongside its normal checkpoint data.

Isotope trends and equilibrium properties in weakly anharmonic systems are candidate applications. Validate
the target property against PIMD. Strongly anharmonic modes may retain residual leakage and the thermal-bath
trajectory gives approximate dynamics. The water comparison reports correlation-aware potential and kinetic
energies, intermolecular RDFs and elapsed time for each method. Compare several PIMD bead counts with each
other before using their result as a reference. [Mauger et al. (2021)](https://arxiv.org/abs/2102.00289)

```bash
python -m bench.suite qtb-water --model /path/to/MACE-OFF23_small.tmace --device cuda \
    --steps 40000 --discard 10000 --reference-beads 32 64 --output build/qtb-water.json
```

A one-thread CPU timing on the 32-water, fp64 MACE-OFF23 small case used 512 steps at 0.25 fs, a 256-step
noise block and logging every 16 steps. Langevin took 6.13 s, QTB 5.90 s and adaptive QTB 6.12 s.
This short timing covers two adaptive updates. Converged water observables require longer sampling.

## Zero-point leakage in a resonant oscillator pair

Two unit-mass atoms in anharmonically coupled traps exchange energy between vibrations at 700 and 1400 cm⁻¹.
At 80 K the higher-frequency mode should retain roughly twice the kinetic energy of the lower one.
Diagonalizing the coupled Hamiltonian with 12 and 16 oscillator levels per coordinate gave the same energies
to 0.001 meV. A primitive ring-polymer thermal trace at 64, 128 and 256 beads converged toward this result.
At 256 beads all three energies lay within 0.06 meV of the diagonalization result.

| Method | High-mode kinetic (meV) | Low-mode kinetic (meV) | Potential (meV) | Probability of pair separation below 0.3 Å |
|---|---:|---:|---:|---:|
| Quantum reference | 43.36 | 21.87 | 65.09 | 0.525 |
| QTB, 0.002 fs⁻¹ | 32.28 ± 0.96 | 31.95 ± 1.07 | 63.71 ± 1.92 | 0.446 ± 0.014 |
| Adaptive QTB, 0.002 fs⁻¹ | 32.62 ± 1.42 | 29.90 ± 1.15 | 62.22 ± 2.52 | 0.475 ± 0.017 |
| QTB, 0.010 fs⁻¹ | 35.58 ± 0.52 | 29.11 ± 0.47 | 62.09 ± 0.86 | 0.483 ± 0.007 |
| Adaptive QTB, 0.010 fs⁻¹ | 39.51 ± 0.72 | 26.33 ± 0.62 | 63.81 ± 1.13 | 0.513 ± 0.010 |

Energies are per Cartesian direction. Uncertainties are one standard error across 48 independent atom pairs.
At 0.010 fs⁻¹ adaptive feedback increased the high-mode kinetic energy by 3.93 ± 0.51 meV and decreased the
low-mode kinetic energy by 2.77 ± 0.40 meV in paired runs. Leakage remains at both friction settings.
The near-quantum total potential at weak friction coexists with substantial errors in the individual modes.

Run the comparison below to reproduce the energies, four points on the pair-distance cumulative distribution
and the paired errors. Each bath takes 16,384 half-femtosecond steps. The first half is discarded.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.qtb_anharmonic
```
