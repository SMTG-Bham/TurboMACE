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
Single-device runs can resume at any step, including midway through the first noise segment. Pass the
endpoint atoms and keep the same thermostat, seed, temperature, timestep, structure ID and centre-of-mass
setting. ASE trajectory files preserve the endpoint record. A domain-decomposed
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

An independent check uses the native `pimd` driver with this same pair potential, PILE, a Cayley free-ring
step and BCOCB splitting. The distance distribution uses the physical positions of both atoms on each
bead. The following comparison used eight PIMD walkers, 3,008 steps of 0.5 fs and a half-run discard.
The longer adaptive-bath run used 48 pairs, a 512-step segment, cutoff 2,200 cm⁻¹ and friction 0.010 fs⁻¹.

| Method | High kinetic (meV) | Low kinetic (meV) | Potential (meV) | P(r < 0.3 Å) |
| --- | ---: | ---: | ---: | ---: |
| PILE, 64 beads | 42.62 ± 0.36 | 21.69 ± 0.12 | 64.01 ± 0.51 | 0.532 ± 0.006 |
| PILE, 128 beads | 43.38 ± 0.18 | 21.88 ± 0.27 | 64.93 ± 0.41 | 0.526 ± 0.006 |
| QTB | 35.28 ± 0.26 | 30.06 ± 0.25 | 64.29 ± 0.43 | 0.463 ± 0.004 |
| Adaptive QTB | 41.87 ± 0.41 | 23.00 ± 0.50 | 63.96 ± 0.77 | 0.554 ± 0.007 |

The 128-bead kinetic and potential energies agree with the converged primitive trace above within
one standard error. Feedback removes much of the mode-to-mode kinetic energy transfer, but it also
raises the probability of short separations above the reference. Treat the remaining structural
bias and mode-energy errors as limitations for this coupled potential. A second run (seed 83,
cutoff 3,000 cm⁻¹ and rate 0.3) gives 43.49 ± 0.39 and 22.38 ± 0.46 meV for the two kinetic
energies and 64.23 ± 0.74 meV for the potential, all within two standard errors of the quantum
values. Its probability of a separation below 0.3 Å remains high at 0.565 ± 0.008. Agreement of
the energies alone can therefore hide a bias in the distribution.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.qtb_anharmonic \
  --pimd-beads 64 128 --pimd-steps 3008 --steps 65536 --seed 31 \
  --friction .01 --segment 512 --cutoff 2200 --rate .2 --memory .7
```

The benchmark's optional `--position-correction` tests a prediction from the harmonic
response at finite friction. It adjusts the random-force spectrum until an oscillator
at each active frequency bin has the target position variance. The calculation uses
the actual staggered timestep and finite noise filter. Summing its discrete impulse
response by a two-dimensional Lyapunov equation gives the finite-step counterpart of
equation 10 in the supplementary information of Mauger et al. The correction uses
only the temperature, friction, timestep and filter. The coupled pair and its PIMD
reference enter after the spectrum has been fixed.
[Mauger et al. (2021), supplementary information](https://doi.org/10.1021/acs.jpclett.1c01722.s001)

With the seed-83 settings above this correction moved P(r < 0.3 Å) from 0.565 ± 0.008
to 0.554 ± 0.008. At 0.5 Å it moved the probability from 0.912 ± 0.003 to
0.906 ± 0.003, against the quantum value 0.926. The potential was 65.56 ± 0.80 meV.
Correcting the finite-friction harmonic response leaves significant anharmonic
structural errors in this test, so the option is confined to the benchmark.

The `--harmonic-control` option repeats each trajectory with the interaction switched off,
using the same initial state and random stream. The uncoupled quantum probability
$P(r < 0.3\,\text{Å})$ is 0.52316 from the Maxwell distribution of two independent
harmonic positions. Coupling the oscillators raises it by only 0.00138 in the diagonalization.
The JSON reports the error in the uncoupled observable and the error in the change induced by
coupling, each with a standard error across independent replica pairs.

| Bath | Error in uncoupled probability | Error in coupling-induced change |
|---|---:|---:|
| QTB | +0.0199 ± 0.0060 | −0.0690 ± 0.0067 |
| Adaptive QTB | +0.0382 ± 0.0094 | −0.0496 ± 0.0096 |
| Position-corrected adaptive QTB | +0.0288 ± 0.0094 | −0.0467 ± 0.0098 |

These 16,384-step trajectories discarded the first 16 adaptation blocks. The two errors
have opposite signs, so the coupled probability alone can appear accurate at this run length.
The longer trajectories above also show sensitivity to adaptation time. The paired errors
describe replica sampling at the specified duration and exclude equilibration bias.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.qtb_anharmonic \
  --steps 16384 --replicas 48 --seed 83 --friction .01 --segment 512 --cutoff 3000 \
  --rate .3 --memory .7 --harmonic-control --position-correction
```
