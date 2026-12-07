# Static sampling with fitted GLE and PIGLET thermostats

Choose the fit in the GLE4MD generator for the intended temperature, bead count and
frequency range. Export the **i-PI XML** thermostat section. The matrix units and
ordering in that format determine the Ornstein–Uhlenbeck step in each real normal
mode. A is the drift and C is the covariance of the mass-scaled extended momenta.
C in kelvin already includes the factor of P. The direct constructor takes
`A[P,d,d]` in fs⁻¹ and `C[P,d,d]` in kelvin for one physical and d−1 auxiliary
momenta per Cartesian component. [GLE4MD parameter generator](https://gle4md.org/matrix.html)

Without a browser, `python -m bench.piglet_xml` writes the same PIGLET section from the GLE4MD library files
(`library/piglet/pigle-<P>_<hw/kT>_8_t.[ac]` and the centroid's `library/optimal/kh_8-<decades>.a` in
github.com/lab-cosmo/gle4md, branch `gh-pages`) with the generator's scaling. They are not distributed with
TurboMACE; the module docstring gives the download and the command for the six-bead 300 K fit used below. Its
harmonic ratios in the next section agree with the table to within 2e-6. With `--quantum` it writes the
generator's single-bead quantum thermostat (`library/quantum/qt-<hw/kT>_<Ns>.[ac]`) for `GLE.from_xml` below.

```python
from turbomace.pimd import PIGLET, pimd

thermostat = PIGLET.from_xml("water-6beads.xml", temperature=300)
result = pimd(atoms, model, beads=6, temperature=300, thermostat=thermostat,
              steps=10000, timestep=0.1, checkpoint_dir="water-piglet",
              checkpoint_interval=1000)
```

With a full i-PI input, the reader can take the fit temperature from the ensemble
temperature in kelvin. Verify that the file was generated for that temperature.
A checkpoint saves all auxiliary momenta and the fit; a changed fit is rejected.
For nearly deterministic modes, the propagator integrates the continuous noise
covariance over the timestep. This preserves weak fluctuations when subtracting two
stationary covariances would lose precision. A mode with zero diffusion receives
an exactly deterministic update.
The conserved-energy diagnostic includes the auxiliary kinetic energies and the
heat exchanged by the entire thermostat. The logged instantaneous temperature
measures physical momenta and can differ from the nominal bath temperature.

PIGLET fits target static position averages and the centroid-virial kinetic energy
with fewer beads. Check your observable against increasing bead counts or an
ordinary PILE reference. Multi-bead correlations used by isotope estimators
and dynamical correlation functions require separate sampling. RPMD and TRPMD
require canonically prepared paths. [Ceriotti and Manolopoulos (2012)](https://doi.org/10.1103/PhysRevLett.109.100604)

At one bead use a **single-bead quantum thermostat** fit for the desired temperature
and frequency range. The same exact GLE propagator is available in classical MD:

```python
from turbomace.md import GLE, MD, NVT

bath = GLE.from_xml("quantum-bath.xml", temperature=300)
md = MD(model, ensemble=NVT(bath), timestep=0.1)
result, = md.run([atoms], steps=10000, temperature=300)
```

For this single-bead fit, the physical momenta give the kinetic-energy estimate.
Check for zero-point energy leakage in anharmonic systems. The P=1 centroid-virial
formula yields classical equipartition. [Ceriotti et al. (2009)](https://doi.org/10.1103/PhysRevLett.103.030603)

Against path integrals (#135): the GLE4MD strong-coupling fit `qt-20_6` at 300 K (`python -m bench.piglet_xml
--quantum`) reproduces its exact harmonic fluctuations in `turbomace.md` (a 1000 cm⁻¹ trap gives 1.07 of the quantum
kinetic energy, as the exact finite-step analysis of `bench.pimd_gle_harmonic` predicts for this fit). In 32-molecule
liquid water (MACE-OFF23 small, eight 3 ps walkers at 0.1 fs, `bench/qt_gle_water.py`) it gives a kinetic energy of
304.3 ± 2.4 meV per molecule against 370.5 ± 0.4 from 64-bead Trotter path integrals on the same box (−18%), and a
potential energy 87 ± 3 meV per molecule lower (at 0.25 fs: −20% and 97 meV per molecule). The quantum thermostat is therefore a
qualitative correction for this water model, not a replacement for path integrals. The run is archived in
`bench/baselines/pimd-water-schemes-a100-2026-11-27/qt-gle-water-300K.json`.

## Harmonic qualification

`python -m bench.pimd_gle_harmonic water-6beads.xml --temperature 300` computes
the stationary covariance of the full discrete OBABO step, including all auxiliaries,
using the same GLE propagator as the sampler. For the 300 K, six-bead GLE4MD PIGLET
fit (eight auxiliaries, ħω/kT up to 20, centroid OPT(H) over four decades up to
4000 cm⁻¹) at 0.1 fs the ratios to the exact quantum values are:

| Harmonic oscillator (cm⁻¹) | Position variance / exact | Centroid-virial kinetic energy / exact |
| ---: | ---: | ---: |
| 100 | 1.000009 | 1.000008 |
| 500 | 1.000045 | 1.000029 |
| 1,000 | 1.000193 | 1.000157 |
| 2,000 | 0.999810 | 0.999736 |
| 3,600 | 1.002640 | 1.002506 |

These are harmonic results for this fit.
[Original parameter library](https://github.com/lab-cosmo/gle4md/tree/gh-pages/library/piglet)

Single-device NVT with GLE saves the auxiliary momenta and accumulated heat in
`result.atoms` when using the default noise or `noise="hash"`. The endpoint can
also be saved and read back with an ASE `.traj` file. Continue with
`md.run(result.atoms, first_step=result.steps, steps=additional_steps, temperature=300)`
using the same fit, seed, structure ID and physical settings.

## Water comparison

From the repository root, the following runs six-bead PIGLET, Trotter, Eco and
Suzuki–Chin against a 64-bead Trotter/PILE reference on the same liquid-water
box. It also gives the Takahashi–Imada reweighted estimates from Trotter.
Supply the GLE4MD i-PI XML fitted for six beads and 300 K.

```sh
python examples/pimd/eco_water.py --piglet-xml water-6beads.xml --temperature 300 \
  --beads 6 --reference 64 --suzuki-chin --timestep 0.1 --out water-comparison.json
```

Several fits can be given at once (`--piglet-xml 6t.xml 6k.xml 8k.xml`, with their bead counts in
`--beads`): they share the reference and the Trotter, Eco and Suzuki–Chin runs, and fits at one bead count
share the noise seed. A saved sweep resumes with more fits; each PIGLET run is keyed by the fit's SHA-256.
The benchmark checks the bead count and physical temperature against the fit's
mode count and thermal centroid covariance. It also checks the ensemble
temperature if the XML declares one in kelvin. The PIGLET result includes the
XML's SHA-256, bead count, temperature and auxiliary dimension. Compare the
mean potential and centroid-virial kinetic energies, their differences with
sampling errors, RDFs and the time per effective energy sample. The PIGLET
bead spread is a diagnostic of internal correlations.

On an A100 with MACE-OFF23 small (fp32), 32 waters at 300 K and eight walkers of 3 ps at 0.1 fs (first ps
discarded), with the fit rebuilt by `bench.piglet_xml`, the six-bead runs compare with 64-bead Trotter/PILE
(#135) as follows, in meV per molecule, with the 64-bead reference at K_cv = 369.0 ± 0.3:

| Six beads | ΔV | ΔK_cv | O–H / H–H RDF error | ms/step |
| --- | ---: | ---: | ---: | ---: |
| Trotter (PILE) | −100.3 ± 2.0 | −101.4 ± 0.5 | 0.115 / 0.066 | 4.2 |
| Eco | −80.1 ± 1.5 | −84.6 ± 0.5 | 0.117 / 0.070 | 4.2 |
| PIGLET | −2.2 ± 1.5 | −7.7 ± 0.7 | 0.018 / 0.017 | 5.3 |

The 64-bead reference took 40.2 ms/step. PIGLET recovers the potential within its errors and 98% of the
centroid-virial kinetic energy, against 73% for six-bead Trotter, at an eighth of the reference's cost per step.
The remaining kinetic-energy deficit of 7.7 meV per molecule is resolved, so six beads do not meet a 1% kinetic-energy target for
this model. The report is archived in `bench/baselines/pimd-water-schemes-a100-2026-11-27/water-piglet-300K.json`.

The GLE4MD library also has 300 K fits for 8 and 12 beads (`pigle-8_20_8_t`, `pigle-12_20_8_t`, same centroid
matrix), built with the same command (`--beads 8` or `12`). In the same setup, each against its own 64-bead
reference (29 November, `bench/baselines/pimd-water-schemes-a100-2026-11-29/water-piglet-{8,12}-300K.*`):

| PIGLET beads | ΔV | ΔK_cv | O–H / H–H RDF error | ms/step |
| ---: | ---: | ---: | ---: | ---: |
| 6 (above) | −2.2 ± 1.5 | −7.7 ± 0.7 | 0.018 / 0.017 | 5.3 |
| 8 | −0.9 ± 1.5 | −6.1 ± 0.7 | 0.025 / 0.023 | 6.1 |
| 12 | +5.3 ± 1.6 | −2.0 ± 0.5 | 0.045 / 0.024 | 8.2 |

More beads shrink the kinetic-energy deficit, but neither fit meets the criterion that both energies agree within
two combined errors: 8 beads miss in K_cv, and 12 beads miss in both (the potential now lies above the reference).
The 64-bead reference is itself low by about 2.3 meV/molecule in K_cv and 2.7 in V against 128 beads (measured at
0.25 fs, see the {doc}`Suzuki–Chin comparison <suzuki-chin>`), so against a converged reference the K_cv deficit
is roughly 10, 8 and 4 meV/molecule at 6, 8 and 12 beads (an estimate, since the timesteps differ). PIGLET
reaches 97-99% of K_cv at 6-12 beads. The two 64-bead references at 0.1 fs here (K_cv 369.15 ± 0.32) and on
27 November (369.02 ± 0.35) used the same seed and settings but are not bit-identical; they agree within errors.

For a prepared periodic structure, including ice, pass `--structure ice.traj`. The sweep assigns each
hydrogen to its nearest oxygen in the periodic cell and excludes intramolecular RDF pairs. In a skewed
cell it bins distances up to half the shortest cell height. With `--out`, rerunning the command skips
completed cases. Add `--checkpoint-interval 1000` to resume the current case as well. Its observables
use the full saved trajectory. Its timing fields are left empty because the duration of the interrupted
process is unknown.
