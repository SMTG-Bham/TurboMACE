# Fitted GLE and PIGLET thermostats

PIGLET uses fitted noise and friction matrices for each ring-polymer normal mode. Choose a fit for the temperature, bead count and vibrational frequency range of the system. Export the thermostat in i-PI XML format. [GLE4MD parameter generator](https://gle4md.org/matrix.html)

```python
from ase.io import read
from turbomace.pimd import PIGLET, pimd

water = read("water.extxyz")
bath = PIGLET.from_xml("water-6beads.xml", temperature=300)
run = pimd(
    water, "water.tmace", beads=6, temperature=300, thermostat=bath,
    timestep=0.1, steps=10000, checkpoint_dir="water-piglet",
    checkpoint_interval=1000,
)
print(run.mean("kinetic_cv", discard=250))
```

A checkpoint includes the fit and auxiliary momenta. Use the same fit to resume. Compare static position averages and centroid-virial kinetic energy with ordinary PILE sampling at increasing bead count. Isotope estimators and real-time correlations require their own validation. For RPMD or TRPMD, prepare canonical paths. [PIGLET method](https://pubmed.ncbi.nlm.nih.gov/23005275/)

## Compare timesteps at a fixed fit

In a source checkout, supply the XML files for the desired bead counts.
The water benchmark uses 300 K and checks the centroid covariance of
each fit. The XML matrices remain local.

```bash
python -m bench.pimd water --model water.tmace --device cuda \
    --precision fp32 --walkers 8 --duration-fs 3000 --discard-fs 1000 --sample-fs 20 \
    --piglet-xml water-6beads.xml water-8beads.xml water-12beads.xml \
    --output piglet-timesteps.json
```

The example uses eight 3 ps walkers and samples every 20 fs from
1 ps onwards. The generated box uses seed 0. Each bead count uses
the PIGLET seed from `examples/pimd/eco_water.py`, shared across
timesteps. The JSON records the seeds and fit hashes.

For each fit the reference uses OBABO at 0.1 fs. Two further runs use
BCOCB at 0.25 and 0.5 fs. All three use the exact ring step and the same
observation times. Each fit has its own comparison of the potential,
centroid-virial kinetic energy and intermolecular RDFs. Agreement in a
harmonic check alone does not establish accuracy in liquid water.

## Delay a correction on every bead

Use `Contraction` with the full bead count to apply an expensive correction
every few steps. The small model supplies each inner force. The difference
between the full and small models acts at the outer calls. PIGLET requires
a multibead Trotter ring with the original masses and every bead retained.

```python
from turbomace.pimd.forces import Contraction

p = len(bath.A)
correction = Contraction("water.tmace", beads=p, interval=4)
run = pimd(
    water, "small.tmace", beads=p, temperature=300, thermostat=bath,
    splitting="bcocb", free_ring="exact", timestep=0.5,
    contraction=correction, steps=4000, log_interval=40, trajectory_interval=40,
    checkpoint_dir="water-split", checkpoint_interval=250,
)
```

The example uses a full call every 2 fs. End the run and record energies
and trajectories on multiples of the correction interval. A checkpoint
can fall between two calls. It stores the kick forces separately from the
forces for observables, together with the thermostat auxiliaries.

A stable trajectory may still give biased averages. Fit the small model on
ring snapshots. Compare with full forces every step at the same timestep
and fit, then with a converged ordinary ring. TurboMACE warns when a
PIGLET correction acts less frequently than the inner force.

### Measure the timestep error on a spring

A harmonic oscillator gives a quick check with no simulation noise.
`--correction` is the signed fraction of the physical stiffness supplied by
the expensive correction. The input below represents a small model with
90% of the target stiffness. A global force RMSE does not determine this
fraction for a particular vibration.

```bash
python -m bench.pimd_gle_harmonic water-6beads.xml --temperature 300 \
    --frequencies 500 1600 3700 --timestep 0.5 --splitting bcocb \
    --interval 4 --correction 0.1
```

The two ratios compare position variance and centroid-virial kinetic energy
at the outer calls with the exact quantum values. Repeat with `--interval 1`.
For PILE replace the XML by `--beads 32`. To test Eco springs, use
`--beads 16 --eco 4000 --free-ring cayley`.

### Compare intervals in liquid water

```bash
python -m bench.pimd water --model water.tmace --inner-model small.tmace \
    --piglet-xml water-6beads.xml --beads 32 --eco-beads 16 --omega-max 4000 \
    --device cuda --precision fp32 --walkers 8 --intervals 1 4 \
    --duration-fs 12000 --discard-fs 2000 --sample-fs 20 --output water-intervals.json
```

The study uses BCOCB at 0.5 fs, exact rotations for PIGLET and Cayley
rotations for PILE. It includes ordinary rings at each fitted bead count.
Each group compares with the full model every step on that ring.
`case_minus_trotter` also compares all settings with the ordinary reference
at `--beads`. Results include paired differences in kinetic energy per H and O,
total kinetic and potential energy per molecule, and intermolecular OO, OH
and HH radial distributions. The wall ratios compare equal simulated time.
Assess accuracy and uncertainty before interpreting a gain. Repeat the
command after interruption to reuse completed cases.

[Harmonic and CPU water checks](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/ring-intervals-2026-12-29.md)

## Single-bead quantum thermostat

For a single-bead GLE fit at the target temperature, use `GLE.from_xml` with classical MD. Measure kinetic energy from the physical momenta. Anharmonic coupling can move zero-point energy between modes, so compare against [Path-integral molecular dynamics](pimd.md) for the property of interest.

```python
from turbomace.md import GLE, MD, NVT

bath = GLE.from_xml("quantum-bath.xml", temperature=300)
run = MD("water.tmace", ensemble=NVT(bath), timestep=0.1).run(
    water, steps=10000, temperature=300,
)
print(run.log["kinetic"][-1])  # eV
```

The repository’s [water comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/eco_water.py) can run PIGLET and high-bead Trotter references on the same structure.
