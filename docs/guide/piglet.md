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
