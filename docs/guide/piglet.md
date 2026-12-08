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

A checkpoint includes the fit and auxiliary momenta. Use the same fit to resume. Compare static position averages and centroid-virial kinetic energy with ordinary PILE sampling at increasing bead count. Isotope estimators and real-time correlations require their own validation. For RPMD or TRPMD, prepare canonical paths. [PIGLET method](https://doi.org/10.1103/PhysRevLett.109.100604)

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
