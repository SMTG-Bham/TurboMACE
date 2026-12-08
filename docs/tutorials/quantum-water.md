# Compare classical and quantum water

Convert the MACE-OFF23 small checkpoint using the instructions in the [PIMD guide](../guide/pimd.md) to produce `water.tmace`. Use the same potential and temperature in both calculations.

```python
from ase.build import molecule
import turbomace as tm
from turbomace.pimd import PILE, pimd

water = molecule("H2O")
model = tm.load("water.tmace")
for beads in (1, 16):
    run = pimd(water, model, beads=beads, temperature=300,
               timestep=0.25, steps=4000, seed=7, init="free",
               thermostat=PILE(tau=100))
    if run.failed:
        raise RuntimeError(f"{beads}-bead simulation stopped early")
    field = "kinetic_md" if beads == 1 else "kinetic_cv"
    mean, error, _ = run.mean(field, discard=250)
    print(beads, mean, error)  # bead count, kinetic energy and standard error in eV
```

Discard time is in fs. Compare against a larger bead count and collect independent walkers before drawing a quantitative conclusion. The result for one bead is the classical kinetic energy of the simulated momenta. The many-bead run uses the centroid-virial estimator for quantum kinetic energy.
