# Suzuki–Chin path integrals

The fourth-order Suzuki–Chin action is an alternative to the default Trotter action for equilibrium sampling. Choose an even number of beads, a fixed cell, unconstrained atoms and full-bead forces. Stress logging, replica exchange, centroid bias and contraction are unavailable with this action. The extra work per step comes from force evaluations at small displacements on either side of each odd bead. [Method and estimators](https://doi.org/10.1063/1.4971438)

```python
from ase.build import molecule
from turbomace.pimd import pimd

water = molecule("H2O")
run = pimd(
    water, "water.tmace", beads=16, path_integral="suzuki-chin",
    temperature=300, timestep=0.25, steps=4000, fd_epsilon=0.001,
    trajectory_interval=20, beads_in_trajectory=True,
)
mean, error, _ = run.mean("potential", discard=250)
physical_positions = run.trajectory[:, ::2]  # even beads, indexed from zero
```

Use the even beads for position observables such as radial distribution functions. `potential` and the final `run.energy` use the even-bead potential operator. `kinetic_cv` includes the explicit mass derivative of the fourth-order action. `kinetic_op` is the operator estimate. These estimators can differ at finite bead count.

## Check convergence

`fd_epsilon` sets the maximum finite-difference displacement in Å per bead and walker. Vary it, particularly with fp32 potentials. Compare both potential and kinetic energy with an independent high-bead Trotter reference, including uncertainties and wall time at the same accuracy. The [water comparison script](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/eco_water.py) runs the sweep from the repository root.

```bash
python examples/pimd/eco_water.py --model water.tmace --suzuki-chin --out water-sc.json
```
