# Compare classical and quantum water

How much kinetic energy do the nuclei in one water molecule carry at 300 K? Use one bead for classical dynamics and 16 beads for a path-integral simulation. Both runs use the same potential. Download [MACE-OFF23 small](https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model) and export it once.

```bash
turbomace-export MACE-OFF23_small.model -o water.tmace
```

```python
from ase.build import molecule
import turbomace as tm
from turbomace.pimd import PILE, pimd

water = molecule("H2O")
model = tm.load("water.tmace", device="cpu")
for beads in (1, 16):
    run = pimd(water, model, beads=beads, temperature=300,
               timestep=0.25, steps=4000, seed=7, init="free",
               thermostat=PILE(tau=100))
    if run.failed:
        raise RuntimeError(f"{beads}-bead simulation stopped early")
    field = "kinetic_md" if beads == 1 else "kinetic_cv"
    mean, error, _ = run.mean(field, discard=250)
    print(f"{beads:2d} beads  {field} = {mean:.3f} ± {error:.3f} eV")
    if beads > 1:
        corrected, se, _ = run.mean(field, discard=250, reweight="ti")
        print(f"Reweighted kinetic energy = {corrected:.3f} ± {se:.3f} eV")
        print(f"Shift from reweighting = {corrected - mean:+.3f} eV")
```

The one-bead run measures kinetic energy from the nuclear momenta (`kinetic_md`). For three unconstrained atoms the classical average is $3 N k_B T / 2$, about **0.116 eV**. The 16-bead run estimates quantum kinetic energy from the forces and bead positions (`kinetic_cv`). Expect a higher value because water's vibrations retain zero-point motion.

Sixteen beads make the example inexpensive but can underestimate the kinetic energy by much more than
its sampling error. The reweighted estimate uses the same run. Compare the shift with the error bars,
then repeat at 32 beads to check convergence. The [bead count guide](../guide/pimd.md#choose-a-bead-count)
explains how to choose a starting value and check the reweighting.

Each run lasts 1 ps. The printed mean and standard error exclude the first 250 fs. To check convergence, increase the bead count and sampling time. The [eight-replica water example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/classical_vs_pimd.py) shows how to batch independent molecules and measure how far the hydrogen beads spread. See the [PIMD guide](../guide/pimd.md) for trajectories and estimators.
