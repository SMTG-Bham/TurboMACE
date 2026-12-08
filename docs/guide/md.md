# Molecular dynamics

Run one ASE structure or a batch with `MD`. This example uses a copper potential, a 1 fs timestep and a Langevin thermostat at 300 K.

```python
from ase.build import bulk
from turbomace.md import Langevin, MD, NVT

atoms = bulk("Cu", cubic=True) * (3, 3, 3)
simulation = MD(
    "model.tmace", ensemble=NVT(Langevin(friction=0.01)),
    timestep=1.0, seed=7, noise="hash", trajectory_interval=50,
)
result = simulation.run(atoms, temperature=300, steps=1000)
if result.failed:
    raise RuntimeError(f"Simulation stopped at step {result.steps}")
print(result.energy, result.log["temperature"][-1])  # eV, K
```

Passing a list returns one result per structure in input order. Existing ASE momenta supply initial velocities. For structures without momenta, the driver draws them at the starting temperature. Set `structure_ids` in `run` to keep walker identities across batches.

## Choose an ensemble

| Goal | Ensemble |
| --- | --- |
| Check energy conservation at fixed volume | `NVE()` |
| Sample at fixed volume and temperature | `NVT(Langevin(friction=0.01))` or `NVT(Bussi(tau=100))` |
| Sample a fully periodic cell at fixed pressure | `NPT(Bussi(tau=100), CRescale(pressure=0.0, compressibility=0.006, tau=500))` |

Import ensemble components from `turbomace.md`. Thermostat times are in fs, Langevin friction in fs⁻¹, barostat pressure in GPa and compressibility in GPa⁻¹. For a temperature ramp, import `Ramp` from `turbomace.md` and pass `temperature=Ramp(300, 600, steps=1000)` to `run`. For constrained systems, see [Constraints and restraints](constraints.md).

## Logs and trajectories

`result.atoms` holds the final positions, velocities and calculator. `result.log` contains energy, kinetic energy, temperature and step. Fully periodic systems also report pressure and volume. A fixed-cell run with `trajectory_interval` saves unwrapped positions in `result.trajectory` and their step numbers in `result.trajectory_steps`.

## Continuing a run

For the hash-noise Langevin example above, continue from the returned momenta and the absolute step number. Each call to `run` takes the number of **additional** steps.

```python
continued = simulation.run(
    result.atoms, temperature=300, steps=1000, first_step=result.steps,
)
```

Keep the seed, timestep, ensemble and structure IDs. With `noise="torch` the random stream restarts on each call. For eligible single-device continuations use `noise="hash`. Some components, including Nosé–Hoover chains and MTK barostats, also have internal state beyond the atoms. Domain-decomposed trajectories use their own checkpoints. For replica exchange use constant targets. A ramp with distinct endpoints and the GLE/QTB family are unsupported in exchange runs. See [Split independent structures across GPUs](multi-gpu.md) and the [MD API](../reference/modules/md.rst) for replica exchange, trajectory output and other ensembles.

## Fixed-composition swap Monte Carlo

For an unconstrained mixture with at least two elements, `SwapMonteCarlo` proposes exchanges of unlike atoms at fixed composition. Set `md_steps` to alternate swaps with fixed-cell Langevin dynamics.

```python
from ase.build import bulk
from turbomace.md import SwapMonteCarlo

salt = bulk("NaCl", "rocksalt", a=5.64) * (2, 2, 2)
sampler = SwapMonteCarlo("salt.tmace", seed=7)
sample = sampler.run(salt, temperature=300, cycles=20, swaps_per_cycle=10, md_steps=5)
print(sample.accepted, sample.attempts)
```

## CUDA integration settings

Eligible CUDA runs capture integrator steps, including supported combinations of Langevin, Bussi, Berendsen, Nosé–Hoover chain and the CRescale, Berendsen or Langevin-piston barostats. Eligibility depends on the components, model and constraints. A Monte Carlo barostat can use speculative chunks with fewer host checks. See [configuration](../reference/configuration.md) for `TM_MD_GRAPH`, `TM_MD_MC_CHUNKS` and diagnostics.
