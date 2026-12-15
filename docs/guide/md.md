# Molecular dynamics

Use `MD` to run molecular dynamics for one structure or a batch of structures on the same model. You choose the ensemble (NVE, NVT or NPT) by combining a thermostat and, at constant pressure, a barostat.

## Run a simulation

This example runs 1000 steps of a 108-atom copper crystal with a 1 fs timestep and a Langevin thermostat at 300 K. The model must contain copper.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import Langevin, MD, NVT

model = tm.load("model.tmace", device="cuda", precision="fp32")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)

simulation = MD(
    model, ensemble=NVT(Langevin(friction=0.01)),
    timestep=1.0, seed=7, noise="hash", trajectory_interval=50,
)
result = simulation.run(atoms, temperature=300, steps=1000)
if result.failed:
    raise RuntimeError(f"Simulation stopped at step {result.steps}")
print(result.energy, result.log["temperature"][-1])  # eV, K
```

Without a GPU, load the model with `device="cpu"`. A `.tmace` path also works in place of `model`; it is then loaded on the CPU in fp64 unless you pass `device` and `precision` to `MD`.

`timestep` is in fs and `temperature` in K. If the input structure has momenta, they supply the initial velocities. Otherwise the driver draws Maxwell–Boltzmann velocities at the target temperature from `seed`. `noise="hash"` makes the thermostat's random numbers depend only on the seed, atom and step, so a later call can continue the same run (see below). The input `atoms` is not modified.

Pass a list of structures to run them together; you get one result per structure in input order. `temperature` can be one value or one per structure. `structure_ids` in `run` gives each structure the same initial velocities in another call or batch split.

`result.failed` is set when a structure becomes unstable (non-finite energy or forces, or an atom moving more than 10 Å in one step) or does not fit in device memory. A failed structure returns its input geometry.

## Choose an ensemble

| Goal | Ensemble |
| --- | --- |
| Check energy conservation at fixed volume | `NVE()` |
| Sample at fixed volume and temperature | `NVT(Langevin(friction=0.01))` or `NVT(Bussi(tau=100))` |
| Sample a fully periodic cell at fixed pressure | `NPT(Bussi(tau=100), CRescale(pressure=0.0, compressibility=0.006, tau=500))` |

Import ensemble components from `turbomace.md`. Thermostat times are in fs, Langevin friction in fs⁻¹, barostat pressure in GPa and compressibility in GPa⁻¹. The default ensemble is `NVT(Langevin(friction=0.01))`.

Other thermostats include `Berendsen`, `Andersen`, `GJF` and `NoseHooverChain`. Other barostats include `BerendsenBarostat`, `LangevinPiston`, `MonteCarloBarostat` and the Martyna–Tobias–Klein `IsotropicMTK`, `MTK` and `MaskedMTK`. For coloured-noise thermostats that approximate nuclear quantum effects, see [Quantum thermal baths](quantum-thermal-bath.md) and [Fitted GLE and PIGLET thermostats](piglet.md).

For a temperature ramp, import `Ramp` from `turbomace.md` and pass `temperature=Ramp(300, 600, steps=1000)` to `run`. The target moves linearly from 300 K to 600 K over 1000 steps. For constrained systems, see [Constraints and restraints](constraints.md).

## Logs and trajectories

`result.atoms` holds the final positions and velocities, with a calculator holding the final energy and forces. Positions are not wrapped into the cell.

`result.log` is a NumPy structured array with one row every `log_interval` steps (default 10) and at the last step. Its fields are `step`, `energy` (potential, eV), `kinetic` (eV), `temperature` (K), `pressure` (GPa), `volume` (Å³), `conserved` (eV) and `target_temperature` (K). Pressure and volume are NaN unless the structure is periodic in all three directions. `conserved` adds the thermostat and barostat energy to the total energy, so it should stay constant for `NVE()` and Nosé–Hoover chains. Pass `log_stress=True` to `MD` to add the 3×3 `stress` tensor in GPa.

With `trajectory_interval=N`, `result.trajectory` holds the positions every N steps as an array of shape (frames, atoms, 3) in Å. `result.trajectory_steps` gives each frame's step number. Frames store positions only, not the cell.

## Continuing a run

To continue the example above, pass the returned atoms and the number of steps already completed. `steps` is the number of **additional** steps.

```python
continued = simulation.run(
    result.atoms, temperature=300, steps=1000, first_step=result.steps,
)
```

Reuse the same `MD` object, or one with the same seed, timestep, ensemble and `structure_ids`. With `noise="hash"`, the stateless thermostats (`Langevin`, `Bussi`, `Berendsen`, `Andersen` and `GJF`) reproduce one unbroken run to rounding. With `noise="torch"`, the random stream restarts on each call and repeats the first call's noise. Nosé–Hoover chains, barostat momenta and Monte Carlo step sizes restart with each call. `first_step` is unavailable with replica exchange and with `domains`; a `domains` run continues from its checkpoints instead (see [Simulate very large systems](large-systems.md)).

## Exchange temperatures between replicas

Replica exchange runs copies of a structure at a ladder of temperatures in one batch. Every `interval` steps it tries to swap the temperatures of neighbouring replicas, which helps them cross energy barriers. This example reuses `model` and `atoms` from the first example.

```python
from turbomace.md import MD, NVT, Bussi, ReplicaExchange

replicas = [atoms.copy() for _ in range(4)]
rex = MD(model, ensemble=NVT(Bussi(tau=100)), seed=7)
results = rex.run(
    replicas, temperature=[300, 350, 410, 480], steps=10000,
    exchange=ReplicaExchange(interval=100),
)
print(results[0].exchange["acceptance"])  # one rate per neighbouring pair
```

Each structure's `target_temperature` log records the temperature it holds. Replicas need the same atoms in the same order, constant positive temperatures and a thermostat. GLE and QTB thermostats are unsupported. Under NPT only `CRescale` and `BerendsenBarostat` are supported. Use `groups` in `ReplicaExchange` to run several independent ladders in one call.

## Fixed-composition swap Monte Carlo

For an unconstrained structure with at least two elements, `SwapMonteCarlo` proposes swaps of unlike atoms at fixed composition and accepts them by the Metropolis rule. Set `md_steps` to alternate each cycle of swaps with fixed-cell Langevin dynamics.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import SwapMonteCarlo

model = tm.load("cuau.tmace", device="cuda", precision="fp32")
alloy = bulk("Cu", a=3.85, cubic=True) * (3, 3, 3)
alloy.symbols[::2] = "Au"

sampler = SwapMonteCarlo(model, seed=7)
sample = sampler.run(alloy, temperature=600, cycles=20, swaps_per_cycle=10, md_steps=5)
print(sample.accepted, sample.attempts, sample.energy)
```

The model must contain copper and gold. `sample.atoms` holds the final configuration. Each block of dynamics draws fresh velocities, so this samples configurations rather than a continuous trajectory.

See the [MD API](../reference/modules/md.rst) for every ensemble and option, and [Split independent structures across GPUs](multi-gpu.md) to spread structures over several GPUs.


## Bias classical dynamics with PLUMED

```python
from turbomace.md import MD, NVT, Langevin, PlumedBias

bias = PlumedBias("plumed.dat", mode="passthrough", backend="auto")
result = MD(model, ensemble=NVT(Langevin()), timestep=0.5).run(
    atoms, temperature=300, steps=1000, bias=bias
)
print(result.model_energy, result.bias, result.energy)
```

Give one trusted input per structure in input order. Independent walkers have separate histories.
The driver calls PLUMED at step zero and once per accepted step. It adds forces before constraint
projection and includes the bias strain in the stress. The `energy` argument in callbacks and
the energy in results and logs include all restraints. `model_energy` is the bare model potential
and `bias` is the PLUMED contribution, both in eV.

| Classical MD configuration | External PLUMED support |
| --- | --- |
| NVE, fixed-target NVT | Independent systems on one device |
| Continuous NPT | Fully periodic cells, including the bias virial |
| Temperature ramps, trial volume moves, replica exchange, HMA, domain decomposition | Rejected before opening files |
| Continuation via `first_step` | Rejected because the step number does not restore action state and cached forces |

The [PIMD guide](pimd.md#use-a-trusted-input-file) explains the input policies and the PIMD
checkpoint procedure. External actions run outside speculative step graphs. If a model evaluation
fails, the surviving systems retain their PLUMED contexts and last accepted bias forces. An interrupted
external update that cannot safely be replayed ends the run.


### Inputs that need the model

In passthrough mode, `ENERGY` is the unbiased potential before constraints. It is available in MD and
one-bead PIMD. When PLUMED requests it, the adapter supplies copies of the matching force and strain
arrays and adds only their changes to the integrator. Coordinate-only steps avoid these copies.
The same broadcast force on every bead cannot describe a restraint on the mean bead potential,
so multi-bead `ENERGY` requests raise an error.

Supply fixed charges in elementary-charge units using `PlumedBias(path, mode="passthrough", charges=q)`.
Use one array in atom order per structure. A total system charge does not define this array. The adapter
cannot differentiate model-predicted charges with respect to positions.

### Overlap with CUDA

Set `backend="native", overlap=True` on the bias to copy positions or centroids to pinned host memory
and run a PLUMED worker during CUDA model inference. This also works in PIMD. Actions requesting
the potential wait for the model. Each result returns before its own force application. Use this
only for actions that can be evaluated before step acceptance with side effects confined to update.
Leave overlap off for unqualified modules and benchmark the full step before enabling it for production.
For a short restraint the cost of dispatching a worker may exceed the work it hides.
