# Path-integral molecular dynamics

Use `pimd` to sample nuclear quantum equilibrium properties. Each physical atom becomes a ring of `beads` copies. A single bead gives the classical limit. Increase the bead count until the observable you need converges at your temperature.

## Sample an isolated molecule

Use a water-compatible potential. The example starts from independently drawn free-ring internal modes and records centroids every 20 integration steps.

```python
from ase.build import molecule
from turbomace.pimd import PILE, pimd

water = molecule("H2O")
result = pimd(
    water, "water.tmace", beads=16, temperature=300, timestep=0.25,
    steps=4000, init="free", thermostat=PILE(tau=100), seed=7,
    log_interval=10, trajectory_interval=20,
)
if result.failed:
    raise RuntimeError(f"Walker stopped at step {result.steps}")
mean, error, inefficiency = result.mean("kinetic_cv", discard=250)
print(mean, error)  # centroid-virial kinetic energy and standard error, eV
```

Times, including `discard`, are in fs. Choose equilibration and production lengths from the time series and its uncertainty. Compare independent walkers, then repeat at a higher bead count and a smaller timestep. Input structures must be isolated or fully periodic. The driver draws bead momenta from its seed. Supply isotope masses through ASE or the `masses` argument.

## Read the results

| What you need | Where to find it |
| --- | --- |
| Final centroid geometry and final bead positions | `result.atoms` and `result.beads`, shape `(beads, atoms, 3)` for the latter |
| Potential or quantum kinetic energy | `result.log["potential"]` and `result.log["kinetic_cv"]` in eV |
| Centroid or all-bead position time series | Set `trajectory_interval`. Use `beads_in_trajectory=True` to save all beads for position observables. |
| Periodic pressure and stress | Set `log_stress=True` on fully periodic walkers. The logged pressure and stress use GPa. |
| Mean across independent walkers | Pass their results to `turbomace.pimd.replica_mean`. |

A list of structures launches independent walkers and returns a result per input. `max_atoms` limits the number of bead-atoms per force call. CPU, CUDA and Metal models support PIMD. Metal evaluates forces on the Apple GPU and advances the ring polymers on the CPU. See [Split independent structures across GPUs](multi-gpu.md) for distributing whole walkers across CUDA devices.

## Checkpoints and restarts

Pass `checkpoint_dir="water-run"` and `checkpoint_interval=500` to save bead positions, momenta, force and thermostat state, logs and frames. Repeat the call with the same physical settings to resume. Increase `steps` to extend the run to a new **total** length. Each independent calculation needs its own checkpoint directory.

## Select a method

| Goal | Entry point |
| --- | --- |
| Reduce finite-bead error in equilibrium sampling | Compare the Trotter baseline with [Suzuki–Chin path integrals](suzuki-chin.md), Eco springs (`path_integral="eco"` with `omega_max` in cm⁻¹), or fitted [PIGLET thermostats](piglet.md). Check the observable at the intended temperature. |
| Compute a velocity spectrum | Call `rpmd(..., method="rpmd")` or `rpmd(..., method="trpmd")` on canonically prepared Trotter paths. PIMD sampling time alone has no real-time interpretation. |
| Change isotope or estimate free energies | Use `masses` for a substitution, `isotope_free_energy` for mass integration, or [Crystal free energies](crystal-free-energy.md) for a localized solid. |
| Reduce the cost of dispersion | Use `Contraction(full, beads=...)` to evaluate the difference between a full and a base potential on fewer beads for a fixed cell. Compare with all-bead results. |
| Fit a classical model to centroid forces | Follow [Centroid force matching for water](pimd-coarse-graining.md). |
| Bias a centroid or sample rare events | Use `umbrella` for windows or `rpmd_rate` for equilibrium and shooting stages. Use `instanton_rate` for semiclassical rates and `instanton_splitting` for ground-state tunnelling splittings. |

The [PIMD API](../reference/modules/pimd.rst) describes constraints, constant-pressure sampling, estimators, biases and restart compatibility. The repository includes runnable examples for [classical versus quantum water, isotope substitution, spectra and umbrella sampling](https://github.com/SMTG-Bham/TurboMACE/tree/main/examples/pimd).

## Replica exchange

Pass `exchange=ReplicaExchange(interval=100)` to `pimd` for a temperature ladder or to `umbrella` for window exchange. Import `ReplicaExchange` from `turbomace.pimd`. Each walker keeps its temperature or window and logs the configurations it receives. Check acceptance and the uncertainty of the target observable.

In the independent 48-ladder confirmation for a 15-window double well, the ratio of MBAR barrier standard errors with and without exchange was 0.79 (paired-bootstrap 95% interval 0.63–1.01) at equal force cost. Reproduce it with `python -m bench.pimd_exchange --gated --n-windows 15 --groups 48 --seed 3626`.

## Driving i-PI with TurboMACE forces

To use an i-PI integrator, start the server with a Unix socket named `driver`, then start a TurboMACE client in another terminal. The structure supplies the species in i-PI atom order.

```bash
turbomace-ipi --model model.tmace --structure init.xyz --unix driver --device cpu
```

The client handles one bead per request. On a single A100, 32-bead water with MACE-OFF23 small in fp64 reached 655 bead evaluations/s through one i-PI client and 40,279/s through a single native walker. The [i-PI API](../reference/modules/ipi.rst) covers the socket client.
