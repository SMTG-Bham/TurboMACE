# Path-integral molecular dynamics

Use `pimd` to sample nuclear quantum equilibrium properties. Each physical atom becomes a ring of `beads` copies. A single bead gives the classical limit. Increase the bead count until the observable you need converges at your temperature.

## Sample an isolated molecule

Use a water-compatible potential. For this example, convert [MACE-OFF23 small](https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model) with `turbomace-export MACE-OFF23_small.model -o water.tmace`. The example starts from independently drawn free-ring internal modes and records centroids every 20 integration steps.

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

Times, including `discard`, are in fs. Choose equilibration and production lengths from the time series and its uncertainty. Compare independent walkers, then repeat at a higher bead count and a smaller timestep. Input structures must be isolated or fully periodic. A slab example uses a fully periodic cell with vacuum padding and a compatible model. Pressure control requires full periodicity and a supported CPU or CUDA potential. The driver draws bead momenta from its seed. Supply isotope masses through ASE or the `masses` argument.

## Read the results

| What you need | Where to find it |
| --- | --- |
| Final centroid geometry and final bead positions | `result.atoms` and `result.beads`, shape `(beads, atoms, 3)` for the latter |
| Potential or quantum kinetic energy | `result.log["potential"]` and `result.log["kinetic_cv"]` in eV |
| Centroid or all-bead position time series | Set `trajectory_interval`. Use `beads_in_trajectory=True` to save all beads for position observables. |
| Periodic pressure and stress | Set `log_stress=True` on fully periodic walkers. Read `pressure_cv` and `stress_cv_xx` through `stress_cv_xy` in GPa from the log. |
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
| Reduce the cost of dispersion | Import `Contraction` from `turbomace.pimd.forces`. Use `contraction=Contraction(full, beads=...)` to evaluate the difference between a full and a base potential on fewer beads for a fixed cell. Compare with all-bead results. |
| Fit a classical model to centroid forces | Follow [Centroid force matching for water](pimd-coarse-graining.md). |
| Bias a centroid or sample rare events | Use `umbrella` for windows or `rpmd_rate` for equilibrium and shooting stages. Use `instanton_rate` for semiclassical rates and `instanton_splitting` for ground-state tunnelling splittings. |

For PLUMED centroid biases and the required runtime, umbrella windows, isotopes, kinetic isotope effects and cross-replica analyses, see the [worked PIMD examples](https://github.com/SMTG-Bham/TurboMACE/tree/main/examples/pimd) and their script help. Run directories are supported by `isotope_fep`, `quantum_excess_free_energy` and `kinetic_isotope_effect`. On applicable isotope runs you can change the checkpoint interval when resuming.

The [PIMD API](../reference/modules/pimd.rst) describes constraints, constant-pressure sampling, estimators, biases and restart compatibility. The repository includes runnable examples for [classical versus quantum water, isotope substitution, spectra and umbrella sampling](https://github.com/SMTG-Bham/TurboMACE/tree/main/examples/pimd).

## Use a PLUMED centroid bias

Install the PLUMED Python bindings and matching kernel library. Set `PLUMED_KERNEL` to the kernel path if the default discovery cannot find it. Supply one compatible PLUMED input file per walker. A single path is valid for a single walker. The bias acts on the centroid. When a supported centroid barostat is active, its pressure uses the bias virial as well as the model virial. Check the [umbrella and restart example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/umbrella_restart.py) and the [PLUMED installer](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/install_plumed.sh).

## Replica exchange

Pass `exchange=ReplicaExchange(interval=100)` to `pimd` for a temperature ladder or to `umbrella` for window exchange. Import `ReplicaExchange` from `turbomace.pimd`. Each exchange group needs the same atoms, masses and cell. Each walker keeps its temperature or window and logs the configurations it receives. Check acceptance and the uncertainty of the target observable.

In the independent 48-ladder confirmation for a 15-window double well, the ratio of MBAR barrier standard errors with and without exchange was 0.79 (paired-bootstrap 95% interval 0.63–1.01) at equal force cost. Reproduce it with `python -m bench.pimd_exchange --gated --n-windows 15 --groups 48 --seed 3626`.

## Driving i-PI with TurboMACE forces

To use an i-PI integrator, start the server with a Unix socket named `driver`, then start a TurboMACE client in another terminal. The structure supplies the species in i-PI atom order.

```bash
turbomace-ipi --model model.tmace --structure init.xyz --unix driver --device cpu
```

The client handles one bead per request. Native PIMD can batch all beads of a walker, so compare the two workflows with their actual socket and batching overheads. The [i-PI API](../reference/modules/ipi.rst) covers the socket client.
