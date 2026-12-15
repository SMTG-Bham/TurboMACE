# Path-integral molecular dynamics

Nuclear quantum effects are the changes in energies, structures and isotope behaviour that come from nuclei behaving as quantum particles, through zero-point motion and tunnelling; they matter most for light atoms such as hydrogen. Use `pimd` to include them in equilibrium averages. Each atom becomes a ring of `beads` copies joined by springs, and the mean position of a ring is its *centroid*. One bead gives classical dynamics. Increase the bead count until the observable you need converges at your temperature. For a first walkthrough, see [Compare classical and quantum water](../tutorials/quantum-water.md).

## Sample an isolated molecule

Use a water-compatible potential. For this example, convert [MACE-OFF23 small](https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model) with `turbomace-export MACE-OFF23_small.model -o water.tmace`.

```python
from ase.build import molecule
import turbomace as tm
from turbomace.pimd import PILE, pimd

model = tm.load("water.tmace", device="cpu", precision="fp64")
water = molecule("H2O")
result = pimd(
    water, model, beads=16, temperature=300, timestep=0.25,
    steps=4000, init="free", thermostat=PILE(tau=100), seed=7,
    log_interval=10, trajectory_interval=20,
)
if result.failed:
    raise RuntimeError(f"Walker stopped at step {result.steps}")
mean, error, inefficiency = result.mean("kinetic_cv", discard=250)
print(mean, error)  # quantum kinetic energy and its standard error, eV
```

`PILE` is the path-integral Langevin thermostat, and `tau` is the centroid relaxation time in fs. `init="free"` spreads each ring around its atom as free springs would at the target temperature; the default, `"classical"`, starts every bead on the input position. The run logs every 10 steps and keeps the centroids every 20 steps. `mean` returns the average, its standard error and the statistical inefficiency. Times, including `discard`, are in fs.

Choose equilibration and production lengths from the time series and its uncertainty. Compare independent walkers, then repeat at a higher bead count and a smaller timestep.

Input structures must be isolated or fully periodic. For a slab, pad a fully periodic cell with vacuum and use a compatible model, as in the [slab example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/slab_hydrogen.py). Input momenta are ignored: the bead momenta are drawn from `seed`. Supply isotope masses through ASE or the `masses` argument. ASE `FixAtoms`, `FixCartesian` and `FixCom` constraints are honoured; other constraints raise an error.

## Read the results

| What you need | Where to find it |
| --- | --- |
| Final centroid geometry and final bead positions | `result.atoms` and `result.beads`, shape `(beads, atoms, 3)` for the latter |
| Potential or quantum kinetic energy | `result.log["potential"]` and `result.log["kinetic_cv"]` in eV. `kinetic_cv` is the centroid-virial estimator. |
| Centroid or all-bead position time series | Set `trajectory_interval` and read `result.trajectory`. Use `beads_in_trajectory=True` to save all beads for position observables. |
| Periodic pressure and stress | Set `log_stress=True` on fully periodic walkers. Read `pressure_cv` and `stress_cv_xx` through `stress_cv_xy` in GPa from the log. |
| Mean across independent walkers | Pass their results to `turbomace.pimd.replica_mean(results, "kinetic_cv", discard=250)`. |

A list of structures launches independent walkers and returns a result per input. `temperature` can be one value or one per walker. `max_atoms` limits the number of bead-atoms per force call. CPU, CUDA and Metal models support PIMD. Metal evaluates forces on the Apple GPU and advances the ring polymers on the CPU. See [Split independent structures across GPUs](multi-gpu.md) for distributing whole walkers across CUDA devices.

For constant pressure, pass `barostat=CentroidBarostat(pressure=0.0)` (GPa), imported from `turbomace.pimd`. It needs fully periodic walkers and a CPU or CUDA model.

## Checkpoints and restarts

Pass `checkpoint_dir="water-run"` and `checkpoint_interval=500` to save bead positions, momenta, force and thermostat state, logs and frames. Repeat the call with the same settings to resume. Increase `steps` to extend the run to a new **total** length. A checkpoint written with a different model, ensemble or seed raises `ValueError`. Each independent calculation needs its own checkpoint directory. `read_log(checkpoint_dir, structure_id)` and `read_trajectory(checkpoint_dir, structure_id)` read a walker's files from disk.

## Select a method

| Goal | Entry point |
| --- | --- |
| Reduce finite-bead error in equilibrium sampling | Compare the default Trotter path integral with [Suzuki–Chin path integrals](suzuki-chin.md), economised (Eco) springs (`path_integral="eco"` with `omega_max`, the highest vibrational wavenumber in cm⁻¹), or fitted [PIGLET thermostats](piglet.md). Check the observable at the intended temperature. |
| Approximate quantum effects in ordinary MD at the cost of one bead | Use a [quantum thermal bath](quantum-thermal-bath.md), then check it against a converged PIMD reference. |
| Compute a vibrational spectrum | Call `rpmd(atoms, model, beads=..., method="rpmd")` or `method="trpmd"`. It prepares the starting paths with a thermostatted run and returns centroid correlation functions; pass their `times` and `velocity` to `spectrum`. PIMD sampling time alone has no real-time interpretation. |
| Change isotope or estimate free energies | Use `masses` for a substitution, `isotope_free_energy` (mass integration) or `isotope_fep` (perturbation from one run) for its free energy, or [Crystal free energies](crystal-free-energy.md) for a localised solid. |
| Reduce the cost of dispersion | Import `Contraction` from `turbomace.pimd.forces`. Use `contraction=Contraction(full, beads=...)` to evaluate the difference between a full and a base potential on fewer beads for a fixed cell. Compare with all-bead results. |
| Fit a classical model to centroid forces | Follow [Centroid force matching for water](pimd-coarse-graining.md). |
| Bias a centroid or sample rare events | Use `UmbrellaWindows`, `umbrella` and `umbrella_pmf` for umbrella sampling, or `rpmd_rate` for RPMD rate constants. Use `instanton_rate` for semiclassical rates and `instanton_splitting` for ground-state tunnelling splittings. |

Drivers with several stages (`rpmd`, `rpmd_rate`, `isotope_free_energy`, `isotope_fep`, `quantum_excess_free_energy`, `kinetic_isotope_effect` and `crystal_free_energy`) take `run_dir` instead of `checkpoint_dir`. Call them again with the same arguments to resume.

The [PIMD API](../reference/modules/pimd.rst) describes constraints, constant-pressure sampling, estimators, biases and restart compatibility. The [worked PIMD examples](https://github.com/SMTG-Bham/TurboMACE/tree/main/examples/pimd) cover classical versus quantum water, isotope substitution and kinetic isotope effects, spectra, and umbrella sampling with restarts; run each script with `--help`.

## Use a PLUMED centroid bias

For the default backend install the PLUMED Python binding and a matching kernel library. The [optional native extension](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#optional-plumed-batch-extension) needs only the kernel at run time. If the kernel is not found, pass its path as `kernel=` or set `PLUMED_KERNEL`. Supply one PLUMED input file per walker. A single path is valid for a single walker.

```python
from turbomace.pimd import PlumedBias

result = pimd(
    water, model, beads=16, timestep=0.25, steps=4000,
    bias=PlumedBias("plumed.dat"),
)
```

The bias acts on the centroid. The default `mode="managed"` accepts `UNITS`, `DISTANCE`, `COMBINE`, `RESTRAINT`, `PRINT`, well-tempered `METAD` and `ENDPLUMED`. Give each `FILE` an absolute path. With a centroid barostat, its pressure includes the bias virial as well as the model virial. See the [umbrella and restart example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/umbrella_restart.py) and the [PLUMED installer](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/install_plumed.sh).

### Choose the runtime

MD and PIMD share the same `PlumedBias` class and input files. The following combinations
were tested with PLUMED 2.10.2 on Linux. The installed kernel determines which modules and
custom actions are available.

| Setting | Driver support | File and restart behaviour |
| --- | --- | --- |
| `mode="managed"` | MD and centroid PIMD | Independent files. PIMD can restore HILLS and truncate output to a checkpoint. |
| `mode="passthrough"` | MD and centroid PIMD | PLUMED owns action state. PIMD needs an explicit `restart_step` and restored files. |
| `backend="python"` (default) | CPU and CUDA, both modes | Requires the Python binding. Each walker has one kernel context. |
| `backend="native"` | CPU and CUDA, both modes | Optional compiled batch. One thread by default. Increase `threads` only for thread-safe actions. |
| `backend="auto"` | Both modes | Uses Python if the extension is missing. Kernel and input errors propagate. |
| `overlap=True` | CUDA with native backend | Independent actions safe to evaluate before acceptance. Updates remain synchronous. |
| `ENERGY` and fixed `charges` | Passthrough | Physical potential in classical MD or one-bead PIMD. Fixed charges also work with multiple beads. |
| METAD file walkers | Passthrough | Distinct walker IDs. Coordinate external recovery yourself. |
| MPI METAD, OPES_METAD and GREX | Synchronous PIMD with `PlumedReplicas` | See [coordinated runs](#coordinated-plumed-histories-and-exchange) for the supported combinations. |

Classical MD supports fresh runs only. See the [ensemble table](md.md#bias-classical-dynamics-with-plumed)
and [measured timings](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#external-plumed).
Check `bias.describe()` before a run to see the active backend, input digests, kernel version and API.
Use `bias.versions` for the kernel path. The driver supplies Å, fs, eV, atomic mass units and
elementary charges. PLUMED's `UNITS` line selects the units of the file and printed values.

### Use a trusted input file

Choose `PlumedBias("plumed.dat", mode="passthrough")` to let the installed kernel parse the whole file.
Use this only with trusted inputs. Actions such as `LOAD` can execute code. Relative paths resolve from
the process working directory. Give every independent walker distinct logs and output paths, including
any files created from an `INCLUDE`. TurboMACE can only check obvious top-level collisions.

For a fresh run omit `restart_step`. For example, to extend a PIMD run saved at step 500, first restore
the external files to the matching step using the action's own restart procedure. Pass the original
`checkpoint_dir` and `PlumedBias("plumed.dat", mode="passthrough", restart_step=500)`. TurboMACE
reuses the saved forces and sets PLUMED's restart flag. It neither truncates external files nor repeats
the saved step. The top-level file is checked by digest. Keep included files and other dependencies
consistent too. Consult each action's restart rules before relying on a continued trajectory. For automatic
recovery of the tested METAD histories, use the default managed mode. In particular,
PLUMED 2.10.2 skips deposition on its first update. Resuming a passthrough history immediately
before a scheduled hill can miss the hill. A matching step alone cannot establish exact recovery.


## Replica exchange

Pass `exchange=ReplicaExchange(interval=100)` to `pimd` for a temperature ladder, with one temperature per walker. For window exchange, pass it to `pimd` with a `DistanceRestraint` that has one centre per walker, or to `umbrella` with `UmbrellaWindows.proton_transfer` windows. Import both classes from `turbomace.pimd`. Each exchange group needs the same atoms, masses and cell. Each walker keeps its temperature or window and logs the configurations it receives. `result.exchanges` gives the attempted and accepted swaps between each walker and the next one up its group. Check acceptance and the uncertainty of the target observable.

## Driving i-PI with TurboMACE forces

To use an i-PI integrator, start the server with a Unix socket named `driver`, then start a TurboMACE client in another terminal. The structure supplies the species in i-PI atom order.

```bash
turbomace-ipi --model model.tmace --structure init.xyz --unix driver --device cpu
```

The client handles one bead per request. Native PIMD can batch all beads of a walker, so compare the two workflows with their actual socket and batching overheads. The [i-PI API](../reference/modules/ipi.rst) covers the socket client.


## Coordinated PLUMED histories and exchange

Independent walkers need no MPI setup. For file-based METAD walkers, use PLUMED's
`WALKERS_N`, distinct `WALKERS_ID` values, `WALKERS_DIR` and `WALKERS_RSTRIDE` in
passthrough mode. PLUMED handles polling and writes separate HILLS files. Sharing a file
between independent contexts without these settings is unsafe.

To use MPI, build a separate kernel with the MPI compilers and install mpi4py against the same
MPI implementation. Run these commands in the development environment.

```bash
PLUMED_MPI=1 PLUMED_OPES=1 bash build_tools/install_plumed.sh "$PWD/.conda/plumed-mpi"
export PLUMED_KERNEL="$PWD/.conda/plumed-mpi/lib/libplumedKernel.so"
TM_PLUMED_MPI_KERNEL="$PLUMED_KERNEL" python -m pytest -q tests/pimd/test_plumed_replicas.py
```

Launch with `mpiexec -n 2 python run.py`. Each process owns one complete structure and one
serial PLUMED context. The process communicator connects replica roots. A shared history needs
the same input text on both ranks, such as the following `plumed.dat`. The ranks must share
a filesystem and agree on the model units, atom layout, temperature and step schedule.

```text
UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=10 BIASFACTOR=8 WALKERS_MPI FILE=HILLS
PRINT ARG=d,m.bias FILE=COLVAR
```

```python
from mpi4py import MPI
from turbomace.pimd import PlumedBias, PlumedReplicas

comm = MPI.COMM_WORLD
replicas = PlumedReplicas(comm)
result = replicas.run(
    atoms, model, beads=8, steps=1000, checkpoint_interval=100,
    checkpoint_dir=f"ck-{comm.rank}", state_files=["HILLS"],
    bias=PlumedBias("plumed.dat", mode="passthrough"),
)
```

PLUMED gives each rank its own PRINT suffix. The group verifies checkpoint steps and the
digests of the supplied shared files. To resume, restore those files yourself and specify the
same `restart_step` on every rank. Avoid a checkpoint immediately before a deposition because
the kernel skips deposition on its first update. For OPES, use matching `STATE_WFILE` and
`STATE_RFILE`, align `STATE_WSTRIDE` with driver checkpoints, and list that state in `state_files`.
A KERNELS record alone can lose state. The two-rank test covers fixed-width OPES_METAD and METAD.
Check action-specific recovery requirements before using other settings.

For GREX, construct `PlumedReplicas(comm, exchange_interval=10)` and supply a fixed distance or
COMBINE restraint per rank with no shared history. The supported setup has two equal-temperature
ranks, one unconstrained bead, fixed cells, identical masses and no GLE. The driver includes
the trial potential energy and PLUMED bias differences, swaps positions and momenta on acceptance,
and evaluates the selected geometry before PRINT. Inspect `replicas.decisions` for each step,
total energy difference in eV and decision.

A failed participant stops the whole group. Python exceptions between collectives propagate
across ranks. Process crashes and errors inside an MPI collective still require the MPI launcher's
failure handling. The group does not provide distributed atom ownership within a replica.
