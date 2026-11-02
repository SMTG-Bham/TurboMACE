# D3 and D4 dispersion

TurboMACE can add D3(BJ) or D4 dispersion (with ATM and, for D4, the EEQ charges) to the energy, forces, strain derivative and per-atom energies of a CUDA or CPU model. CUDA models evaluate it on the GPU; CPU models use a host implementation in float64 with OpenMP, which follows the CUDA pipeline term by term and agrees with it to about 1e-10 relative. Metal models do not support it yet. The native implementation has been migrated from Vanderfast into this repository and linked into TurboMACE. Neither the `vanderfast` Python package nor a sibling checkout is needed to build or run it.

Dispersion is optional and disabled unless requested when loading a model. Choose damping parameters appropriate to the potential being evaluated: adding a correction changes that potential, and a correction already included in the target must not be added again.

## Load a corrected model

```python
import turbomace as tm

model = tm.load(
    "model.tmace",
    device="cuda",
    dispersion=tm.Dispersion(model="d3", method="pbe", atm=False),
)
result = model.compute(atoms, node_energy=True)
```

Use `model="d4"` for D4 with its EEQ charge model. ATM is the three-body contribution; its default is off for D3 and on for D4.

```python
model = tm.load(
    "model.tmace",
    device="cuda",
    precision="fp32",
    dispersion=tm.Dispersion(model="d4", method="pbe", atm=True),
)
```

The MACE feature precision is independent of dispersion: geometry, dispersion calculations and combined outputs use float64. Public energies are in eV, forces in eV/Å and stresses in eV/Å³. `node_energy=True` returns the combined atomic energies in the original atom order.

## Configuration

| `Dispersion` argument | Default | Meaning |
| --- | --- | --- |
| `model` | `"d3"` | `"d3"` for D3(BJ), or `"d4"` |
| `method` | unset | Functional name from the bundled parameter tables; required unless supplying explicit parameters |
| `atm` | `None` | With a method, `None` means `False` for D3 and `True` for D4; an explicit boolean selects the three-body term |
| `parameters` | unset | Complete explicit damping parameters in atomic units, instead of `method` and `atm` |
| `cutoff` | unset | Optional `cn`, `disp2` and `disp3` cutoff overrides in Å |
| `skin` | `0.5` Å | Extra distance for the dispersion neighbor cache; `0` rebuilds every call |
| `charge` | `None` | D4 total charge in units of electron charge; see below |
| `ewald` | `"upstream"` | D4 periodic charge model: `"upstream"` preserves the pinned dftd4 convention; `"converged"` selects the converged Ewald convention |

The default native cutoffs are 40 bohr for D3 coordination numbers, 30 bohr for D4 coordination numbers, 60 bohr for pair dispersion and 40 bohr for ATM. API overrides are always in Å. D4 also has its own EEQ coordination-number cutoff and long-range charge interactions; changing `cutoff` does not truncate that Coulomb problem.

Explicit D3 parameters require `s6`, `s8`, `a1`, `a2`, `s9` and `alp`. D4 additionally requires `ga`, `gc` and `wf`. These retain their published atomic-unit convention, including `a2` in bohr. Explicit `s9` controls ATM; do not also pass `method` or `atm`. `config.resolved_parameters` returns a copy of the resolved native parameter set, including cutoffs in bohr.

MACE and dispersion keep separate neighbor lists because their interaction ranges differ. The adapter's `skin` controls the MACE list; `Dispersion.skin` controls the dispersion list. Changing dispersion cutoffs to improve timing changes the numerical calculation and should be checked separately.

## ASE and torch-sim

Both adapters use the corrected model without a second calculator or Python evaluation loop:

```python
from turbomace.ase import TurboMACECalculator
from turbomace.torchsim import TorchSimModel

atoms.calc = TurboMACECalculator(model)
forces = atoms.get_forces()
atomic_energies = atoms.get_potential_energies()

ts_model = TorchSimModel(model, skin=0.5)
outputs = ts_model(state)
```

`model.compute` and the adapters supply cell and periodicity metadata automatically. Batched systems can have different compositions, sizes, cells and total charges. The combined native call gathers each system's atoms, evaluates its persistent dispersion context and adds the results to the corresponding output buffers.

For D4, `Dispersion(charge=None)` reads the total charge from `atoms.info["total_charge"]`, then the alias `atoms.info["charge"]`, or uses zero when neither is present. ASE invalidates its result cache when that value changes, even if the MACE model has no charge embedding. Atomic initial charges are not summed implicitly. The torch-sim adapter reads `state.total_charge` or `state.charge`, with one value per system.

An explicit `Dispersion(charge=...)` fixes that charge for every system. Conflicting per-system inputs raise `ValueError`. These are total charges used by the D4 EEQ model; they are distinct from MACE charge embeddings and from the atomwise charges solved by EEQ. D3 does not use charge.

D3 supports partial periodicity. The combined D4 interface accepts either all three periodic directions or none; it rejects partial PBC instead of promoting a slab or wire to a fully periodic charge calculation.

## Graph and resident tensor APIs

A short-range MACE graph does not contain the full geometry needed for dispersion. Supply `cells` and `pbc` explicitly to `compute_graph` and `compute_torch`:

```python
result = model.compute_torch(
    positions, species, system, sender, receiver, shifts,
    n_systems=2, version=graph_version,
    cells=cells,                    # (2, 3, 3), row-vector cells in Å
    pbc=pbc,                        # boolean (2, 3), or shared (3,)
    total_charges=[0.0, -1.0],       # D4; optional when neutral
    node_energy=True,
)
```

Positions and shifts remain contiguous float64 CUDA tensors; species, system and edge indices remain contiguous int32 CUDA tensors. Cells and PBC can be NumPy arrays or tensors; host metadata avoids an additional device-to-host conversion. `atomic_numbers` is optional: on a graph rebuild, TurboMACE maps the model's species indices back to atomic numbers. Explicit atomic numbers must match that mapping.

The normal graph-version contract still applies: change `version` when species, system assignment or edge topology changes. Cell, PBC and charge changes are checked separately. `result["dE_dstrain"]` contains the combined strain derivative in eV; divide by the cell volume to obtain stress.

The torch autograd wrapper accepts the same metadata:

```python
from turbomace.torch_op import energy

positions = positions.detach().requires_grad_(True)
energies = energy(
    model, positions, species, system, sender, receiver, shifts,
    n_systems=2, version=graph_version,
    cells=cells, pbc=pbc, total_charges=[0.0, -1.0],
)
energies.sum().backward()
forces = -positions.grad
```

Only first-order position derivatives are supported. Cell and total-charge tensors with `requires_grad=True` are rejected, as are requests for higher derivatives.

## Building and current execution limits

`TURBOMACE_DISPERSION` defaults to `ON`. The host (CPU) part builds with every backend and needs no CUDA compiler; the CUDA part is added when CUDA is built. Disable it explicitly if it is not needed:

```bash
pip install -e . -Ccmake.define.TURBOMACE_CUDA=ON -Ccmake.define.TURBOMACE_DISPERSION=ON
pip install -e . -Ccmake.define.TURBOMACE_DISPERSION=OFF
```

Requesting dispersion on a Metal model raises `ValueError` (the host code could serve Metal's host-array path in float64; that is a Mac follow-up in `TODO.md`). A build without the component raises an explicit error; a CUDA model never falls back to the host implementation.

### CPU models

On a CPU model (`device="cpu"`, fp64 or fp32 MACE features) the correction runs after the MACE engine call and is added to its outputs in place; geometry, dispersion and outputs stay float64. It uses the same parameters, cutoffs, Ewald conventions (`ewald="upstream"` or `"converged"`), neighbour-list skin and reuse rule as CUDA, and each triangle of the ATM term is visited once at its canonical anchor. The host contexts are compiled into each CPU instruction-set module (`_core`, `_core_v3`, `_core_v4`) and follow the module `turbomace._isa` selects (`TM_ISA`). Threads follow OpenMP (`OMP_NUM_THREADS`); results are deterministic for a given thread count. `TM_PROFILE=1` prints the per-stage times of every evaluation to stderr.

The D4 charge equations are solved with a dense LU factorisation (no MINRES on the host), so memory grows as 8 (N+1)^2 bytes per system and time as N^3; the periodic EEQ lattice sums are O(N^2). The matrix is capped at half of the physical memory (override with `TM_EEQ_MAX_BYTES=<bytes>`): a larger system raises `RuntimeError` naming the CUDA model or D3 as alternatives instead of running out of memory, and creating a CPU D4 context for more than 10,000 atoms emits a `TurboMACEWarning` about the cubic cost. ATM with the default 40 bohr cutoff is by far the most expensive term on the CPU (about 0.1 us per triangle and thread; a 320-atom SrTiO3 cell has about 5e8 triangle candidates): see `PERF_NOTES.md` for timings. Standalone host contexts come from `Dispersion.create_context(numbers, device="cpu")`.

The resident path converts and gathers coordinates on the GPU and accumulates the correction directly into the MACE output buffers. It retains one small cache-validity/rebuild decision transferred to the host per system; coordinates are downloaded when a dispersion neighbor list must be rebuilt. D4 also retains charge-solver convergence checks and cell-dependent Ewald updates. GPU cell, PBC or charge tensors supplied through Python may require further metadata transfers.

Consequently, the complete corrected call is not fully asynchronous and cannot currently be captured in an external CUDA graph. MACE's own internal CUDA graph replay remains available. `check_geometry=False` does not remove dispersion's validation or solver synchronization.

`model.dispersion_stats` reports per-system evaluations, rebuilds, allocations and device storage for diagnosing reuse. Performance comparisons must cover the complete MACE-plus-dispersion workload with the same damping parameters, cutoffs and requested outputs; these corrections do not replace the MACE convolution kernels.

See the [migration validation and performance report](dispersion-validation.md)
for measured results, numerical checks and comparison limits.
