# Dispersion corrections (D3, D4)
MI210 validation scope and measured costs: [integrated qualification report](../../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


On MI210 (#215), `load(program, device="hip", dispersion=Dispersion(model="d4", method="pbe"))` enables an explicit host correction alongside HIP host-array inference. `compute`, `compute_graph` and CPU-tensor `compute_torch` finish HIP output readback, then synchronously add float64 host energy, requested forces/virials and supported per-atom energies. No extra position download is needed because geometry already lives on the host; HIP staging/readback remains the ordinary host-array path. The correction is not included in a native HIP evaluation or executed on AMD kernels.

The selected CPU extension must include `TURBOMACE_DISPERSION=ON`; otherwise construction fails. Charges, ATM, element/system context reuse, per-call cells/PBC and existing optional-output behavior are unchanged. D3 accepts partial PBC; D4 requires full or no PBC. ASE total charges follow each structure through host batching. Host D4 retains the dense EEQ memory/time limits. Resident tensor requests raise instead of copying to host or returning MACE-only outputs. This support does not enable HIP MD/relax, GPU graphs or torch-sim.

MI210 combined HIP-plus-correction accuracy passes independent host correction and CPU combined references. Controlled cost and host/transfer profiles are recorded in the integrated qualification report. Radeon remains unqualified.

TurboMACE can add a D3(BJ) or D4 dispersion correction to the energy, forces, stress and per-atom energies
of a model, in the same call as MACE. You configure it once, when loading the model; every front end
(`compute`, ASE, torch-sim, the torch op, `relax`, `md`, `MultiGPU`) then returns the corrected values.

| | |
| --- | --- |
| Models | D3 with Becke-Johnson damping, D4 with its EEQ charge model; optional three-body ATM term |
| Devices | CUDA (on the GPU), CPU and explicit HIP host-array correction (float64, OpenMP; MI210-qualified). Not Metal: `ValueError`. |
| Precision | The correction is always computed in float64, also for `precision="fp32"` models |
| Build | Included by default (`TURBOMACE_DISPERSION=ON`); no extra package needed |

Only add a correction that the potential was not trained with. Choose the damping parameters for the
reference method of the training data (for example `method="pbe"` for a model trained on PBE).

## Enable it

```python
from ase.build import bulk

import turbomace as tm

model = tm.load("model.tmace", device="cuda",
                dispersion=tm.Dispersion(model="d3", method="pbe"))
atoms = bulk("MgO", "rocksalt", a=4.21) * (2, 2, 2)
res = model.compute(atoms, node_energy=True)
print(res["energy"], res["forces"].shape, res["stress"])
```

Use `device="cpu"` on a machine without a GPU. For D4:

```python
model = tm.load("model.tmace", device="cuda", precision="fp32",
                dispersion=tm.Dispersion(model="d4", method="pbe"))
```

Compare with the uncorrected model to see the size of the correction:

```python
plain = tm.load("model.tmace", device="cuda")
print(res["energy"] - plain.compute(atoms)["energy"])    # the dispersion energy, eV
```

## Options

`tm.Dispersion(...)` is a frozen configuration object, validated when created:

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | `"d3"` | `"d3"` (BJ damping) or `"d4"` |
| `method` | none | Functional name from the bundled parameter tables (case-insensitive, e.g. `"pbe"`, `"r2scan"`, `"b3lyp"`). Required unless `parameters` is given; an unknown name raises `ValueError`. |
| `atm` | `None` | Three-body ATM term. `None` means off for D3 and on for D4. |
| `parameters` | none | Explicit damping parameters in atomic units instead of `method`/`atm`: `s6, s8, a1, a2, s9, alp` (D3) plus `ga, gc, wf` (D4). `a2` is in bohr; `s9` switches ATM. |
| `cutoff` | none | Override any of `cn`, `disp2`, `disp3` in Å (defaults: 40 bohr for D3 coordination numbers, 30 bohr for D4's, 60 bohr pair, 40 bohr ATM). |
| `skin` | `0.5` | Å of extra range for reusing the dispersion neighbour list; `0` rebuilds every call. |
| `charge` | `None` | D4 only: one total charge for every system. `None` reads it per structure (see below). |
| `ewald` | `"upstream"` | D4 only, periodic EEQ: `"upstream"` keeps the dftd4 reference convention, `"converged"` uses the converged Ewald sum. |

`config.resolved_parameters` returns the parameters that will be used, with cutoffs in bohr. Shorter
cutoffs make the correction cheaper but change the result; check them against the defaults first.

MACE and the dispersion term keep separate neighbour lists, since their ranges differ: the front end's
`skin` controls MACE's list and `Dispersion.skin` the dispersion one.

## Total charge for D4

D4's charge model needs each system's total charge. With `charge=None`:

- `compute`, ASE, `relax` and `md` read `atoms.info["total_charge"]`, then `atoms.info["charge"]`, else use 0;
- torch-sim reads `state.total_charge` or `state.charge` (one value per system);
- the graph-level calls take `total_charges=[...]`.

Per-atom initial charges are never summed into a total charge. With an explicit `Dispersion(charge=q)` every
system has charge `q`, and a conflicting per-system value raises `ValueError`. D3 ignores the charge
(`charge=` with D3 raises `ValueError`).

```python
from ase.build import molecule

anion = molecule("CH3O")                 # methoxide as an example
anion.info["total_charge"] = -1
model_d4 = tm.load("model.tmace", dispersion=tm.Dispersion(model="d4", method="pbe"))
print(model_d4.compute(anion)["energy"])
```

## Periodicity

D3 handles molecules, slabs, wires and bulk. D4 accepts structures that are periodic in all three directions
or in none; a slab or wire with D4 raises `ValueError`.

## Graph and tensor interfaces

The short-range MACE graph does not describe the whole geometry, so `compute_graph`, `compute_torch` and
{func}`turbomace.torch_op.energy` need `cells` (`(S, 3, 3)`, Å, row vectors) and `pbc` (`(S, 3)` or `(3,)`
booleans) when dispersion is configured, and optionally `total_charges`. Leaving them out raises
`ValueError`. See {doc}`compute` for these interfaces. `dE_dstrain` in the result includes the correction.

## Limits

- **Metal:** not supported yet (`ValueError` at load).
- **Gaudi2 (`device="hpu"`):** D3(BJ) without ATM runs on the card in float32 (about 1e-7 eV/atom and
  2e-7 eV/Å from the float64 host code); D4 and ATM run on the host on a thread during the card's step.
  `TM_GAUDI_D3=host` keeps D3 on the host. See {doc}`gaudi`.
- **Large D4 systems on the CPU:** the CPU solves the EEQ charges with a dense matrix, so memory grows as
  `8 (N+1)^2` bytes and time as `N^3`. Above 10,000 atoms creating the context warns
  (`TurboMACEWarning`); above half of the physical memory (or `TM_EEQ_MAX_BYTES`) the evaluation raises
  `RuntimeError`. Use a CUDA model, which has an iterative solver, or D3.
- **ATM on the CPU** with the default 40 bohr cutoff is the most expensive term; consider whether you need it.
- **CUDA synchronisation:** a corrected call checks its neighbour-list cache on the host, so it is not fully
  asynchronous and cannot be captured in your own CUDA graph. MACE's internal graph replay is unaffected.
- **Derivatives:** first-order only through the torch op, as for MACE itself; cells and charges with
  `requires_grad=True` are rejected.
- **Builds without the component** (`TURBOMACE_DISPERSION=OFF`) raise `RuntimeError` at load. A CUDA model
  never falls back to the CPU implementation.

`model.dispersion_stats` reports per-system evaluations, rebuilds and allocations if you need to check that
the neighbour-list reuse is working. On the CPU, `TM_PROFILE=1` prints the time of each dispersion stage.
