# Dispersion corrections

Add a dispersion correction when the potential was trained on energies **without** that correction. Choose the functional and damping convention used for the reference data. For a PBE model of MgO, enable D3 with Becke–Johnson damping at load time.

```python
from ase.build import bulk
import turbomace as tm

atoms = bulk("MgO", "rocksalt", a=4.21)
model = tm.load("model.tmace", dispersion=tm.Dispersion(model="d3", method="pbe"))
result = model.compute(atoms)
print(result["energy"], result["forces"])
```

The corrected model returns total energies, forces and stress through the usual interfaces. To measure the correction itself, subtract the energy of the same model loaded without `dispersion` on the same geometry.

## Choose a correction

| Correction | Settings and scope |
| --- | --- |
| D2 | `model="d2"`. Pairwise correction for elements H through Xe. |
| D3 | `model="d3"`. Choose `damping="bj"`, `"zero"`, `"bjm"` or `"zerom"`. With bundled method parameters, the three-body term is off by default. |
| D4 | `model="d4"`. Charge-dependent correction with BJ damping. With bundled method parameters, the three-body term is on by default. |

`atm` controls the three-body term for D3 and D4. Set `method` from the bundled functional tables or give explicit `parameters`. Shorter cutoffs change the energy and forces. The MACE and dispersion neighbour lists have independent skins.

## Total charge for D4

Set `atoms.info["total_charge"]` on each charged structure. The ASE path reads that field first, then `atoms.info["charge"]`, and otherwise assumes zero. Per-atom initial charges do not supply the system total. A fixed `Dispersion(charge=q)` applies to every structure.

Real-space terms use images along each periodic axis. D4’s charge equilibration uses a three-dimensional Ewald sum for any periodic system. Give slabs and wires a nonzero-volume cell and check convergence with vacuum thickness. The host D4 solver also needs memory proportional to the square of the atom count.

## Devices and graph inputs

CUDA evaluates the correction on device. The CPU, Metal and HIP host-array paths use a float64 host correction. Consult the [capabilities](../reference/capabilities.md) before using a resident tensor interface. With an explicit MACE graph, also pass the full cells and periodicity to `compute_graph` or `compute_torch`, plus `total_charges` for charged D4 systems.

For fully periodic cells, `dispersion=tm.FourierD3("pbe")` selects a reciprocal-space D3 variant on CPU, CUDA or the host path of a Metal model. Its coordination function and long-range sum differ from finite-cutoff D3(BJ), and it omits the ATM term. See the [FourierD3 API](../reference/modules/fourier_d3.rst).

## CPU performance

The table gives warm-call timings for the correction and the underlying model.

<details>
<summary>Ice Lake timings</summary>

[View the full table](../_generated/cpu_dispersion.md)

</details>
