# MACELES: latent Ewald summation

mace-torch's `MACELES` is a `ScaleShiftMACE` with one extra readout per interaction layer that predicts a *latent
charge* per atom. The `les` package adds the Ewald-type energy of these charges to the short-range energy (Cheng,
npj Comput. Mater. 11, 80 (2025); Kim et al., J. Chem. Theory Comput. 21, 12709 (2025)). The forces and the stress
include the dependence of the charges on the positions.

```{warning}
**Status (#544): export and a reference evaluation only.** The model exports, and a slow pure-torch evaluation
(float64, CPU) gives energy, forces, stress and the latent charges equal to mace-torch's. The native engines (CPU,
CUDA, Metal), the ASE calculator, the batched drivers, torch-sim and LAMMPS do not run MACELES yet: `load` raises
`NotImplementedError`. See {doc}`../reference/capabilities`.
```

## What is supported

- The **monopole** model that MACELES-OFF uses: latent charges only. The extended options of mace-torch
  (`use_dipole`, `use_quad`, `use_induced_charge`, `use_induced_dipole`, anisotropic polarisabilities, `compute_bec`,
  the external field) raise `UnsupportedModelError` at export, by name. So do the `les` options that change the
  energy's form (`remove_self_interaction=False`, atomwise, fixed charges, dielectric scaling). One head per
  program.
- Fully **periodic** and fully **open** structures. A partially periodic structure (a slab) raises `ValueError`:
  mace-torch itself would treat it as periodic in all three directions with the cell it is given.

## Use

```python
from turbomace.export.mace_export import export_model
from turbomace.reference import compute_atoms

program = export_model(maceles_model)       # needs the les package (and mace-torch >= 0.3.17)
program.save("model.tmace")
res = compute_atoms(program, [atoms_a, atoms_b], node_energy=True)
res["energy"], res["forces"], res["stress"]          # eV, eV/A, eV/A^3
res["les_energy"], res["latent_charges"]             # the long-range energy per system, the charges per atom
res["node_energy"], res["les_node_energy"]           # total and long-range energy per atom, in input order (eV)
```

`compute_atoms` builds ASE neighbour lists within the model's cutoff and runs the program op by op with torch
autograd (`turbomace.reference`). It is a validation tool, orders of magnitude slower than the engines.

## The long-range term

The exported program carries the readouts as ordinary linear ops, `q_i = output_scale * sum over layers of
readout_l(h_i^l)`, and one `lr_les` op with the constants of the model's `Les` module (`sigma`, `dl`) and the Coulomb
constant. With each charge a Gaussian of width `sigma` (a point charge smoothed by `exp(-sigma^2 k^2 / 2)`):

- periodic: `E = (1 / 2V) sum_{0 < |k| <= 2 pi / dl} (4 pi C / k^2) exp(-sigma^2 k^2 / 2) |S(k)|^2 - C sum_i q_i^2 /
  (sqrt(2 pi) sigma)`, with `S(k) = sum_i q_i exp(i k . r_i)`;
- open: `E = C sum_{i<j} q_i q_j erf(r_ij / (sqrt(2) sigma)) / r_ij`.

The charges are not shifted to zero mean, and the `k = 0` term is dropped. The energy is added outside the scale and
shift. `C` (14.3996 eV Angstrom) is measured on the installed `les` at export (the energy of two unit charges far
apart), not typed in. The formula was written from the paper and fitted to `les` as a black box: the reference
energies of `les` (random non-neutral charges, triclinic and large cells, `sigma`, `dl`, a reciprocal vector exactly on
the cutoff sphere) are reproduced to 1e-13 relative, and the pinned rows of `tests/fixtures/les/kernel.json` keep
that without `les` installed.

`les_node_energy` assigns each atom `q_i phi_i / 2`, where `phi_i` is the smooth potential at its position. In
periodic systems the atom's Gaussian self energy is subtracted. In open systems each pair energy is shared equally.
Summing over the atoms of each structure recovers its `les_energy`. TurboMACE's `node_energy` includes this
contribution and sums to the structure's total `energy`. Subtract `les_node_energy` to compare with mace-torch's
short-range `node_energy`.

For large periodic cells the reference sums reciprocal vectors in blocks. Each block holds up to 262,144
atom–wavevector phases (4 MiB in complex128), or one wavevector for a larger atom count. Autograd
recomputes the phases of each block when evaluating forces, stress and charge derivatives. The
reciprocal grid and the short-range model have separate memory requirements.

## Tests

`tests/parity/test_maceles.py`: the pinned kernel rows; a synthetic MACELES (`turbomace._testing.make_les_model`) against
mace-torch on a periodic crystal, a small triclinic cell and an open molecule with an isolated atom, single and
batched (energy, forces, stress, latent charges and the long-range energy to 1e-9 or better); invariance under a rigid
shift and rotation; forces and the strain derivative by finite differences; the refusals above. They skip without
`les` and mace-torch >= 0.3.17.

The trained MACELES-OFF small checkpoint was checked on one water molecule and a triclinic periodic cell
with two water molecules. The largest CPU float64 differences from mace-torch were 9.10e-13 eV in energy,
1.34e-15 eV/Å in forces, 2.24e-17 eV/Å³ in periodic stress and 2.23e-16 in the latent charges. This legacy
checkpoint uses its summed charge readouts directly. Newer checkpoints can specify a charge scale explicitly.

Set `TM_MACELES_OFF_MODEL` to the trusted local checkpoint and run
`pytest tests/parity/test_maceles.py -k trained_maceles_off` to repeat the test.
[Converted MACELES-OFF checkpoint](https://github.com/ChengUCB/les_fit/blob/main/MACELES-OFF/MACELES-OFF_small_converted.model)
