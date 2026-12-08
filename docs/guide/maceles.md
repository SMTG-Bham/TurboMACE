# MACELES: latent Ewald summation

mace-torch's `MACELES` is a `ScaleShiftMACE` with one extra readout per interaction layer that predicts a *latent
charge* per atom. The `les` package adds the Ewald-type energy of these charges to the short-range energy (Cheng,
npj Comput. Mater. 11, 80 (2025); Kim et al., J. Chem. Theory Comput. 21, 12709 (2025)). The forces and the stress
include the dependence of the charges on the positions.

```{note}
**Status (#544): CPU, CUDA and Metal engines.** `load` runs MACELES on the CPU and CUDA engines (a native `lr_les`
op), with `compute`, the ASE calculator, MD, relaxation, `TorchSimModel`, path-integral MD, committees, LAMMPS
({doc}`lammps`) and, on CUDA, domain decomposition (`domains=`). On the Metal engine (fp32) the `lr_les` op runs on
the host in float64, as the polar ops do; it was run on an M1 Max against the reference evaluation with a synthetic
model and the trained MACELES-OFF small checkpoint (#671), the MD and relaxation drivers against the CPU engine, and
LAMMPS on 1, 2 and 4 ranks (#641). HIP does not run MACELES and raises `NotImplementedError`. See
{doc}`../reference/capabilities`.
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

The engines take the same program:

```python
from turbomace import load
from turbomace.ase import TurboMACECalculator

tm = load(program, device="cuda")                    # or "cpu"
res = tm.compute([atoms_a, atoms_b], node_energy=True)
res["latent_charges"], res["les_energy"], res["les_node_energy"]
atoms_a.calc = TurboMACECalculator(tm)
atoms_a.get_charges()                                # the latent charges
```

`turbomace.md` and `turbomace.relax` run MACELES models as any other model. The latent Ewald op reads each
structure's cell and periodic flags; a structure periodic along some axes only raises `ValueError`.

The other drivers take them too:

- `TorchSimModel` passes each system's cell and periodic flags, and returns `latent_charges` and `les_energy` (and,
  with `per_atom_energies=True`, `les_node_energy`) next to the energy, forces and stress.
- Path-integral MD (`turbomace.pimd`) evaluates every bead of every walker as its own system, so each bead has its own
  latent charges and long-range energy.
- `Committee` averages `latent_charges`, `les_energy` and `les_node_energy` (with `_comm` and `_var`) when every
  member is a MACELES model, and its ASE calculator returns the mean latent charges as `charges`.
- `domains=` (CUDA, fully periodic structures, {doc}`large-systems`) all-reduces the structure factors of each rank's
  own atoms over the ranks. Per-atom
virials (`atom_virial`, ASE's `stresses`) are not available: the k-space strain terms belong to no atom.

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

### In the engines

The native `lr_les` op (CPU and CUDA) evaluates the same formula in float64 in both precisions. A periodic system
sums the reciprocal vectors of the half space directly (each `k` with `-k`), with the phases `exp(i k . r)` formed
from per-atom power tables as in the polar ops; the sphere `|k| <= 2 pi / dl` is inclusive to a relative 1e-12 of
`|k|^2`, as in the reference. An open system sums its pairs directly. The backward pass returns `dE/dq_i = phi_i - 2 C
q_i / (sqrt(2 pi) sigma)` (periodic; `phi_i` in open systems) into the charge readouts, so the forces and the stress
include the dependence of the charges on the positions, besides the derivatives at fixed charges. The cost of a
periodic system grows as its atoms times its reciprocal vectors (whose number grows with the volume), so as the
square of its size. On the CPU the phase tables are kept for the whole call up to `TM_LR_MB` and recomputed in blocks
above it. The direct sum is the default and reproduces the reference to rounding.

### Particle mesh for large cells (opt-in)

`TM_LES_MESH=n` (read when the model is loaded) sends every fully periodic structure of at least `n` atoms
(`TM_LES_MESH=1`: all of them) to a particle-mesh estimate of the same sum, on the CPU and CUDA engines. Open
structures and smaller cells keep the direct sum, bit for bit. Unset or `0`, nothing changes.

The mesh path keeps the direct sum's sharp sphere `0 < |k| <= 2 pi / dl` and its Gaussian, and estimates the
structure factors by smooth particle-mesh Ewald (Essmann et al., J. Chem. Phys. 103, 8577 (1995)): the charges are
spread with cardinal B-splines of order `p` onto a mesh, transformed by a real FFT (TurboMACE's own on the CPU, cuFFT
on CUDA), and `|S(k)|^2` becomes `B(m) |F(m)|^2` with the Euler spline factors `B`. The mesh index `m` maps to exactly
the reciprocal vectors of the direct sum, the same sphere test included, so the two paths sum the same terms and differ
only by the interpolation error of `S(k)`. The potential `phi_i` (hence `dE/dq_i`, `les_node_energy` and the charge
readouts' share of the forces), the forces at fixed charges and the strain derivative are the exact derivatives of the
mesh energy (checked by central differences in the tests), not approximations of the direct sum's derivatives. Each cell vector
gets `K_a >= oversample x (2 n_a + 1)` mesh points, rounded up to a product of 2, 3 and 5, where `n_a` is the sphere's
extent along it.

| Setting | Default | Meaning |
| --- | --- | --- |
| `TM_LES_MESH` | unset (off) | Minimum atom count of a periodic structure for the mesh path; `1`: every periodic structure. |
| `TM_LES_MESH_ORDER` | 10 | B-spline order `p` (even, 4 to 12). Cost per atom grows as `p^3`. |
| `TM_LES_MESH_OVERSAMPLE` | 2 | Mesh points per cell vector over the sphere's span `2 n_a + 1` (1 to 16). Mesh size grows as its cube. |

The error against the direct sum falls geometrically with both (roughly as `(2 oversample - 1)^-p` at the edge of the
sphere) and depends on how strongly the Gaussian damps there, `sigma / dl`. It is controlled entirely by these two
settings; there is no other approximation. Measured with the engines (CPU and CUDA agree to two digits) on 240
random non-neutral charges in a triclinic cell of about 14 A, `sigma = 1`, `dl = 2`, and in parentheses
`sigma = 1.4`, `dl = 1.7`:

| Order, oversampling | Energy (relative) | Forces (largest error / largest force) | Strain derivative (/ largest entry) | Per-atom energy (/ largest) |
| --- | --- | --- | --- | --- |
| 8, 2 | 9e-7 (1e-8) | 3e-6 (1e-7) | 7e-6 (2e-7) | 4e-7 (8e-9) |
| **10, 2 (default)** | **5e-8 (3e-10)** | **2e-7 (3e-9)** | **4e-7 (7e-9)** | **3e-8 (2e-10)** |
| 12, 2 | 3e-9 (1e-11) | 2e-8 (9e-11) | 3e-8 (4e-10) | 2e-9 (8e-12) |
| 10, 3 | 5e-10 (4e-12) | 2e-9 (4e-11) | 4e-9 (8e-11) | 3e-10 (2e-12) |
| 12, 4 | 2e-13 (5e-16) | 2e-12 (2e-14) | 2e-12 (3e-14) | 1e-13 (2e-15) |

Small cells are fine: in a 3.57 A cube of 8 atoms the mesh (6 points per side, fewer than the default order) is
within 6e-8 in energy and 8e-7 in forces. In fp32 the mesh's error against the direct sum stays below the fp32
error of the direct sum itself (the mesh runs in float64 in both precisions).

With the defaults the tests require 1e-6 (energy) and 1e-5 (largest force, strain and per-atom energy errors over
their largest entries); see "Tests" below for the model-level checks. Consequences of the estimate:

- The mesh forces do not sum exactly to zero: translation invariance holds to the mesh tolerance, not to rounding.
- The mesh size follows the cell: when a sphere extent `n_a` crosses an integer (a cell vector crossing a multiple of
  about `dl`), the mesh changes and the energy jumps by up to the mesh tolerance, as the direct sum's does when a
  reciprocal vector crosses the sphere. Under a changing cell (NPT, cell relaxation) the energy is therefore smooth
  only between such points.
- On CUDA the charges are spread with float64 atomic additions, so mesh results can differ at rounding level from run
  to run. The CPU mesh path is deterministic and independent of the thread count.
- A domain decomposition (`domains=`, LAMMPS on CUDA, and LAMMPS on several CPU or Metal ranks) refuses the mesh
  path: it runs the direct sum only.

Where it pays: the table gives the time of one call (energy, forces, stress) of the synthetic two-layer MACELES
(`turbomace._testing.make_les_model`: `16x0e + 16x1o`, cutoff 4 A, `sigma = 1`, `dl = 2`; default mesh settings)
on rattled diamond supercells (3.57 A cubes of 8 atoms) of random H/C/O, fp64, one structure per call, against the same call with the direct sum; "short range" is the same program without its `lr_les`
op. The errors are the mesh call's against the direct call's (energy relative, forces and stress over their largest
entry).

A100 80 GB:

| Atoms | Mesh (ms) | Direct (ms) | Short range (ms) | Energy error | Force error | Stress error |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 3.5 | 2.5 | 1.9 | 1e-9 | 9e-9 | 5e-8 |
| 4,096 | 4.7 | 4.4 | 3.5 | 7e-10 | 5e-9 | 2e-8 |
| 10,648 | 7.3 | 9.2 | 5.7 | 9e-10 | 6e-9 | 2e-8 |
| 32,768 | 19 | 42 | 16 | 6e-10 | 4e-9 | 1e-8 |
| 97,336 | 52 | 394 | 43 | 4e-10 | 2e-9 | 7e-9 |
| 216,000 | 113 | 1,830 | 92 | 1e-9 | 6e-9 | 2e-8 |
| 373,248 | 202 | — | 156 | | | |

16 Ice Lake threads (the errors agree with the A100's to two digits):

| Atoms | Mesh (ms) | Direct (ms) | Short range (ms) |
| --- | --- | --- | --- |
| 1,000 | 9.4 | 11.5 | 7.3 |
| 4,096 | 30 | 96 | 26 |
| 10,648 | 72 | 528 | 60 |
| 32,768 | 242 | 5,532 | 193 |
| 97,336 | 698 | 91,469 | 639 |
| 216,000 | 1,510 | — | 1,405 |

On the A100 the crossover lies between 4,096 atoms (direct 4.4 ms, mesh 4.7 ms) and 10,648 atoms; at 10^5 atoms the long-range term costs 9.5 ms on the
mesh against 351 ms by the direct sum. On the CPU it is faster at every size measured, from 1,000 atoms, and at 10^5
atoms the long-range term costs 59 ms against 91 s. With these model charges the errors stay at every size near 1e-9 in energy, below
1e-8 in forces and below 5e-8 in stress, under the random-charge figures of the previous table.

For large periodic cells the reference sums reciprocal vectors in blocks. Each block holds up to 262,144
atom–wavevector phases (4 MiB in complex128), or one wavevector for a larger atom count. Autograd
recomputes the phases of each block when evaluating forces, stress and charge derivatives. The
reciprocal grid and the short-range model have separate memory requirements.

## Tests

`tests/parity/test_maceles.py`: the pinned kernel rows; a synthetic MACELES (`turbomace._testing.make_les_model`) against
mace-torch on a periodic crystal, a small triclinic cell and an open molecule with an isolated atom, single and
batched (energy, forces, stress, latent charges and the long-range energy to 1e-9 or better); invariance under a rigid
shift and rotation; forces and the strain derivative by finite differences; the refusals above. They skip without
`les` and mace-torch >= 0.3.17. The native engines (`test_native_*`, CPU and CUDA): the pinned kernel rows through
a program of fixed charges (no `les` needed); the synthetic model against the reference evaluation in fp64 (energy
1e-10 eV/atom, forces 1e-9 eV/A, stress 1e-10 eV/A^3, latent charges 1e-10, relative to the quantity's scale where it
exceeds one) and fp32 (1e-5 / 1e-4); native forces and strain derivatives by central differences; the ASE calculator,
MD and relaxation, with a cell whose reciprocal-vector count changes between CUDA calls.

The trained MACELES-OFF small checkpoint was checked on one water molecule and a triclinic periodic cell
with two water molecules. The largest CPU float64 differences from mace-torch were 9.10e-13 eV in energy,
1.34e-15 eV/Å in forces, 2.24e-17 eV/Å³ in periodic stress and 2.23e-16 in the latent charges. This legacy
checkpoint uses its summed charge readouts directly. Newer checkpoints can specify a charge scale explicitly.

Set `TM_MACELES_OFF_MODEL` to the trusted local checkpoint and run
`pytest tests/parity/test_maceles.py -k trained_maceles_off` to repeat the test (`test_native_trained_maceles_off`
checks the CPU and CUDA engines against the reference evaluation on the same structures).
[Converted MACELES-OFF checkpoint](https://github.com/ChengUCB/les_fit/blob/main/MACELES-OFF/MACELES-OFF_small_converted.model)
