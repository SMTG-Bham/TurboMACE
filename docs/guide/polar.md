# Polar models (MACE-POLAR)

mace-torch's `PolarMACE` (the MACE-POLAR-1 foundation models) adds long-range electrostatics to the local MACE
energy. Each atom carries spin-resolved charges and dipoles, set first from the local features. They are
equilibrated to the structure's total charge and spin and then updated in one or more steps in the electrostatic
potential of all the other atoms. The energy adds their Coulomb energy, a local "electron" energy and the
coupling to a uniform external field. TurboMACE runs all of it natively, forward and backward, on the CPU, on
CUDA and on Metal.

| | |
| --- | --- |
| Models | `PolarMACE` with `AgnosticEmbeddedOneBodyVariableUpdate` field updates and the `OneBodyMLPFieldReadout`, charges and dipoles (l <= 1), field features l <= 1, any number of field steps (MACE-POLAR-1-S/M/L) |
| Devices | CPU (fp64 and fp32), CUDA (fp64 and fp32) and Metal (fp32; the polar ops run on the host, see Limits). The LAMMPS pair style on CUDA, the CPU and Metal, on any number of ranks in a periodic box (the CPU and Metal since #641); open and slab boxes and a field on one rank ({doc}`lammps`) |
| Precision | The electrostatics are computed in float64 in both precisions; CPU polar readout/field linear maps, MLP internals and tensor-product sums also use float64, with fp32 feature buffers when requested |
| Inputs | Per structure: cell and periodic flags, total charge, spin multiplicity, external field |

## Convert and run

Exporting needs what loading the checkpoint needs: graph_longrange and a mace-torch whose `PolarMACE` runs with
it (mace-torch 0.3.17 with graph_longrange 0.4.4; `pip install mace-torch[polar]`). Running the converted model
needs neither.

```python
import torch
from turbomace.export import export_model

model = torch.load("MACE-POLAR-1-S.model", map_location="cpu", weights_only=False)
export_model(model).save("polar.tmace")
```

**Models trained with pair repulsion** (`pair_repulsion=True`, a ZBL term at short range). Mace-torch through
0.3.17 omits ZBL from the `PolarMACE` training energy. The upstream fix includes it, scaled with the
interaction energy as in `ScaleShiftMACE`. Select the convention used during training when exporting the
checkpoint. [Upstream fix](https://github.com/ACEsuit/mace/pull/1799)

- Use `export_model(model)` or `polar_pair_repulsion=False` for a model trained with mace-torch through 0.3.17.
  The corresponding CLI option is `--polar-pair-repulsion omit`.
- Use `polar_pair_repulsion=True` (`--polar-pair-repulsion include`) for a model trained with the upstream fix.

Both print a `TurboMACEWarning` naming the choice, and the program records it in
`program.meta["polar"]["pair_repulsion"]` (`"omitted"` or `"included"`). The two differ wherever two atoms are
inside the ZBL cutoff (about the sum of their covalent radii): by 6.2 eV for a compressed water molecule with
a synthetic model (#384). The released MACE-POLAR-1-S, -M and -L checkpoints have no pair repulsion.

`compute` and the ASE calculator read the total charge (`total_charge` or `charge`), the spin multiplicity
(`total_spin` or `spin`; 1 for a singlet) and the external field (`external_field`, V/Angstrom) from
`atoms.info`, with the same keys and defaults as mace-torch's calculator: neutral, singlet, no field.

```python
from ase.build import bulk, molecule

import turbomace as tm
from turbomace.ase import TurboMACECalculator

model = tm.load("polar.tmace", device="cuda")
nacl = bulk("NaCl", "rocksalt", a=5.64) * (3, 3, 3)
print(model.compute(nacl)["energy"])

ion = molecule("CH3CH2OH")
ion.info.update(charge=1, spin=2)            # a doublet cation
ion.info["external_field"] = [0.0, 0.0, 0.05]
ion.calc = TurboMACECalculator(model)
print(ion.get_potential_energy(), ion.get_forces())
```

The calculator recomputes when any of the three inputs changes. The batched drivers ({doc}`relax`, {doc}`md`,
`MultiGPU`) read them from `atoms.info` of each structure. The torch-sim model reads
`state.charge` and `state.spin` (or `total_charge`, `total_spin`) as mace-torch's torch-sim model does: the spin
is the multiplicity, used as given; a state without them takes charge 0 and multiplicity 1. torch-sim 0.6 and later
read `atoms.info` into the state only when asked (`atoms_to_state(..., system_extras_map={"charge": "charge",
"spin": "spin"})`); older releases always read them and set the spin to 0 when `atoms.info` has no `spin`. Both
models warn when every system has spin 0; set `state.spin = torch.ones(...)` for singlets. With prebuilt graphs pass the
inputs explicitly:

```python
res = model.compute_graph(g, cells=cells, pbc=pbc, total_charges=q, total_spins=mult, external_fields=E)
```

`compute_torch` and `turbomace.torch_op.energy` take the same keywords. A polar model needs `cells` and `pbc`
for every system (open systems too, where the cell is not used); omitting them raises `ValueError`.

## Periodic handling

Each structure in a batch is evaluated as mace-torch evaluates it alone (`pbc_handling="auto"`):

| Periodic flags | Electrostatics |
| --- | --- |
| none | real space: graph_longrange's displaced point charges over all atom pairs |
| some or all | k-space sum over the reciprocal vectors within the model's k-space cutoff |
| `(True, True, False)` | k-space plus the slab dipole correction |

mace-torch decides per batch instead: one periodic structure sends every structure of the batch through
k-space. TurboMACE's per-structure rule gives every structure the result it would have alone. Models exported
with an explicit `pbc_handling` (`realspace`, `pbc`, `slab`, `mixed_periodic`, `molecule_in_box`) keep it; set it
on the mace-torch model before exporting (`model.set_electrostatic_pbcs("mixed_periodic")`).

**Molecule in a box** (#511). An open structure (no periodic flag) under `mixed_periodic` or `molecule_in_box` is
evaluated as mace-torch evaluates it: a k-space sum in a periodic box plus
graph_longrange's corrections for an isolated system in that box (Makov and Payne; Dabo et al.): the total charge
(cubic Madelung constant), the total dipole and the isotropic quadrupole, in the energy and, as a potential and
field at each atom, in the field features. The box is the one mace-torch builds for an open structure: along x, y
and z, the extent of the atoms plus `2 r_max + 1` Angstrom. The cell given with the structure (`atoms.cell`,
`cells=`) is not used, as in mace-torch's calculator. Forces are the derivatives at a fixed box, as in mace-torch;
the box follows the atoms that span the extent, so in MD or a relaxation the energy is not exactly conserved
when those atoms move. The strain derivative (`dE_dstrain`, mace-torch's virials) strains the box with the
atoms; `compute` reports no stress for open structures. `molecule_in_box` refuses a structure with a periodic
direction (`ValueError`), as mace-torch's calculator does. The CPU engine, Metal (which runs the CPU's polar ops)
and CUDA compute this case. On CUDA the box (and with it the k-vectors) follows the positions, so every such call
reads the atoms' extent back to the host (3 numbers per system, one stream synchronisation), rebuilds the k-vectors and
runs without a CUDA graph; calls with only periodic structures are unchanged. A domain decomposition (several
LAMMPS ranks) refuses it. mace-torch's torch-sim model takes the state's cell
instead of the box, so for open systems under these handlings it differs from mace-torch's calculator and from
TurboMACE.

**An open structure under `pbc` or `slab`** (#511). mace-torch's calculator runs these handlings in k-space for
every structure, an open one too, and for an open one it takes the same box around the atoms instead of the given
cell (without the molecule-in-box corrections; `slab` adds its dipole correction along z in that box). TurboMACE
does the same by default: the given cell, even a zero one, is not used, forces are at a fixed box and the strain
derivative strains the box with the atoms, as for a molecule in a box. Structures with a periodic direction use
their own cell under every handling, as in mace-torch. The cell given with an open structure is used instead with
`polar_open_cell="given"`:

```python
model = tm.load("polar_pbc.tmace", polar_open_cell="given")  # the given cell, as before #511
```

This was TurboMACE's behaviour up to #511 (a zero cell raises there). It is also what mace-torch's torch-sim model
does, and so what TurboMACE's `TorchSimModel` does by default (its own `polar_open_cell="given"`; a loaded model with
the box is not changed, the adapter wraps a copy built from its program with the given cell; `polar_open_cell="box"`
or `None` keeps the box). It gives the energy of the structure made periodic in that cell when the cell leaves no atom within
`r_max` of another's periodic image. The choice is stored in the program (`model.program`, the long-range ops'
`open_cell` attribute), so models built from it keep it, and a file saved from it loads with it
(`tm.load("polar_pbc.tmace", polar_open_cell="given").program.save("polar_pbc_given.tmace")`, for example for the
i-PI driver, which loads files without options); `polar_open_cell="box"` sets the default back. It has no
effect under `auto`, `realspace` (open structures in real space), `mixed_periodic` and `molecule_in_box` (always
mace-torch's box). The CPU, Metal and CUDA engines build the box (CUDA: #511, as for the molecule in a box above);
`polar_open_cell="given"` (or `TorchSimModel`, which uses the given cell by default) runs the given cell instead. The two can differ a lot: a synthetic test model gave a charged six-atom molecule in a 12 A cell 12.12 eV
with the given cell and 1125.6 eV in mace-torch's box (about 11 A here, close to its periodic images) under `pbc`,
7.62 and 7.14 eV under `slab`. Under `slab` mace-torch's
result for a charged open structure also depends on where the atoms are (the dipole correction takes z from the
origin), and TurboMACE reproduces it.

Both sums are quadratic in the number of atoms, as in mace-torch: the k-space cutoff is fixed by the model's
Gaussian widths, so the number of k-vectors grows with the cell volume. Every k-vector is an integer combination
`n1 b1 + n2 b2 + n3 b3` of the reciprocal cell vectors, so each phase `exp(i k.r)` is a product of powers of
`exp(i b_a.r)`. Both engines tabulate those powers once per atom and call, and form each phase with complex
products instead of a sine and cosine. On the CPU the phase table of every (atom, k-vector) pair is kept for the
call up to `TM_LR_MB` (default a quarter of the physical memory); beyond it the phases are recomputed in every
pass, with a warning. On CUDA the phases are formed inside each k-space sum. The sums run in float64 in both
precisions, so they cost relatively more on GPUs with slow float64 (consumer cards) than on an A100 or H100.

Timing on an A100 (MACE-POLAR-1-S, a rattled NaCl cell, fp32, `TM_PROFILE=1` per-op times and
`bench/polar_outputs.py`, #511): at 8000 atoms a call takes 143 ms, of which the two long-range ops are 22 ms (16%):
`lr_feat` forward 5.5 ms and backward 14.2 ms, `lr_energy` 1.4 and 1.3 ms. The per-(k-vector, atom) kernels in them
are 21 ms in all (15%): the feature sums 3.2 ms, the backward sums over atoms `gA`, `gB` 6.1 ms, the per-atom backward
sums 7.6 ms, the structure factors 2.2 ms, the energy op's sum 0.65 ms and phase forces 1.2 ms. The convolutions and
linear layers are the rest; at 1728 atoms the long-range ops are 1.9 of a 31 ms call (6%), at 64 atoms 0.6 of 4.6 ms. Three rewrites of these sums were tried and not kept, since the long-range part is so
small for the released models: writing `A_k`, `B_k` as `F + 4` instead of `2F` products per channel (`fr Re(w e^{ik.r})`
for the l = 0 columns, `fi Im(w e^{ik.r})` for l = 1) gave 1-3% of a call on a synthetic four-width model, where the
long-range ops are 91% of a call, and would give at most 3.5% here (and is not bit-identical); a thread per k-vector
with the gradient columns in shared memory for `gA`, `gB` halved the call of that synthetic model (8000 atoms 119 to
68 ms) and changed MACE-POLAR-1-S by +0.4% to +3% (143.4 to 143.9 ms, 30.8 to 31.8 ms at 1728 atoms); the energy op's
phase forces in its forward pass would save at most the 1.2 ms of its backward sum. The charge, dipole and spin
read-back does not show up end to end: with it and with it replaced by zeros (the engine still holds the outputs in
both arms), MACE-POLAR-1-S differs by +0.02 to +0.28% of a call (64 to 1728 atoms, both precisions, median of 40
interleaved calls, at most 0.045 ms).

The k-vectors are found by scanning the integer triplets `0 <= n1 < m1`, `|n2| < m2`, `|n3| < m3`, with
`m_a = ceil(k-space cutoff x |a_a| / 2 pi)`. A very large, thin or skewed cell is refused before any k-vector is
stored (all backends, #490): `RuntimeError: polar: system s needs too many k-vectors` when one `m_a` reaches 2^30
or when the triplets number more than 2^31 - 1 (a 1e4 A cube at a cutoff of 1.25 A^-1, for example, about
1.6e10 k-vectors).

**A slab or wire whose cell spans no volume** along its non-periodic directions (ASE's slab cell `[a, b, 0]`, a
wire with zero `b` and `c`) is refused by every handling that sends it to k-space (`auto` included): the sum takes
images along all three cell vectors. The `RuntimeError` says what to do (#511):

```text
polar: system 0 has a singular cell (periodic along x, y only; the cell spans no volume along z): the k-space sum of
a polar model needs a cell of non-zero volume, so give each non-periodic direction a cell vector with vacuum beyond
the atoms, e.g. in ASE atoms.center(vacuum=10.0, axis=2); the energy depends on that vacuum length (no 2D Ewald sum)
```

TurboMACE does not pick that length itself, because the energy depends on it. mace-torch's calculator does: it
puts the length of its box around the atoms (their extent plus `2 r_max + 1`) in place of such a zero vector, so
it returns an energy where TurboMACE raises. The CPU and CUDA engines give the same message; in {doc}`md` such a
structure fails alone and its warning gives the same advice.

## Outputs

Energies, forces, stress and per-atom energies, as for any model. Per-atom energies include the electrostatic
terms (half of each atom's multipoles times its potential, its local electron energy and its dipole in the
field), so they sum to the total energy; mace-torch's `node_energy` leaves those terms out. Polar models have no
per-atom virials: the long-range strain terms belong to no atom, so `atom_virial=True` raises `ValueError` and the
ASE calculator does not list `stresses` (as LAMMPS `compute stress/atom` refuses them).

Polar models also return the multipoles the electrostatics used (the sums over the two spin channels after the
last field step), with every evaluation:

| Key | Shape | Unit | mace-torch |
| --- | --- | --- | --- |
| `charges` | `(N,)` | e | `charges` |
| `dipoles` | `(N, 3)`, Cartesian | e Angstrom | `density_coefficients[:, [3, 1, 2]]` (stored as `[q, p_y, p_z, p_x]`) |
| `dipole` | `(S, 3)` (`(3,)` for one structure in `compute`) | e Angstrom | `dipole` |
| `spins` | `(N,)` | e | `spins` (up minus down charge, #511) |
| `spin_charge_density` | `(N, 2, w)`: the two spin channels, each `[q, p_y, p_z, p_x]` (`w = 1` for charge-only models) | e, e Angstrom | `spin_charge_density` |

`dipole` is each structure's `sum_i (q_i r_i + p_i)` with the positions as given (not wrapped into the cell), as
mace-torch computes it, so for a charged structure it depends on the origin. Charge-only models (multipoles
l = 0) return zero atomic dipoles. `compute`, `compute_graph` and `compute_torch` (device tensors on CUDA) return
all of them, and so does the torch-sim model in its output dict on every call (#477); the ASE calculator stores
`charges` and `dipole`, so `atoms.get_charges()` and `atoms.get_dipole_moment()` work:

```python
res = model.compute(ion)
print(res["charges"], res["dipoles"], res["dipole"])
print(ion.get_charges(), ion.get_dipole_moment())  # through TurboMACECalculator
```

The engine keeps these values to the end of the call instead of reusing their memory (`add_output`), at most 32
bytes per atom; the per-system sums of the total dipole are fixed-order on both devices, so repeated calls give
the same bits.

(polar-field-response)=
## Field response: Born effective charges and polarisability

`compute(atoms, response=True)` (#545) adds the derivatives of a polar model in the uniform external field
`E = atoms.info["external_field"]` (V/Angstrom), by central finite differences in the field (six more evaluations of the
batch, a pair per field axis; step `1e-3` V/Angstrom in fp64 and `1e-2` in fp32, error `O(step^2)`; an exact path
through the field input is not done):

| Key | Shape | Definition | Unit |
| --- | --- | --- | --- |
| `becs` | `(N, 3, 3)` | `Z*[i, a, b] = dF_{i,b} / dE_a` (field axis `a`, force axis `b`) | e |
| `polarizability` | `(3, 3)` or `(B, 3, 3)` | `alpha[a, b] = dmu_a / dE_b`, with `mu = sum_i (q_i r_i + p_i)` | e Angstrom^2 / V |
| `polarization` | `(3,)` or `(B, 3)` | `mu / V` for a cell periodic in all three directions, `nan` otherwise | e / Angstrom^2 |
| `susceptibility` | `(3, 3)` or `(B, 3, 3)` | `alpha / (V eps0)` for a periodic cell, `nan` otherwise (`eps0` = 0.0055263494 e / (V Angstrom)) | dimensionless |

The ASE calculator returns `calc.get_property("becs", atoms)` and `calc.get_property("polarizability", atoms)`
(computed only when asked for). `VibrationResult.get_ir_intensities(becs)` gives the infrared intensities of the modes
from the BECs, `|sum_{i,b} Z*[i, a, b] u_n[i, b]|^2` for the normal-mode displacements `u_n` (km/mol, or e^2/amu).
For LO–TO splitting in a neutral crystal, supply the BECs and a clamped-ion relative permittivity to
`PhononResult.gamma_limit`. The required short-circuit force constants and tensor units are described in
{doc}`vibrations`.

Conventions. (1) PolarMACE is not variational in the field (mace-torch documents this for its
`get_polarizability`), so the force response `dF/dE` (the BECs, the issue's primary definition: the force on an atom
to first order in the field) need not equal the dipole derivative `dmu/dr`; the polarisability follows the dipole
readout, as mace-torch's default `method="dipole"`. (2) **Polarisation branch:** `mu` is taken from the positions as
given, with no wrapping. At fixed atomic charges and dipoles, shifting atom `i` by a lattice vector `R` changes
`P` by `q_i R / V`. The model's atomic charges and dipoles can also respond to the supplied images and field.
Use a consistent unwrapping convention when comparing polarisations or field derivatives along a path.
`turbomace.response.polarization_quantum(atoms)` returns the formal quanta `e a_i / V` for the cell. A charged
cell's dipole also depends on the origin. (3) The acoustic sum rule `sum_i Z*_i = 0` holds to the
rounding of the differences for a neutral periodic cell (the forces sum to zero at every field). (4) The synthetic
test models have steep responses (BECs of 1e5 e); the comparison with mace-torch uses a step of `2e-5` V/Angstrom
(agreement to 1e-6 of the magnitudes, against mace-torch's autograd through `external_field`: the double backward of
the forces for the BECs and the derivative of the dipole for `alpha`). (5) The response runs on every backend that runs
the polar model. On CUDA in fp64 the BECs, polarisability, polarisation and `FieldContributionCalculator` follow the CPU
engine to the rounding of the differences (`tests/backends/cuda/test_cuda_polar_response.py`).

## Limits

- On CUDA, small polar systems replay CUDA graphs like other models; a change of cells, periodicity, total charge,
  spin or field is a new graph key, so the call after it runs directly and the next one captures again (#427). Under
  NPT the cell changes every step, so those runs do not replay. Receiver tiles (`engine.tile_rows`, or chosen
  automatically when the untiled plan does not fit) cover each layer's conv and the ops before the long-range stage;
  the long-range stage itself (`fukui`, `lr_feat`, `lr_energy`, `node_mlp`, `dot_uvu`, `scale_uvu`) runs on the
  whole system after the tiles. The edge geometry and harmonics can be computed per tile (`tile_geometry`), as for
  other models (#445). Layer checkpointing works too (#427). Tiling the long-range stage itself is not done and
  needs a design choice (#511): its k-space sums are reductions over all atoms of a system (`S_k`, `gA`, `gB`) followed
  by per-atom sums, and its real-space sums are all pairs of a system. Its own arrays are per atom, not per edge
  (a few MB at 8000 atoms), so memory is not what limits it. A box around an open structure (`mixed_periodic`, `molecule_in_box`, `pbc` / `slab` without `polar_open_cell="given"`) runs without a
  CUDA graph (its k-vectors follow the positions).
- On Metal the six polar ops (`fukui`, `lr_feat`, `lr_energy`, `node_mlp`, `dot_uvu`, `scale_uvu`) run on the host
  CPU in float64, inside the Metal engine (Apple GPUs have no float64; the other engines compute these in float64
  too). The backbone stays on the GPU, but a polar op waits for the GPU work encoded before it, in the forward and
  the backward pass. The engine runs the ops in an order that groups the polar ops (#478), so a two-step model
  with the local electron energy (15 polar ops, as MACE-POLAR-1-S) waits 6 times per energy call and 12 times with
  forces (9 and 16 in program order, `TM_METAL_POLAR_GROUP=0`; `TM_TIMING=1` prints the count), and the k-space and
  real-space sums take the CPU's time. Counts and timing on MACE-POLAR-1-S are under
  [Metal: GPU waits](#metal-gpu-waits) below. Forces and the virial of a polar model are float64 host sums, also with
  `TM_GPU_FORCES=1`; `compute_torch` on MPS tensors copies the float32 inputs to the host and writes float32
  outputs back.
- In `pair_style turbomace` (not `turbomace/kk`), with the total charge and spin as keywords: on CUDA, the CPU and
  Metal, fully periodic boxes run on any number of ranks (#429, #641); open and slab boxes and an external field run
  on one rank (#554; {doc}`lammps`). With `domains=` (CUDA, fully periodic) they run without
  an external field (#427; see {doc}`large-systems`).
- Multipoles and field features beyond l = 1 are not supported (graph_longrange's real-space evaluator stops
  there too).

Accuracy against mace-torch is in {doc}`../accuracy`, timings in {doc}`../performance`.

### Metal: GPU waits

Measured on MACE-POLAR-1-S on an M1 Max (main eece86f6, which includes #638's convolution fix; rattled NaCl, fp32).
The program has 15 polar ops (3 `fukui`, 2 `lr_feat`, 4 `dot_uvu`, 3 `node_mlp`, 2 `scale_uvu`, 1 `lr_energy`), the
structure of the synthetic model #628 was tuned on. `TM_PROFILE=1` (or `TM_TIMING=1`) prints the waits per call:

| Order | Energy: forward / backward | Energy, forces, stress: forward / backward |
| --- | --- | --- |
| grouped (default, since #628) | 6 / 0 | 6 / 6 |
| program order (`TM_METAL_POLAR_GROUP=0`, as before #628) | 9 / 0 | 9 / 7 |

Grouping does not change the speed measurably. Wall time per call in ms: the lowest of three per-round medians of 30
calls, each variant in its own process, the three variants alternated. "Before #628" is 7d944296 with the convolution
fix applied so that 1-S loads. Atom-steps/s and peak resident memory are for main grouped. The load average was 7 to 11
throughout, so differences under about 5% are noise.

| Atoms | Calculation | Before #628 | Main, grouped | Main, `TM_METAL_POLAR_GROUP=0` | Atom-steps/s | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | energy | 15.1 | 16.0 | 14.7 | 4,000 | 1.7 GB |
| 64 | energy, forces, stress | 30.9 | 28.6 | 30.9 | 2,240 | 1.7 GB |
| 216 | energy | 24.4 | 25.0 | 23.8 | 8,650 | 1.7 GB |
| 216 | energy, forces, stress | 50.7 | 50.6 | 49.8 | 4,270 | 1.7 GB |
| 512 | energy | 35.0 | 34.0 | 34.1 | 15,100 | 1.7 GB |
| 512 | energy, forces, stress | 69.2 | 68.5 | 74.8 | 7,470 | 1.7 GB |
| 1000 | energy | 50.4 | 48.5 | 49.9 | 20,600 | 1.7 GB |
| 1000 | energy, forces, stress | 108.1 | 104.5 | 108.4 | 9,570 | 1.8 GB |

Peak memory is the same for all three builds to within 2%. With `TM_PROFILE=1` at 512 atoms, the six host polar
groups take about 0.3 ms per forward pass and the six backward groups about 0.5 ms, each including its wait. That is
about 1% of an energy, forces and stress call.

**What the remaining waits are.** Each field step runs `fukui` and `lr_feat` on the host, then three small GPU
linears and two adds (`fu*_pot`, `fu*_q`, `fu*_mixed`) that need `lr_feat`'s output, then `dot_uvu`, `node_mlp` and
`scale_uvu` on the host, then the gated readout on the GPU (four linears, two gates) that the next `fukui` needs.
Every such GPU op between two host ops costs one wait, so grouping cannot go below six: two per field step, one
for the final `fukui`, one for the local-electron-energy and `lr_energy` group. One wait per pass would need those
ops on the host float64 engine too, the whole electrostatic stage after the backbone: about 25 linear, add and gate
ops of at most 512 channels, which the CPU engine already has. The polar ops already copy their large
inputs (`mix0`, `h1`) to the host, so the extra copies are small. Not done (#478): it would save at most
the 0.8 ms above per call, and it is a change to `metal_polar.mm`'s op wrapping, not to the order.

### Adding the field-induced energy to a zero-field potential

`FieldContributionCalculator` returns the difference between two evaluations of the same polar model (or MACEField model,
{doc}`macefield`) at the same geometry, charge and spin. The first uses the uniform field in V/Å from
`atoms.info["external_field"]`, or from the optional `electric_field=` keyword, which overrides it,
and the second uses zero field. The calculator returns energy and
forces, plus Voigt stress for fully periodic cells. For example, given an ASE calculator for the
zero-field potential:

```python
from ase.calculators.mixing import SumCalculator
from turbomace.ase import FieldContributionCalculator

atoms.info["external_field"] = [0.0, 0.0, 0.05]
field_term = FieldContributionCalculator(polar_model)
atoms.calc = SumCalculator([zero_field_calculator, field_term])
energy = atoms.get_potential_energy()
```

For a field sweep at fixed geometry, the field term detects changes to `atoms.info`. Construct a
fresh `SumCalculator` after each field change because ASE's outer sum caches by geometry.
