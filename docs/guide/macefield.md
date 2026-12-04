# MACEField models (uniform electric field)

[MACE-Field](https://github.com/mdi-group/mace-field) (`mace-field-torch`, MIT licence) extends MACE with a uniform
electric field `E` as an input. The network has one field-coupled block between its interaction layers and returns
one scalar energy `E(R, E)`. The mechanical properties and the electric response follow from it:

| Quantity | Definition | Here |
| --- | --- | --- |
| forces, stress | `-dE/dR`, `-dE/d(strain) / V` at fixed field | `forces`, `stress` |
| dipole `mu` | `-dE/dE` (e Angstrom) | `dipole`, from the backward pass (no extra evaluation) |
| polarisation `P` | `mu / V` (e / Angstrom^2), periodic cells | `polarization` |
| Born effective charges | `Z*[i, a, b] = dF_{i,b} / dE_a = V dP_a / dr_{i,b}` (e) | `becs` |
| polarisability | `alpha[a, b] = dmu_a / dE_b` (e Angstrom^2 / V) | `polarizability` |
| susceptibility | `chi = alpha / (V eps0)`, dimensionless (`eps0` = 0.0055263494 e / (V Angstrom)) | `susceptibility` |

`chi` is what mace-field's calculator names `polarizability` (its `results["polarizability"]` is the relative
susceptibility in `eps0` units); TurboMACE's `polarizability` keeps the meaning it has for polar models
(`dmu/dE`, part A of #545), so the two model kinds give comparable numbers.

## Convert and run

Export needs mace-field installed (`pip install mace-field-torch`, which provides the `mace` namespace; do not install
it in an environment that has mace-torch) and a checkpoint. Running the converted model needs neither.

```python
import torch
from turbomace.export import export_model

model = torch.load("MACE-Field-BaTiO3.model", map_location="cpu", weights_only=False)
export_model(model).save("batio3-field.tmace")
```

```python
import turbomace

tm = turbomace.load("batio3-field.tmace")
atoms.info["external_field"] = [0.0, 0.0, 0.1]  # V/Angstrom
res = tm.compute(atoms, forces=True, stress=True)            # energy, forces, stress at the field; "dipole" -dE/dE
res = tm.compute(atoms, response=True)                       # + "becs", "polarizability", "polarization", "susceptibility"
```

The field is `atoms.info["external_field"]` as for polar models (not mace-field's `electric_field` key); zero when
absent. The ASE calculator (`TurboMACECalculator`) stores `results["dipole"]` on every evaluation and
`results["becs"]`, `results["polarizability"]` when asked (`atoms.calc.get_property("becs", atoms)`); changing the
field recalculates. `VibrationResult.get_ir_intensities(becs)` gives infrared intensities from the BECs.

The Born charges and the susceptibility are central differences in the field of the forces and of the analytic dipole
(six more evaluations of the batch; step `1e-3` V/Angstrom in fp64, `1e-2` in fp32; see
{ref}`field-response <polar-field-response>` in the polar guide for the shared definitions and the polarisation
convention). The polarisation is `-dE/dE / V` of the model itself, so it has no branch ambiguity: it is the single value
mace-field returns.

## Field term for another model

`turbomace.ase.FieldContributionCalculator(model, electric_field=...)` returns the energy, forces and stress at the field
minus those at zero field, for adding to another calculator's results (one class for polar and MACEField models: see
{ref}`the polar guide <polar-field-response>`; `electric_field` is optional and overrides `atoms.info["external_field"]`).

## What is supported

- Models: `MACEField` with one field block between each pair of interaction layers (`field_feats`, `field_linear`),
  hidden features of `0e` and `1o` blocks (MACE-Field-BaTiO3 and MACE-field-SiO2, the checkpoints of mace-field's
  tutorial repository), one head or several (#641: the field blocks act on the node features that every head shares,
  and the heads differ in their readouts, E0 and scale/shift; a program exports every head, each structure picking its
  own from `atoms.info["head"]`, or one named head with `export_model(model, head=...)`). The foundation model
  MACEField-MH-1 (four heads, `512x0e+512x1o`) is tested against mace-field's calculator (#641). Hidden features with
  `l >= 2`, both parities and any multiplicities are supported too (#641 part 2b). No released checkpoint we have
  inspected uses them, so they are tested on synthetic models from mace-field's constructor.
- The field blocks are read by probing the module's public API at the three unit fields, as the exporter reads
  every other linear map. Each pair of hidden blocks `(i, o)` that the field couples is a channel mixing `K` times
  the one coupling of `(l_i, 1, l_o)` to the field. With one `0e` and one `1o` block the block is lowered to
  existing ops (`field_input`, `dot_uvu`, `scale_uvu`, `linear`). Any other layout uses one `field_tp` op per block,
  which holds `K` and the coupling `C` of each pair. The export checks the factorisation and the reconstruction
  against the module on random features and fields.
- Devices: the CPU and CUDA engines (fp64 and fp32; CUDA since #641) and the Metal engine (fp32, #641; `0e` and
  `1o` hidden features only, since `field_tp` is refused on Metal at load). HIP raises `NotImplementedError` at load.
- On CUDA the field is staged before each call, so CUDA-graph replay at a changed field (as in `response=True`) reads
  the new field, and the dipole is read back from the field input's gradient after the backward pass. The layers that
  hold a field block run untiled under receiver tiling (the others are tiled). CUDA runs on one device: `domains=`
  raises.
- On Metal the field input is written on
  the host and the field blocks' `dot_uvu` and `scale_uvu` run on the host in fp64, as the polar ops do; the dipole
  comes from the float32 gradient of the field input, summed in fp64. Against mace-field's float64 calculator on the
  two tutorial checkpoints it meets the fp32 CPU engine's gates (2e-5 eV/atom, 2e-3 eV/Angstrom, the polarisation to
  2e-4 of its largest component), and `compute(response=True)` gives the Born charges and susceptibility as accurately
  as the fp32 CPU engine (within 2.1e-5 of the largest entry). MD, relaxation and per-atom virials work on both.
- LAMMPS: `pair_style turbomace ... device cpu efield EX EY EZ` ({doc}`lammps`) or `device metal` (fp32, #641), any
  number of ranks. CUDA refuses field models at load in LAMMPS (the Python CUDA engine runs them).
- The oracle in the tests is mace-field's own calculator in a separate process: its checkpoint loader rounds the field
  to float32, so the tests use fields that float32 holds exactly (a field of 0.1 V/Angstrom differs by 1.5e-9 V/Angstrom,
  9e-7 eV in the energy of a 135-atom cell).
