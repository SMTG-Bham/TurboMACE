# Dispersion corrections

Many DFT functionals miss the London dispersion (van der Waals) attraction, so DFT calculations often add an empirical correction such as Grimme's D3. A MACE model reproduces only what its training energies contained. If those energies were computed **without** a dispersion correction, add one here. Do not add one if the training data already included it.

Choose the functional and damping convention of the reference data. For a PBE model of MgO, enable D3 with Becke–Johnson (BJ) damping at load time.

```python
from ase.build import bulk
import turbomace as tm

atoms = bulk("MgO", "rocksalt", a=4.21)
model = tm.load("model.tmace", device="cuda", dispersion=tm.Dispersion(model="d3", method="pbe"))
result = model.compute(atoms)
print(result["energy"], result["forces"], result["stress"])  # eV, eV/Å, eV/Å³
```

The corrected model returns total energies, forces and stress through the usual interfaces. `dispersion` is a load option, so `TurboMACECalculator` and the drivers also accept it with a model path. To measure the correction itself, subtract the energy of the same model loaded without `dispersion` on the same geometry.

## Choose a correction

| Correction | Settings and scope |
| --- | --- |
| D2 | `model="d2"`. Grimme's pairwise DFT-D2 for elements H through Xe, with its own damping. No three-body term. |
| D3 | `model="d3"`. Choose `damping="bj"` (default), `"zero"`, or the modified D3M forms `"bjm"` and `"zerom"`. With bundled method parameters, the three-body term is off by default. |
| D4 | `model="d4"`. Charge-dependent correction with BJ damping only. With bundled method parameters, the three-body term is on by default. |

Set `method` to a functional name from the bundled tables. BJ damping covers the most functionals; D2, zero and D3M damping cover fewer, and an unknown name raises `ValueError`. Otherwise give explicit damping `parameters` in atomic units, with `a2` in bohr. `resolved_parameters` shows the values in use.

`atm=True` or `False` switches the three-body Axilrod–Teller–Muto term of D3 and D4. It costs much more than the pairwise term. In MD you can [evaluate it every few steps](md.md#evaluate-d4-or-the-three-body-term-every-few-steps). Explicit `parameters` set it through their own `s9`, so do not combine them with `atm`.

`cutoff={"disp2": ..., "disp3": ..., "cn": ...}` overrides the pairwise, three-body and coordination-number cutoffs in Å. The defaults are 31.8 Å, 21.2 Å and 21.2 Å (15.9 Å for D4 coordination numbers). Shorter cutoffs change the energy and forces. `skin` (Å, default 0.5) is the dispersion neighbour-list skin, independent of the MACE skin.

## Total charge for D4

D4 uses atomic charges from a charge-equilibration model, so it needs each structure's total charge. Set `atoms.info["total_charge"]` on each charged structure. For ASE structures, TurboMACE reads that field first, then `atoms.info["charge"]`, and otherwise assumes zero. Per-atom initial charges do not supply the system total. A fixed `Dispersion(charge=q)` applies to every structure and rejects a conflicting value.

Real-space terms use images along each periodic axis. D4's charge equilibration uses a three-dimensional Ewald sum for any periodic system. Give slabs and wires a nonzero-volume cell and check convergence with vacuum thickness. By default this sum follows the reference dftd4 implementation. `ewald="converged"` uses fully converged lattice sums instead. The host D4 solver needs memory proportional to the square of the atom count, so use CUDA or D3 for large systems.

## Devices and graph inputs

CUDA evaluates the correction on the GPU. A model there takes D3 with Becke-Johnson damping of a whole batch in one set of kernels when the three-body term is off and no structure has more than 2,048 atoms, or 4,000 where every structure has at least 1,000. It sums over atom pairs and their periodic images and needs no neighbour list. Other calls evaluate one structure after the other. D3 and D2 of a structure of 2,048 atoms or more also need no list: the atoms are sorted into bins for every call, and the kernels find the pairs from the geometry. Smaller structures with D2 or zero damping keep a neighbour list (see [CUDA performance](#cuda-performance)). The three-body term of D3 takes a list of its own from 512 atoms, which ends at the cutoff of that term and needs about 10 KB per atom of water. D4 keeps a list for its coordination numbers and that term, and from 512 atoms finds the other pairs from the geometry too. Its list then needs about 12 KB per atom of water instead of 283. CPU and Metal use the host. HIP uses the host by default for host arrays and CPU tensors. Set `TM_HIP_DISPERSION=1` before loading a HIP model to use [experimental AMD kernels](hip.md#try-amd-dispersion) with host arrays or resident ROCm tensors. The correction uses float64, with one exception: beside a model in `fp32` or `mixed`, D3 and D2 without a neighbour list evaluate the terms of the atom pairs in float32, D3 and D4 do so with the three-body term of any structure, and all add them up in float64. Energies then change by about 1e-9 eV/atom (up to 5e-8 in cells of a few atoms) and forces by up to 5e-8 eV/Å, at least eight times less than the model's own error in `fp32`. `TM_D3_FP32=0` keeps float64 there. On the CPU the three-body term alone is evaluated in this way (see [CPU performance](#cpu-performance)). Per-atom virials (`atom_virial=True`) are unavailable with a dispersion correction. See the [capabilities](../reference/capabilities.md) for details.

On an Intel Gaudi2 card (`device="hpu"`, in development), D3(BJ) without the three-body term runs on the card in float32 (about 1e-7 eV/atom and 2e-7 eV/Å from the float64 host code); D4 and the three-body term run on the host on a thread during the card's step. `TM_GAUDI_D3=host` keeps D3 on the host. See the [Gaudi2 guide](gaudi.md).

With an explicit MACE graph, also pass the full cells and periodicity to `compute_graph` or `compute_torch`, plus `total_charges` for charged D4 systems.

## FourierD3 for periodic cells

For fully periodic cells, `dispersion=tm.FourierD3("pbe")` selects a reciprocal-space variant of D3(BJ). It sums the pairwise term on a mesh, with no real-space cutoff. Its coordination numbers also use a different counting function, so its energies differ from `Dispersion(model="d3")`. It has no three-body term.

```python
model = tm.load("model.tmace", device="cuda", dispersion=tm.FourierD3("pbe"))
```

It runs on CPU, CUDA and Metal models, not HIP. Structures that are not fully periodic raise `ValueError`. Inside a model it supports at most 32 elements per structure. The LAMMPS pair style offers FourierD3 only, through its `fourier_d3` keyword; see [LAMMPS](lammps.md). See the [FourierD3 API](../reference/modules/fourier_d3.rst) for the mesh options.

By default the mesh has at least 16, 32, 64 or 128 points per axis for up to 200, 2,000, 20,000 and more atoms, and at most 0.8 Å between points along each lattice vector. PBE energies are then within about 0.1 meV/atom of a converged mesh, and forces within about 0.5 meV/Å. Functionals with a smaller damping radius, such as revPBE and BLYP, have errors a few times larger. For tighter results set `mesh_spacing=0.6`. Vacuum adds mesh points too, so for a molecule in a large box use `Dispersion`.

`MD`, `Relaxation` and each LAMMPS `run` choose the default mesh from their first cell and keep it as the cell changes, so the energy has no jumps. If a cell vector grows until its points are more than 1 Å apart, for example when a compressed cell expands, it gets a quarter more points. The errors just before that are 2 to 4 times those at 0.8 Å, and the energy steps once by up to that error. To avoid both, set `mesh` for the largest cell you expect.

Separate calculations each choose a mesh from their own cell. Set `mesh` to use one mesh for an equation of state, for elastic constants, or when ASE or another program changes the cell. `mesh_spacing` always follows the current cell.

## Fixed-charge electrostatics

For a Coulomb term between fixed point charges, add `tm.Electrostatics` to the model with `tm.SumModel`. Choose `"ewald"`, `"pme"` (particle-mesh Ewald) or `"dsf"` (damped shifted force). Ewald and PME need a fully periodic cell. DSF also works for open systems. This continues the MgO example above, with formal charges of +2 and −2.

```python
atoms.set_initial_charges([2.0 if s == "Mg" else -2.0 for s in atoms.get_chemical_symbols()])  # e
coulomb = tm.Electrostatics("pme", cutoff=10.0, alpha=0.35, device="cuda")
total = tm.SumModel(model, coulomb)
result = total.compute(atoms)
```

`cutoff` is in Å and `alpha` in Å⁻¹. Ewald and PME choose their reciprocal grid from the cell of each structure, so the accuracy does not depend on its size. Default Ewald forces are converged like the real-space sum at the cutoff. For charges of ±1, default PME forces are within about 0.3 meV/Å and energies within about 0.01 meV per atom. These errors grow with the square of the charges. MD and relaxation keep the grid of the input cell. To compare energies across cell sizes, such as an equation of state, set `grid` yourself so that it does not change between points.

`SumModel` runs on CPU and CUDA, with every component on the same device. Use it with `compute`, MD and relaxation. See the [potential API](../reference/modules/turbomace.rst).

## CUDA performance

Milliseconds of an NVE step of 0.5 fs at 300 K with MACE-MPA-0 in fp32, without D3 and with D3(BJ), and the peak of the GPU memory of the run in MiB. "List" is `TM_D3_LIST=1`, the way of versions up to 0.1.1.

| GPU | Structure | No D3 | D3, list | D3 | Memory, list | Memory |
| --- | --- | --- | --- | --- | --- | --- |
| B200 | 5,184 atoms of water | 2.4 | 6.0 | 3.7 | 3,199 | 2,193 |
| B200 | 12,288 atoms of water | 5.2 | 12.7 | 7.1 | 5,241 | 2,803 |
| B200 | 41,472 atoms of water | 17.6 | 44.7 | 22.9 | 13,733 | 5,417 |
| B200 | 98,304 atoms of water | 41.4 | 99.8 | 53.5 | 29,843 | 8,115 |
| B200 | SrTiO₃, 40,000 atoms | 15.6 | 34.3 | 20.0 | 15,441 | 4,931 |
| A100, 40 GB | 12,288 atoms of water | 15.6 | 29.3 | 18.5 | 4,800 | 2,386 |
| A100, 40 GB | 98,304 atoms of water | 127.9 | 241.9 | 149.8 | 29,290 | 7,562 |

Measured on 2 January 2027. With `TM_D3_FP32=0`, the way of models in `fp64`, a step with D3 takes 5 to 10% longer. The cost of D3 grows with the number of atoms and with the density, and D3 alone hardly needs memory.

## CPU performance

The pair terms and the coordination numbers of D2, D3 and D4 need no neighbour list, which would hold about 14,000 neighbours of 16 bytes for each atom of water. They are evaluated in one of two ways:

- Periodic systems of fewer than 900 atoms (1,600 on CPUs without AVX-512) with Becke-Johnson damping (also the modified one) take sums over the periodic images of each atom pair. The geometry enters the terms only through these sums, so one or two passes over the pairs give the energy, forces and stress. Molecules and cells larger than about the cutoff do not use them.
- Everything else sorts the atoms into columns in every evaluation. The neighbours of an atom are then a few runs of atoms that lie next to each other in memory.

Results agree with those of neighbour lists to rounding and do not depend on the number of threads. `TM_D3_IMAGES=0` turns the first way off, and `TM_D3_LIST=1` the second one.

The three-body term of D3 and D4 also takes its triangles from the sorted columns. An atom of SrTiO₃ has about 900,000 triangles within the default cutoff, a number that grows with the square of the density. This is why D4 takes much longer than D3. `TM_ATM_SIMD=2` uses a neighbour list instead.

Beside a model in `fp32`, the terms of the triangles are evaluated in float32 and added up in float64. This makes the three-body term 1.4 to 1.8 times as fast. Energies change by less than 1e-9 eV/atom and forces by up to 6e-9 eV/Å, far less than the model's own error in `fp32`. `TM_ATM_FP32=0` keeps float64. A correction that you evaluate without a model uses float64, and so do models on Metal and HIP.

D4's charge model sums over all pairs of atoms and solves for the charges with a matrix of their interactions. Its memory grows with the square of the number of atoms: 110 MB for 5,000 atoms. Its time grows with the square too, or a little faster below 12,288 atoms (6,144 without AVX-512), where a factorisation of the matrix is faster than the iterations that larger systems take (`TM_EEQ_MINRES`). `TM_EEQ_VECTORS=0` takes these sums one pair at a time, as versions up to 0.1.1 did.

The table gives warm-call timings for the correction and the underlying model, measured with neighbour lists.

<details>
<summary>Ice Lake timings</summary>

[View the full table](../_generated/cpu_dispersion.md)

</details>
