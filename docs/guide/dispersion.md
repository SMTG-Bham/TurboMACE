# Dispersion corrections (D3, D4)
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


On MI210 (#215), `load(program, device="hip", dispersion=Dispersion(model="d4", method="pbe"))` enables an explicit host correction alongside HIP host-array inference. `compute`, `compute_graph` and CPU-tensor `compute_torch` finish HIP output readback, then synchronously add float64 host energy, requested forces/virials and supported per-atom energies. No extra position download is needed because geometry already lives on the host; HIP staging/readback remains the ordinary host-array path. The correction is not included in a native HIP evaluation or executed on AMD kernels.

The selected CPU extension must include `TURBOMACE_DISPERSION=ON`; otherwise construction fails. Charges, ATM, element/system context reuse, per-call cells/PBC and existing optional-output behavior are unchanged. D3 and D4 accept partial PBC (#428). ASE total charges follow each structure through host batching. Host D4 retains the dense EEQ memory/time limits. Resident tensor requests raise instead of copying to host or returning MACE-only outputs. This support does not enable HIP MD/relax, GPU graphs or torch-sim.

MI210 combined HIP-plus-correction accuracy passes independent host correction and CPU combined references. Controlled cost and host/transfer profiles are recorded in the integrated qualification report. Radeon remains unqualified.

TurboMACE can add a D3(BJ) or D4 dispersion correction to the energy, forces, stress and per-atom energies
of a model, in the same call as MACE. You configure it once, when loading the model; every front end
(`compute`, ASE, torch-sim, the torch op, `relax`, `md`, `MultiGPU`) then returns the corrected values.

| | |
| --- | --- |
| Models | D3 with Becke-Johnson (default) or zero damping, D4 with its EEQ charge model, DFT-D2; optional three-body ATM term (D3, D4) |
| Devices | CUDA (on the GPU); CPU, Metal and explicit HIP host-array correction on the host (float64, OpenMP; HIP MI210-qualified) |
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
| `model` | `"d3"` | `"d3"`, `"d4"` or `"d2"` (DFT-D2) |
| `damping` | `None` | D3 only: `"bj"` (default, Becke-Johnson), `"zero"` (zero damping), `"zerom"` (D3M(0)) or `"bjm"` (D3M(BJ)). D4 has BJ damping, D2 its own. |
| `method` | none | Functional name from the bundled parameter tables (case-insensitive, e.g. `"pbe"`, `"r2scan"`, `"b3lyp"`). Required unless `parameters` is given; an unknown name raises `ValueError`. |
| `atm` | `None` | Three-body ATM term. `None` means off for D3 and on for D4. |
| `parameters` | none | Explicit damping parameters in atomic units instead of `method`/`atm`: `s6, s8, a1, a2, s9, alp` (D3 BJ) plus `ga, gc, wf` (D4); `s6, s8, rs6, rs8, s9, alp` (D3 zero damping) plus `bet` (D3M(0)); `s6, s8, a1, a2, s9, alp` again for D3M(BJ); `s6, d` (D2). `a2` is in bohr; `s9` switches ATM. |
| `cutoff` | none | Override any of `cn`, `disp2`, `disp3` in Å (defaults: 40 bohr for D3 coordination numbers, 30 bohr for D4's, 60 bohr pair, 40 bohr ATM). |
| `skin` | `0.5` | Å of extra range for reusing the dispersion neighbour list; `0` rebuilds every call. |
| `charge` | `None` | D4 only: one total charge for every system. `None` reads it per structure (see below). |
| `ewald` | `"upstream"` | D4 only, periodic EEQ: `"upstream"` keeps the dftd4 reference convention, `"converged"` uses the converged Ewald sum. |

`config.resolved_parameters` returns the parameters that will be used, with cutoffs in bohr. Shorter
cutoffs make the correction cheaper but change the result; check them against the defaults first.

MACE and the dispersion term keep separate neighbour lists, since their ranges differ: the front end's
`skin` controls MACE's list and `Dispersion.skin` the dispersion one.

## DFT-D2 and the D3 zero damping

`Dispersion(model="d3", method="pbe", damping="zero")` uses the zero damping of Grimme et al. (2010),
`f_n = 1 / (1 + 6 (r / (s_r,n R0))^-alpha_n)` with `s_r,6 = rs6` (a per-functional parameter), `s_r,8 = rs8 = 1`,
`alpha_6 = alp = 14` and `alpha_8 = alp + 2`, and `R0` the reference van der Waals radius of the pair. The ATM term
(`atm=True`) is the same as with BJ damping. `Dispersion(model="d2", method="pbe")` is DFT-D2 (Grimme 2006): a
fixed `C6` and `R0` per element (H to Xe, `C6_ij = sqrt(C6_i C6_j)`, `R0_ij = R0_i + R0_j`), Fermi damping
`1 / (1 + exp(-d (r / R0_ij - 1)))` with `d = 20`, the per-functional `s6`, no coordination numbers and no
three-body term; a heavier element raises an error.

The modified dampings of Smith et al. (2016) are `damping="zerom"`, D3M(0), whose damping argument is
`r / (s_r,n R0) + beta R0` (`beta` is the dimensionless parameter `bet`; with `bet = 0` it is the zero damping), and
`damping="bjm"`, D3M(BJ), the rational damping with its own parameter set (the same kernel as `"bj"`). Both bundle
`b2plyp`, `b3lyp`, `b97d`, `blyp`, `bp86`, `lcwpbe`, `pbe` and `pbe0`.

The bundled functional tables are small: zero damping has `pbe`, `pbe0`, `b3lyp`, `blyp`, `bp86`, `tpss`, `revpbe`
and `b97-d` (`s6 = 1`), D2 has `pbe`, `blyp`, `bp86`, `tpss`, `b3lyp` and `b97-d`. For another functional pass
`parameters=`. The zero-damping and D3M tables and kernels agree with simple-dftd3 1.7.0 (pinned energies, gradients
and virials of molecules and a periodic cell, `tests/fixtures/dispersion/simple-dftd3-1.7.0`, used only as a black-box
oracle: no code or data of it is bundled); DFT-D2 was checked against an independent NumPy sum of Grimme's formula
(simple-dftd3 has no D2). The C++ and CUDA kernels agree with each other to rounding. These variants run wherever the
D3(BJ) correction runs (CUDA, and CPU, Metal and HIP host-array on the host); the default D3(BJ) results are unchanged
bit for bit.

## FourierD3: reciprocal-space D3 for large periodic cells

`turbomace.FourierD3` is the method of Valeeva et al., arXiv:2607.15103 (2026), for fully periodic cells: the C6
reference tensor is decomposed once into a low-rank sum of products of atom-centred factors, so the BJ-damped
dispersion lattice sum of each rank and element pair is evaluated in reciprocal space (smooth particle mesh Ewald,
`summation="mesh"`, or the explicit reciprocal vectors up to `k_cut`, `summation="direct"`, the paper's converged
reference), with no real-space cutoff on the dispersion sum. Only the coordination numbers keep a short cutoff
(`cn_cutoff`, 6 Å).

```python
from ase.build import bulk
from turbomace import FourierD3

atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (10, 10, 10)
d3 = FourierD3("pbe", device="cuda")                  # or "cpu"; mesh 64^3 chosen from the atom count
res = d3.compute(atoms)                               # energy (eV), forces (eV/A), stress (eV/A^3)
print(d3.info)                                        # mesh, B-spline order, rank, rank_error, cn_edges
```

### Native FourierD3 as a model correction (opt-in)

Real-space `Dispersion` stays the default everywhere. To use FourierD3 instead, pass an instance in its place:

```python
import turbomace
from turbomace import FourierD3

model = turbomace.load("model.tmace", device="cuda", dispersion=FourierD3("pbe"))
# every driver that takes dispersion= forwards it: TurboMACECalculator, relax, md, PIMD, torch-sim, i-PI
```

The model then adds, for every fully periodic system of a call, FourierD3 evaluated by native kernels (#551): the
coordination numbers from a cell list (no stored edges), the rank factors, B-spline spreading onto one mesh channel
per element and rank, a real-to-complex FFT (cuFFT on CUDA; a built-in mixed-radix FFT on the host, OpenMP), the
reciprocal-space sum with the transform of the potential tabulated per cell and mesh (rebuilt only when the cell
changes), the inverse FFT, the gather, and the analytic forces and strain derivative (no autograd). It runs on CPU
and CUDA models, and on the host (float64) with Metal models; not on HIP. Per-atom energies (`node_energy`) are
the self term plus half of each atom's share of the reciprocal sum. A system that is not fully periodic raises
`ValueError`. The native kernels use mesh summation (`summation="direct"` is the reference only) and B-spline orders
up to 12, at most 32 elements per system, and ignore `device`, `skin` and `k_cut` (the model's device decides). The
standalone `FourierD3(...).compute` keeps the torch reference by default; `FourierD3(..., backend="native")`
evaluates the native kernels there too. In LAMMPS the `fourier_d3` keyword of `pair_style turbomace` adds the same
correction ({doc}`lammps`).

The native results match the torch reference within the exact-mode accuracy targets (1e-10 eV/atom, 1e-9 eV/Å,
1e-10 eV/Å³) on CPU and CUDA, for triclinic cells, meshes with and without Nyquist planes, odd mesh sizes and
mesh spacings (`tests/dispersion/test_fourier_d3_native.py`, `tests/backends/cuda/test_cuda_fourier_d3.py`). The
low-rank C6 decomposition is computed natively (Jacobi eigensolver) and agrees with NumPy's to rounding. On CUDA
the spreading adds with float64 atomics, so repeated calls agree to rounding rather than bit for bit; the host
results do not depend on the thread count.

### The torch reference

`FourierD3(...)` without `backend` is the torch implementation that the native one matches. It is **a modified model**: it reproduces
neither the finite-cutoff D3 numbers of `Dispersion` nor ATM (there is no three-body term), because the coordination
counting function is the paper's smooth one (it vanishes at `cn_cutoff` instead of tending to a constant) and the
dispersion sum is not truncated. Structures that are not fully periodic with a nonsingular cell raise `ValueError`;
there is no fallback to real-space D3. Options: `mesh` (an integer or three; default the paper's Table 1 by atom
count: 16, 32, 64, 128 for up to 200, 2000, 20000 and more atoms), `order` (even B-spline order, default 6),
`rank_tol` (largest relative error of the reference C6, default 1e-4: rank 2 for Cu, below 10 for ordinary element
sets) with `max_rank`, `cn_cutoff` and `k_cut`. The computation is float64 torch (`torch.fft`) on the CPU or CUDA,
with forces and the strain derivative from autograd; per-atom energies are not available.

For smooth coordination numbers, choose `cn_cutoff` strictly above the largest pair radius for the elements
in the structure. This bound is twice the largest D3-scaled covalent radius, since periodic images can also
interact. Smaller cutoffs and equality raise `ValueError`.

Use `mesh_spacing` in Å to select a mesh for each cell. For example, `FourierD3("pbe", mesh_spacing=0.6)` takes
the length of each lattice vector, divides it by 0.6 Å and rounds up, with at least four points per axis.
This works for triclinic cells. `d3.info["mesh"]` reports the dimensions for the last structure. The stress uses
these dimensions throughout the strain derivative. An explicit `mesh` keeps the same dimensions as the cell changes.
Each atom deposits coefficients only into its own element’s mesh. For `N` atoms, spline order `p` and
decomposition rank `R`, the temporary array of weighted coefficients holds `N × p³ × R` float64 values.
The FFT grid still has one set of `R` channels per element.

For repeated evaluations, `FourierD3("pbe", skin=0.5)` keeps an extra 0.5 Å of coordination neighbours.
The list can be reused across displacements and cell strains while the skin covers the motion.
`d3.info["cn_rebuilt"]` reports whether the last structure required a rebuild. The default `skin=0` builds
at the coordination cutoff on every call. The timings below used that default.

Checked in `tests/dispersion/test_fourier_d3.py`: the Fourier transform of the potential against quadrature; the
paper's stated 0.0025 (0.0020 per bohr for the derivative) maximum difference of its counting function from the
standard one; the decomposition error; the direct sum against an independent real-space lattice sum with a
continuum tail and the exact (not decomposed) C6 (relative 3e-6); the mesh energy, forces and stress converging
to the direct sum (energy error 1e-6 eV at mesh 12, 4e-11 eV at 32 for a 6-atom triclinic cell); forces and
stress against finite differences; and CUDA against the CPU.

Cost, energy + forces + stress per call, PBE, rattled crystals, the mesh from Table 1 (32, 64, 128). Real-space
D3(BJ) is the native `Dispersion` with its neighbour list reused across the calls (as in a molecular-dynamics step),
at a 15 Å pair cutoff (`cutoff={"disp2": 15}`) and at the default 60 bohr (31.7 Å). Native FourierD3 builds its 6 Å
coordination graph in every call; "new cell" changes the cell every call, which rebuilds its per-cell k-space
table (an NPT step). The torch reference column includes its NumPy graph build. Measured on BlueBEAR in December
2026 (A100 80 GB; 16 threads of a shared Ice Lake node); the full tables are on issue #551.

| Device | System | Atoms | Native FourierD3 | new cell | Real-space D3, 15 Å | 31.7 Å | Torch FourierD3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A100, fp64 | Cu | 1,372 | 0.26 ms | 0.28 ms | 0.46 ms | 1.1 ms | 15 ms |
| A100, fp64 | Cu | 32,000 | 2.4 ms | 2.8 ms | 7.7 ms | 23 ms | 111 ms |
| A100, fp64 | Cu | 256,000 | 16 ms | 17 ms | 63 ms | 189 ms | not run |
| A100, fp64 | NaCl | 4,096 | 0.50 ms | 0.67 ms | 0.66 ms | 1.7 ms | 29 ms |
| A100, fp64 | NaCl | 262,144 | 17 ms | 18 ms | 36 ms | 103 ms | not run |
| A100, fp64 | H, C, N, O | 1,536 | 0.33 ms | 0.50 ms | 0.56 ms | 1.6 ms | 63 ms |
| A100, fp64 | H, C, N, O | 107,811 | 13 ms | 16 ms | 33 ms | 109 ms | not run |
| 16 Ice Lake threads | Cu | 1,372 | 3.1 ms | 3.9 ms | 23 ms | 38 ms | 58 ms |
| 16 Ice Lake threads | Cu | 256,000 | 324 ms | 355 ms | 4,021 ms | 7,266 ms | not run |
| 16 Ice Lake threads | NaCl | 4,096 | 14 ms | 27 ms | 34 ms | 59 ms | 246 ms |
| 16 Ice Lake threads | H, C, N, O | 1,536 | 8.2 ms | 15 ms | 29 ms | 55 ms | 251 ms |
| 16 Ice Lake threads | H, C, N, O | 107,811 | 467 ms | 776 ms | 2,062 ms | 3,965 ms | not run |

From about 10^3 atoms up, native FourierD3 is faster than real-space D3 at both cutoffs on both devices, for every
system measured (also water and the sizes in between). The margin is smallest on the A100 against the 15 Å cutoff
just after the mesh grows (NaCl at 4,096 atoms on a 64³ mesh: 0.50 against 0.66 ms, and a tie at 0.67 ms when the
cell changes every call); it is 2-4x at 10^5 atoms on the A100 and 4-11x on the CPU. The cost is linear in the
atoms at a fixed mesh and grows with the number of elements (one set of mesh channels per element). These are
FourierD3's own numbers (the modified coordination function and no cutoff), not the finite-cutoff D3 values.
Energies agree between CPU and CUDA to rounding.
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

D3 and D4 handle molecules, slabs, wires and bulk. The pair, three-body and coordination-number sums run only
along the periodic directions, so a slab or wire has no images across its vacuum, whatever its length.

The CPU terms list the periodic images within the largest cutoff. A cell too thin for it is refused before
anything is allocated: more than 32000 images along a direction, or (#490) more than 2^28 image sites (images
times atoms) when a direction needs more than one image on each side and 2^31 - 1 otherwise (the neighbour
search's limits, which `TM_NL_MAX_POINTS` raises) give
`RuntimeError: the cell is too thin for the dispersion cutoff`.

D4's charge model (EEQ) is the exception: for any periodic cell it sums the Coulomb interaction with a 3D Ewald
sum, as dftd4 (multicharge) does, so a slab's charges see its images across the vacuum. For a neutral,
nonpolar slab they converge quickly with the vacuum length; keep 15-20 Å of vacuum for polar slabs. This differs
from dftd4 4.2.0, which treats a partially periodic cell as fully periodic in every sum: with vacuum longer than
the dispersion cutoffs (31.8 Å for the pair sum by default) the two agree (#428).

A slab or wire may have a zero (or dependent) cell vector along its non-periodic directions, as ASE's
`Atoms(pbc=[1, 1, 0], cell=[a, b, 0])` does: D3 gives the result of any vacuum vector. D4's Ewald sum needs those
images, so it raises `RuntimeError` ("needs a cell of non-zero volume") for such a cell; give the vacuum a vector
(#490).

## Graph and tensor interfaces

The short-range MACE graph does not describe the whole geometry, so `compute_graph`, `compute_torch` and
{func}`turbomace.torch_op.energy` need `cells` (`(S, 3, 3)`, Å, row vectors) and `pbc` (`(S, 3)` or `(3,)`
booleans) when dispersion is configured, and optionally `total_charges`. Leaving them out raises
`ValueError`. See {doc}`compute` for these interfaces. `dE_dstrain` in the result includes the correction.

## Metal

`load(program, device="metal", precision="fp32", dispersion=Dispersion(...))` evaluates MACE on the Apple GPU and
adds the float64 host D3/D4 correction to its outputs, in every front end: `compute`, `compute_graph`,
`compute_torch` (CPU tensors and resident float32 `mps` tensors), the torch op, the ASE calculator, torch-sim on
`device="mps"`, `relax` and `md`. On host arrays and CPU tensors the outputs stay float64 and the correction is
exactly the CPU model's. On `mps` tensors it is computed on the host from the float32 positions as given
(one host copy of the positions) and added to the float32 outputs; `cells` and `pbc` may be host arrays or
`mps` tensors. The host correction runs on the CPU threads (`OMP_NUM_THREADS`), not overlapped with the GPU
evaluation, and the host D4 limits below apply.

## Limits

- **Metal:** MACE runs on the Apple GPU in float32 and the correction on the host in float64 (see below). It
  is not computed on the GPU.
- **Gaudi2 (`device="hpu"`):** D3(BJ) without ATM runs on the card in float32 (about 1e-7 eV/atom and
  2e-7 eV/Å from the float64 host code); D4 and ATM run on the host on a thread during the card's step.
  `TM_GAUDI_D3=host` keeps D3 on the host. See {doc}`gaudi`.
- **Large D4 systems on the CPU:** the CPU keeps the EEQ charge-model matrix in memory. Below 1024 atoms it
  solves it by dense LU (`8 (N+1)^2` bytes, `N^3` time); from 1024 atoms by MINRES on a packed symmetric
  copy (about `4 N^2` bytes, `N^2` time per iteration, see below). Building the matrix and the charge
  gradient stay `N^2` per call. Above 10,000 atoms creating the context warns (`TurboMACEWarning`); above
  half of the physical memory (or `TM_EEQ_MAX_BYTES`) the evaluation raises `RuntimeError`. Use a CUDA
  model or D3 for systems of this size.
- **ATM on the CPU** with the default 40 bohr cutoff is still the most expensive term (see the timings below);
  consider whether you need it.
- **CUDA synchronisation:** a corrected call checks its neighbour-list cache on the host, so it is not fully
  asynchronous and cannot be captured in your own CUDA graph. MACE's internal graph replay is unaffected.
- **Derivatives:** first-order only through the torch op, as for MACE itself; cells and charges with
  `requires_grad=True` are rejected.
- **Builds without the component** (`TURBOMACE_DISPERSION=OFF`) raise `RuntimeError` at load. A CUDA model
  never falls back to the CPU implementation.

`model.dispersion_stats` reports per-system evaluations, rebuilds and allocations if you need to check that
the neighbour-list reuse is working. On the CPU, `TM_PROFILE=1` prints the time of each dispersion stage.

## CPU performance

The CPU (host) terms mirror the CUDA kernels and agree with them within the parity tests' tolerances
(`rtol=1e-10`, `atol=1e-11`). Three host-only paths (#317) make the expensive parts cheaper; each keeps the
previous code behind a switch read when a context is created ({doc}`../reference/configuration`):

- **Vector three-body (ATM) kernel** (`TM_ATM_SIMD=0` restores the scalar triangle loop): the triangles of
  one (anchor, site) pair are screened and evaluated four at a time, with a vector cube root for the damping
  (correctly rounded except within about `1e-8` ulp of a rounding boundary). The same triangles are
  accepted; energies, forces and virials change at rounding level (the sums over a pair's triangles run in
  four lanes).
- **Per-atom-pair C6 table** for the vector kernel (`TM_C6_CACHE_MB`, default 256): the C6 products of every
  ordered atom pair, `8 N^2` bytes for energies and `24 N^2` bytes with forces, built once per evaluation and
  used while it fits the limit (with forces up to 3344 atoms by default; 157 MB at 2560 atoms). The table
  holds exactly the values the kernel forms without it: the same bits.
- **MINRES for the D4 charges** from 1024 atoms (`TM_EEQ_MINRES=n` moves the threshold, `0` keeps the dense
  LU for every size): Jacobi-preconditioned MINRES on a packed symmetric matrix (half the memory of the LU's,
  27 MB instead of 52 MB at 2560 atoms), the forward and the adjoint (force) solve. It refines until the
  normwise backward error is at most `2^-48` (about 100 iterations at 2560 atoms) and raises if it cannot
  reach `1e-13`. Charges, energies and forces agree with the LU to about `1e-12` relative, and the charges do
  not depend on the thread count.

As before, the per-thread buffers of the ATM term are reduced in thread order, so a given thread count gives
the same bits on every run; different thread counts agree to rounding.

The vector ATM kernel was rescheduled in #512 (`TM_ATM_SIMD=1` keeps that of #317 for A/B). It evaluates the
same triangles with the same formulas and sums them in the same order; what changed is how the work is laid
out for the processor:

- the cube root of the damping and the energy/gradient pass each run as two shorter passes (a triangle's
  chain of dependent operations is long, and shorter chains let more triangles overlap);
- each atom's gradient and `dE/dCN` share one per-thread record, updated with one vector add per triangle;
- a C6 table of at least 32 MiB (about 1200 atoms with forces) is prefetched ahead of the triangles that read it;
- the anchors are shared between the threads by cost instead of round-robin (the first atoms own far more
  triangles than the last ones); the context keeps the assignment and reassigns only when the thread count or
  an anchor's number of sites within the cutoff changes. The per-thread scatter buffers also belong to the
  context and only grow, so an evaluation allocates nothing for them after the first calls (they stay
  allocated, at most `4 n + 4` doubles per thread, until the context is released).

On one thread the energies, virials and atomic energies keep their bits; the forces keep them in builds
without hardware FMA and differ by about `1e-15` of the largest force otherwise (the new kernel adds the
products of its force sums unfused, where the compiler had fused one). On several threads the anchors go to
other threads' buffers, so results differ from the #317 kernel at rounding level (energies excepted, they are
summed per anchor). Milliseconds per warm call, #317 kernel / #512 kernel (SrTiO3, default cutoffs, energy,
forces and virial; both kernels in one process, calls alternated, median of 5-9 calls; a shared Ice Lake
node with 16 cores, job 62804156; the generated table below is a separate run on an exclusive node, job 62869999):

| Atoms | Threads | D3 + ATM | D4 + ATM |
| ---: | ---: | --- | --- |
| 40 | 1 | 637 / 540 (1.18x) | 634 / 540 (1.17x) |
| 40 | 16 | 73.1 / 45.6 (1.60x) | 68.8 / 45.1 (1.53x) |
| 320 | 1 | 5397 / 4617 (1.17x) | 5538 / 4755 (1.17x) |
| 320 | 16 | 378 / 306 (1.24x) | 406 / 337 (1.21x) |
| 1080 | 16 | 1429 / 1209 (1.18x) | |
| 2560 | 1 | 54608 / 43631 (1.25x) | |
| 2560 | 16 | 3910 / 3096 (1.26x) | 4019 / 3858 (1.04x; spread 3610-5084 / 3131-3973) |

In this build the #317 kernel ran 1-2% slower than in a build of main (320 atoms, alternating processes), so
against main the gains are about that much smaller (320 atoms D3 + ATM: 1.16x on one core, 1.22x on 16). The
three-body term is still most of a corrected CPU call (about 19 ns per triangle on one core before, 16 ns
after).

Milliseconds per warm call on one Ice Lake socket of an exclusive node, with the #512 kernel (generated by
`python -m bench.report`):

```{include} ../_generated/cpu_dispersion.md
```

At 2560 atoms D4 spends most of its time building the charge-model matrix and its gradient (both `N^2`), not in the
solve. With the default `ewald="upstream"`, about 90% of a matrix entry is its real-space lattice sum: the
Ewald parameter that balances the upstream sums over two cells in each direction is small (0.03-0.1 per bohr
for 320-8640 atoms of SrTiO3), so the real-space part reaches 56-205 bohr, beyond the cell, and an entry sums
15-52 periodic images with two error functions each, against 124 reciprocal vectors (measured in #512).
