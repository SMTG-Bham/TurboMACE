# LAMMPS

`pair_style turbomace` runs a TurboMACE model inside [LAMMPS](https://www.lammps.org), on NVIDIA
GPUs (one GPU per MPI rank), on CPUs, or on the Apple GPU of a Mac (Metal). LAMMPS does what it always does (domain decomposition,
neighbour lists, integration, fixes, output); the pair style evaluates each rank's atoms with the
TurboMACE engine. It reads `.tmace` files directly and does not need Python at run time.
For a multihead file, `pair_style turbomace model.tmace head NAME` loads the shared backbone and the
chosen head's readouts on every rank. Omitting `head` uses the default saved in the file.

```text
plugin       load /path/to/turbomaceplugin.so
pair_style   turbomace model.tmace precision fp32
pair_coeff   * * H O
```

The pair style is a LAMMPS *plugin*: you build it against the LAMMPS you already have and load it
with `plugin load`, without rebuilding LAMMPS.

## Build the plugin

You need:

- a TurboMACE build directory containing `libturbomace_lammps.so` (`libturbomace_lammps.dylib` on
  macOS; built by default, with the CUDA engine when TurboMACE was built with CUDA and the Metal engine
  on macOS);
- the LAMMPS `src` headers of exactly the LAMMPS release you run (`lmp -h` prints it), with the
  PLUGIN package installed in that LAMMPS;
- the MPI that LAMMPS was built with.

```bash
# 1. TurboMACE, keeping the build directory
TURBOMACE_CUDA=ON pip install . -Cbuild-dir=build/release
ls build/release/libturbomace_lammps.so

# 2. LAMMPS headers (only the headers are needed), outside the repository
scripts/lammps/fetch_headers.sh stable_22Jul2025 ../lammps_src

# 3. The plugin
cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=../lammps_src/src \
      -DTURBOMACE_LAMMPS_LIBRARY=$PWD/build/release/libturbomace_lammps.so
cmake --build build/lammps            # writes build/lammps/turbomaceplugin.so
```

On macOS the steps are the same with `libturbomace_lammps.dylib` in step 3; see
[macOS and Metal](#macos-and-metal) for building LAMMPS itself there.

For CPU runs on x86-64 Linux the build also writes `libturbomace_lammps_v3.so` and `libturbomace_lammps_v4.so`
beside the library: the CPU engines built for AVX2 (x86-64-v3) and AVX-512 (x86-64-v4). At the first CPU load the
library takes the newest one the CPU runs, as the Python package does with its engine modules, and the pair style
names it in its start-up line (`on the CPU (x86-64-v4 engine)`); `TM_ISA=base|v3|v4` forces one. Keep the three
files together. On an Ice Lake Xeon a step with the portable build alone took 1.75-1.95 times as long as with the
`v4` variant, which is as fast as a library built with `-Ccmake.define.TURBOMACE_LAMMPS_MARCH=x86-64-v4`
(MACE-OMAT-0 medium, 1080 and 10985 atoms, one rank of 16 threads, #513, job 63384411). `TURBOMACE_LAMMPS_MARCH`
(for example `native`) still builds the library for one CPU, without the variants.

## Use it

A complete input for water with a MACE-OFF model is in `lammps/examples/in.water`:

```text
units           metal
atom_style      atomic
boundary        p p p
atom_modify     map array
read_data       ${data}

plugin          load ${plugin}
pair_style      turbomace ${model} precision fp32
pair_coeff      * * H O          # one element per atom type, in type order

neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes
velocity        all create 300.0 12345 mom yes rot no
timestep        0.0005           # ps
fix             nvt all nvt temp 300.0 300.0 0.05
thermo          50
thermo_style    custom step temp pe ke etotal press
run             1000
```

```bash
mpirun -np 4 lmp -in lammps/examples/in.water \
    -var model MACE-OFF23_small.tmace -var plugin build/lammps/turbomaceplugin.so -var data data.water
```

Use `units metal` (Å, eV, ps). `pair_coeff * * El1 El2 ...` gives one element symbol per atom type,
in type order; every element must be in the model. The pair style needs `newton pair on` (the
default) and atom IDs. The neighbour skin (`neighbor 1.0 bin`) is added to the model's cutoff.

### pair_style options

`pair_style turbomace <model.tmace> [keyword value ...]`

| Keyword | Values | Default | Meaning |
| --- | --- | --- | --- |
| `head` | Head name in the file | File's default | Energy head used for all atoms and ranks |
| `precision` | `fp32`, `fp64` | `fp32` | Engine precision, as in `turbomace.load` |
| `device` | `auto`, `cuda`, `metal`, `cpu` | `auto` | `auto` uses a CUDA GPU if the process sees one, else the Metal GPU (`fp32`, when every rank sees one), else the CPU; `metal` runs on any number of ranks |
| `gpu_aware` | `no`, `yes`, `auto` | `no` | Pass GPU buffers directly to MPI (see below) |
| `ghbuf` | `auto`, `no`, `yes` | `auto` | CUDA: per-edge gradient rows for the convolutions' backward pass (see below) |
| `chunk` | integer | `256` | Largest number of feature columns per message between ranks |
| `charge` | number | `0` | Polar models: the total charge of the whole structure (e) |
| `spin` | number | `1` | Polar models: its spin multiplicity |
| `efield` | three numbers | `0 0 0` | Polar and MACEField models: the external electric field `EX EY EZ` (V/Angstrom), as `compute` takes it |
| `fourier_d3` | `S6 S8 A1 A2` | off | Opt-in FourierD3 (#551): adds the reciprocal-space D3(BJ) of the whole box (atomic units, `A2` in bohr; PBE is `1.0 0.7875 0.4289 4.4407`). Boxes periodic in all three directions only; not with `turbomace/kk` |
| `fd3_mesh` | `N` or `N0 N1 N2` | by atom count | FourierD3 mesh (16, 32, 64, 128 for up to 200, 2000, 20000 and more atoms) |
| `fd3_spacing` | Angstrom | none | FourierD3 mesh from the box vectors' lengths instead (exclusive with `fd3_mesh`) |
| `fd3_cn_cutoff` | Angstrom | `6` | FourierD3 coordination cutoff |
| `fd3_order` | even integer, 4-12 | `6` | FourierD3 B-spline order |

With `fourier_d3`, rank 0 gathers every atom of the mapped types (in atom-ID order), evaluates FourierD3 on its own
device (its GPU, or the host with OpenMP threads) and scatters the forces back; its energy and virial count once.
The same native kernels serve `load(..., dispersion=FourierD3(...))` in Python ({doc}`dispersion`). Per-atom energies
are available (`compute pe/atom`), per-atom virials are not. A CUDA rank copies the positions to the GPU and the
forces back every step.

Each rank uses GPU number `local rank % visible GPUs`; set `TM_LAMMPS_DEVICE` to choose a GPU
explicitly. On the CPU, each rank runs `OMP_NUM_THREADS` OpenMP threads, and few ranks with many
threads each are fastest: on 16 cores, 2x8 (ranks x threads) was 5-15% and 4x4 11-30% slower than 1x16 (job 63384411),
since every rank also evaluates the ghost atoms owned by other ranks in the first layer and exchanges them in every
layer after it. Pin each rank to its own cores. The ghosts that are periodic images of a rank's own atoms are
folded onto those atoms (the bond keeps its vector as a shift), so one rank runs the same periodic structure as the
bare engine (#513; `TM_LAMMPS_FOLD=0` keeps every ghost as a row). At one rank the pair style reaches 93-94% of the
throughput of the bare engine on the same structure at 1080 atoms and 96-97% at 10985 atoms (16 threads; the rest
is mostly the neighbour skin's extra bonds); `bench/baselines/lammps-cpu-513-2026-11/` in the data store has the
measurements and `bench/baselines/cpu-lammps-2026-11/` where the difference went before. `TM_LAMMPS_PROFILE=1`
prints each rank's engine time record (halo exchange, convolutions, graph rebuilds) when the run ends.

Across nodes the CPU pair style scales close to linearly. On two exclusive Ice Lake nodes (2 x 36 cores each), one
rank per socket (2x36 ranks x threads per node, the best of the layouts tried on one node, ahead of 4x18, 8x9 and
18x4) ran 87,880 atoms of SrTiO3 on MACE-OMAT-0 medium 1.92 times as fast as one node (96%) in fp32 and fp64,
10,985 atoms 1.80-1.84 times (90-92%), and twice the atoms on twice the nodes at 96% of one node's rate (#513,
job 63413924; tables in `bench/baselines/lammps-cpu-513-2026-11/`). With a few ranks per node the ghost fold
changes a step by 0-3%: its gain is at one rank.

On the CPU the convolutions' backward pass handles the two directions of a bond together when both
atoms belong to the rank, and makes a second, smaller pass over the bonds that come from ghost atoms
(`TM_CONV_FUSE_PART` in [configuration](../reference/configuration.md)). What this gained when it was
made is recorded in `CHANGELOG.md` (#293).

On CUDA the convolutions' backward pass writes one row of gradients per edge and then sums them per atom
(`TM_CONV_GHBUF` in [configuration](../reference/configuration.md)). It is the fastest path, and `ghbuf auto`
uses it whenever it fits on the GPU, but it holds 2 KiB per edge in fp32 (4 KiB in fp64) on MACE-OMAT-0 medium.
On SrTiO3 with 40,000 atoms on one A100 the GPU peak was 13.1 GB with it and 5.0 GB with `ghbuf no`, which ran
at 4.05e5 instead of 4.74e5 atom-steps/s (15% slower). Use `ghbuf no` when the GPU is shared or you want the
largest system per GPU; `yes` uses the rows even when the automatic rule would not. The CPU ignores it.

### What is computed

Energy, forces, per-atom energies (`compute pe/atom`), the global virial (so `press` and NPT barostats work) and
per-atom virials (`compute stress/atom`, #429) with `pair_style turbomace` on the CPU, CUDA and Metal (#513, on
any number of ranks). Each bond's
contribution, its vector times the energy's gradient with respect to it (symmetrised), goes half to each of its
two atoms, the convention of mace-torch's atomic stresses; the atoms' values sum to the global virial. The
KOKKOS style (`turbomace/kk`) raises an error for per-atom virials, and polar models have none
(their long-range strain terms belong to no atom).

A model with a charge and spin embedding needs the structure's total charge and spin multiplicity, which LAMMPS
cannot supply. Fix them when you export the model, and the pair style takes it (#429):

```bash
turbomace-export model.model -o model-q1-s3.tmace --total-charge 1 --total-spin 3
```

or, from an exported program, `turbomace.embedding.fix_features(program, total_charge=1.0, total_spin=3.0)`.
The embedding's row for those values is folded into the element table, so the results equal the original
model's with `atoms.info` set to them. A model that reads per-atom features is still rejected.

The pair style has no dispersion option: `Dispersion(...)` is a `turbomace.load` setting, not part of the
`.tmace` file. For D3, LAMMPS's own `pair_style dispersion/d3` (EXTRA-PAIR package) can be added with
`pair_style hybrid/overlay`, with the damping and functional the model needs; TurboMACE does not test that
combination. There is no D4 for LAMMPS (#429).

### Polar models

Polar models (MACE-POLAR, {doc}`polar`) run with `pair_style turbomace` on CUDA (#429), and on the CPU and Metal:
on one rank (#554), and on several in a fully periodic box (#641). Give the whole structure's total charge and spin multiplicity, and optionally an external
electric field in V/Angstrom, as keywords; the box is read from LAMMPS every step, so NPT works:

```
pair_style turbomace polar.tmace precision fp64 charge 0 spin 1 efield 0 0 0.05
```

On several ranks, each rank computes the long-range sums (structure factors, Fukui totals and their gradients) over
its own atoms, and MPI adds them up over all ranks, as under `domains=` in Python (#427): on CUDA, and on the CPU and
Metal engines (#641; their ghost atoms take no part in the sums, and the per-k-vector strain terms count on rank 0).
On one rank the CPU and Metal engines fold the ghost atoms (periodic images) onto their owners, so the engine sees
the periodic structure `compute(atoms)` sees. Open boxes (`boundary f f f`) and slabs
(`p p f`) run on one rank on every engine, with the boundary flags passed to the model as `pbc`, and so does a run
with an `efield`: their sums run in real space over pairs of atoms (the field acts on every atom) and need every atom
on the rank, so CUDA folds the ghosts onto their owners there too. With a field and periodic axes the energy depends on
where the periodic images sit, so it follows the positions as LAMMPS wraps them into the box. The KOKKOS style is not available for polar models,
and polar models have no per-atom virials.

### MACEField models

A MACEField model ({doc}`macefield`, #545) takes the same `efield EX EY EZ` keyword (V/Angstrom, constant over the
run). Its field blocks act on each atom's own features, so
there are no long-range sums: any number of ranks runs it with the ordinary halo, the field acting at the ghost
atoms too, and the per-atom virials and the pressure work as for other models. The CPU engine runs it on any number
of ranks, and so does `device metal` (#641: one rank folds the ghosts onto their owners, several exchange the layer
features; the field blocks run on the host engine on each rank's owned rows). CUDA does not run it in LAMMPS yet (the
Python CUDA engine runs MACEField models since #641, but not over a LAMMPS halo): give `device cpu` or `metal` (the
default `auto` picks a CUDA GPU when the process sees one, and loading then fails with a message that says so).
`charge` and `spin` are refused (the model has no use for them), and so is the KOKKOS style.

```
pair_style turbomace batio3-field.tmace precision fp64 device cpu efield 0 0 0.1
```

### MACELES models

A MACELES model ({doc}`maceles`, #544) runs with `pair_style turbomace` on CUDA, the CPU and Metal, with no extra
keyword: the box is read from LAMMPS every step, so NPT works. The latent Ewald term takes the routes of the polar
models. In a periodic box (`p p p`), each rank sums the structure factors of its own atoms and MPI adds them up over
the ranks, so any number of ranks runs it (the CPU and Metal since #641). An open box (`f f f`) runs on one rank (the
pair sum needs every atom), with the ghost atoms folded onto their owners. Refused, each with an error that
names it: slabs and other boxes periodic along some axes only (as in `compute`), the `charge`, `spin` and `efield`
keywords (the model has no such inputs), the KOKKOS style and per-atom virials (the k-space strain terms belong to no
atom). On Metal (fp32) they were run on an M1 Max on one, two and four ranks against `compute` on Metal (#641).
The opt-in particle mesh (`TM_LES_MESH`, {doc}`maceles`) runs with the CPU engine on one rank; on CUDA, LAMMPS always
runs the op on a domain decomposition, and several CPU or Metal ranks are one, both of which the mesh path refuses.

```
pair_style turbomace maceles.tmace precision fp64
```

## macOS and Metal

On a Mac, `device metal` (or `auto`, the default) runs the model on the Apple GPU with the same
Metal engine as `turbomace.load(..., device="metal")`: float32 on the GPU, with geometry, energy sums,
forces and the virial in float64 on the host.

- **MPI ranks.** On one rank the pair style folds each ghost atom onto the atom it is an image of and
  runs the periodic system of the rank's atoms. On several ranks (`device metal`, #513) the engine
  exchanges the layer features of the boundary atoms once per interaction layer, as the CPU and CUDA
  engines do, through host memory: Apple GPUs have no GPU-aware MPI, and since they share memory with
  the host the rows are packed straight from the engine's buffers, but every exchange waits for the
  GPU. As on the CPU and CUDA, only the first interaction layer runs on the ghost atoms; after it the
  ghosts' features come from their owners (`TM_SKIP_GHOSTS=0`: every layer on the ghosts too). The
  ranks of one Mac share its GPU, so one rank is still the fastest choice there (M1 Max, MACE-MP-0
  medium, ms per step on 1, 2 and 4 ranks: 21, 27 and 29 at 1728 atoms; 46, 53 and 56 at 4096 atoms;
  `device cpu` on 8 threads: 81 and 171). Several Metal ranks are still faster than several CPU ranks
  (1728 Cu atoms on a shared M1 Max, ms per step on 2 and 4 ranks: Metal 65 and 154, the CPU 261 and 297, the
  cores split between the ranks), so `auto` takes Metal on any number of ranks in fp32 when every rank sees a
  Metal device (#641; before, it ran several ranks on the CPU). Runs over several Macs are untested.
- **`precision fp32` only** (Apple GPUs have no float64). `device metal` with `fp64` is an error;
  `auto` with `fp64` runs on the CPU.

```bash
mpirun -np 1 lmp -in in.water -var ...     # with "pair_style turbomace model.tmace device metal"
mpirun -np 4 lmp -in in.water -var ...     # the same on four ranks (auto takes Metal here too, #641)
```

Energies, forces, per-atom energies and the virial agree with `turbomace.compute` on the Metal GPU to
float32 rounding: on a 216-atom H/C/O box (synthetic model, M1 Max), 9e-9 eV/atom, 3e-7 eV/Å and
8e-4 bar of a 7.7e4 bar pressure. Over 300 NVE or NPT steps the potential energies stay within 4e-6
eV/atom of `device cpu` (fp32) and NVE conserves energy as well as on the CPU. On 2 and 4 ranks the
results agree with `turbomace.compute` on Metal and on the CPU within the same fp32 bounds
(`tests/interfaces/test_lammps_metal.py`).

To build LAMMPS on macOS (Apple clang, CMake and an MPI; tested with LAMMPS `stable_30Sep2026_update1`
and MPICH 5.0 from conda-forge):

```bash
cmake -S lammps/cmake -B build-lammps -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=ON -DBUILD_OMP=OFF \
      -DPKG_PLUGIN=ON -DMPI_CXX_COMPILER=$CONDA_PREFIX/bin/mpicxx -DMPI_C_COMPILER=$CONDA_PREFIX/bin/mpicc
cmake --build build-lammps -j 8                 # writes build-lammps/lmp
```

Build the plugin with the same `mpicxx` (`-DMPI_CXX_COMPILER=...`). A single rank needs no launcher
(`lmp -in ...`). On the test Mac, conda-forge's MPICH needed `FI_PROVIDER=tcp` in the environment (else
`mpirun` hung at exit) and launched reliably with `mpirun -launcher fork -hosts localhost -np N`;
OpenMPI 5 from conda-forge hung in `MPI_Init` under `mpirun` (its PMIx server listened on the campus
network interface).

## Several GPUs and MPI

Run one MPI rank per GPU. A MACE model passes messages between atoms in every interaction layer, so
the ranks exchange features of their boundary atoms once per layer, not just once per step. By
default these exchanges go through host memory. With an MPI that can send GPU memory directly
(CUDA-aware MPI), `gpu_aware yes` (or `auto`, which asks the MPI) avoids the copies:

```bash
mpirun --mca pml ucx -np 4 lmp -in in.water -var ...     # with "pair_style turbomace ... gpu_aware yes"
```

With OpenMPI, CUDA-aware transfers need the UCX transport (`--mca pml ucx`, or
`OMPI_MCA_pml=ucx`); its default single-node transport crashes on GPU pointers even when OpenMPI
reports CUDA support. conda-forge's OpenMPI (checked with 5.0.11 and UCX 1.22) needs two more things:
- `cuda-cudart` installed in the same environment. Without it UCX has no CUDA support, copies GPU buffers
  as host memory, and the run segfaults in the first exchange.
- `OMPI_MCA_opal_cuda_support=true`. The package's `openmpi-mca-params.conf` turns CUDA support off, so its
  collectives do not take GPU memory, and a polar model with `gpu_aware yes` (which reduces its long-range
  sums in GPU memory) crashes in `MPI_Allreduce`.

The gain is a few percent on two GPUs in one node and grows with the number of ranks.

Across nodes, with the exchanges through host memory (BlueBEAR's OpenMPI is not CUDA-aware), two
A100-SXM4-80GB nodes, one rank and one GPU each, ran SrTiO3 on MACE-OMAT-0 medium in fp32 1.93 times as fast as
one GPU at 552,960 atoms (96.5%) and 1.77 times at 87,880 (88.5%), and twice the atoms on twice the GPUs (276,480
per GPU) at 94% of one GPU's rate (#513, job 63477994; tables in `bench/baselines/lammps-cpu-513-2026-11/` in the
data store). The smaller the share of each GPU, the more the ghost atoms and the per-layer exchanges cost.

### Where the time goes: `compute turbomace/timing`

The plugin also has a compute that splits the time of each pair call into stages (#669):

```
compute t all turbomace/timing
thermo_style custom step pe c_t[1] c_t[4] c_t[5] c_t[7] c_t[8] c_t[10]
fix tavg all ave/time 1 100 100 c_t[*] file timing.txt
```

(`fix ave/time` with `Nevery` 1 evaluates the compute after every step, so each sample is one pair call and the file
has the averages over 100 steps.)

It is a global vector of 12 values. Values 1 to 9 are milliseconds per pair call, averaged over the pair calls
since the compute was last evaluated (from the start of the run the first time):

| | name | what |
| --- | --- | --- |
| 1 | total | the whole pair call |
| 2 | graph | edges and halo from the neighbour lists (on rebuild steps), and the engine's graph |
| 3 | h2d | copies into the engine: positions to the GPU (CUDA); device copies with KOKKOS; zero on the CPU |
| 4 | forward | the model's forward pass (energies) |
| 5 | backward | the backward pass (forces, virial) |
| 6 | d2h | copies out of the engine: energies, forces and virials from the GPU; zero on the CPU |
| 7 | comm_forward | halo exchange of the layer features, before each interaction layer after the first |
| 8 | comm_reverse | halo exchange of their gradients, after each of those layers' backward |
| 9 | other | the rest of the pair call (total minus 2 to 8): copying positions and forces between LAMMPS and the engine's arrays, FourierD3 |

The last three values are:

- 10 imbalance: the largest rank's total divided by the mean of the ranks' totals (1 on one rank).
- 11 calls: the number of pair calls averaged.
- 12 rank: the rank whose breakdown values 1 to 9 show.

Values 1 to 9 come from one rank, the slowest (largest total), so they add up to its total. That rank is the one
the others wait for. If the compute is evaluated again before another pair call, the values stay as they were.

The exchange times run from the packed boundary rows to the unpacked ghost rows. They include the device copies of
periodic images and the staging through host memory, as well as MPI, and they are taken out of the forward and
backward passes that wait for them. On one rank there is no exchange (zero). Polar and MACELES models count their
long-range sums over the ranks in forward and backward. The Metal engine reports its whole pass as forward.

Defining the compute changes no result: energies, forces and virials are bit-identical with and without it.
Without it, nothing is timed. While it is defined, the CUDA engine synchronises its stream at the end of the graph
and of the forward pass and before each exchange, and runs without CUDA-graph replay; `turbomace/kk` adds KOKKOS
fences. So a run with the compute can be slightly slower than one without. With `TM_HALO_OVERLAP`, the exchange
overlaps the interior rows' work and forward and backward no longer separate cleanly from it. The compute needs
exactly one `pair_style turbomace` or `turbomace/kk`, which can be a sub-style of `pair_style hybrid`. Its group is
ignored.

## KOKKOS

If your LAMMPS is built with KOKKOS for CUDA, build the plugin with `-DTURBOMACE_KOKKOS=ON` to get
`pair_style turbomace/kk`, which keeps positions, forces and the neighbour list on the GPU. Compile it
against the KOKKOS LAMMPS build itself, with its `nvcc_wrapper`:

```bash
cmake -S lammps -B build/lammps-kk -DLAMMPS_HEADER_DIR=<lammps>/src \
      -DTURBOMACE_LAMMPS_LIBRARY=$PWD/build/release/libturbomace_lammps.so \
      -DCMAKE_CXX_COMPILER=<lammps>/lib/kokkos/bin/nvcc_wrapper -DTURBOMACE_KOKKOS=ON \
      -DLAMMPS_BUILD_DIR=<lammps cmake build directory> -DKokkos_ARCH=sm_80
cmake --build build/lammps-kk
```

`turbomace/kk` uses the KOKKOS package's precision types (`KK_FLOAT`, `KK_ACC_FLOAT`), so it does not compile
against stable_22Jul2025; it builds and passes its tests against stable_30Sep2026_update1. The plain style builds
against either.

and run with the KOKKOS suffix:

```bash
mpirun --mca pml ucx -np 4 lmp -k on g 4 -sf kk -pk kokkos newton on neigh half -in in.water -var ...
```

The plugin must be loaded into the LAMMPS it was compiled against, and LAMMPS must use double
precision KOKKOS (the default). `-pk kokkos gpu/aware on|off` controls GPU-aware exchanges here. In
practice `turbomace/kk` is about as fast as the plain plugin, because the engine dominates the step.

## Accuracy and limits

LAMMPS results match `turbomace.compute` on the same configuration to rounding, on any number of
ranks (in fp64, energies within 1e-10 eV/atom and forces within 1e-10 eV/Å). Not available yet:
per-atom virials with KOKKOS, polar (long-range electrostatic), MACELES and MACEField models with KOKKOS, polar
models with an `efield` or in open and slab boxes on several ranks, D4 dispersion, and models with per-atom input features. For speed, see
{doc}`../performance`; for building on a cluster with modules, see {doc}`hpc`.
