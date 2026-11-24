# LAMMPS

`pair_style turbomace` runs a TurboMACE model inside [LAMMPS](https://www.lammps.org), on NVIDIA
GPUs (one GPU per MPI rank), on CPUs, or on the Apple GPU of a Mac (Metal, one MPI rank). LAMMPS does what it always does (domain decomposition,
neighbour lists, integration, fixes, output); the pair style evaluates each rank's atoms with the
TurboMACE engine. It reads `.tmace` files directly and does not need Python at run time.

```text
plugin       load /path/to/turbomaceplugin.so
pair_style   turbomace model.tmace precision fp32
pair_coeff   * * H O
```

The pair style is a LAMMPS *plugin*: you build it against the LAMMPS you already have and load it
with `plugin load`, without rebuilding LAMMPS. There is no HIP device in this plugin.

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

# 2. Matching LAMMPS headers outside the repository; replace this tag with your release
scripts/lammps/fetch_headers.sh stable_22Jul2025 ../lammps_src

# 3. The plugin
cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=../lammps_src/src \
      -DTURBOMACE_LAMMPS_LIBRARY=$PWD/build/release/libturbomace_lammps.so
cmake --build build/lammps            # writes build/lammps/turbomaceplugin.so
```

On macOS the steps are the same with `libturbomace_lammps.dylib` in step 3; see
[macOS and Metal](#macos-and-metal) for building LAMMPS itself there.

Match the plugin's integer-size setting to LAMMPS too: `LAMMPS_SIZES` defaults to
`LAMMPS_SMALLBIG`; pass `-DLAMMPS_SIZES=LAMMPS_BIGBIG` for a BIGBIG LAMMPS build.

For CPU runs, build the library for your CPU: `-Ccmake.define.TURBOMACE_LAMMPS_MARCH=native` (or
`x86-64-v4` on AVX-512 machines, `x86-64-v3` on AVX2 ones). On an Ice Lake Xeon a step with the portable default took 1.6-1.9 times
as long as with `x86-64-v4` (MACE-OMAT-0 medium, 1080 and 10985 atoms, one rank of 16 threads; main 30d33575, job
61846962). The Python package picks its
fastest engine build by itself; this library does not.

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
| `precision` | `fp32`, `fp64` | `fp32` | Engine precision, as in `turbomace.load` |
| `device` | `auto`, `cuda`, `metal`, `cpu` | `auto` | `auto` uses a CUDA GPU if the process sees one, else the Metal GPU (one rank, `fp32`), else the CPU |
| `gpu_aware` | `no`, `yes`, `auto` | `no` | Pass GPU buffers directly to MPI (see below) |
| `ghbuf` | `auto`, `no`, `yes` | `auto` | CUDA: per-edge gradient rows for the convolutions' backward pass (see below) |
| `chunk` | integer | `256` | Largest number of feature columns per message between ranks |
| `charge` | number | `0` | Polar models: the total charge of the whole structure (e) |
| `spin` | number | `1` | Polar models: its spin multiplicity |

Each rank uses GPU number `local rank % visible GPUs`; set `TM_LAMMPS_DEVICE` to choose a GPU
explicitly. On the CPU, each rank runs `OMP_NUM_THREADS` OpenMP threads, and few ranks with many
threads each are fastest: on 16 cores, 2x8 (ranks x threads) was 4-8% and 4x4 8-18% slower than 1x16 (job 61846962),
since every rank also evaluates its ghost atoms in the first layer and exchanges them in every layer after it. Pin
each rank to its own cores. At one rank the pair style reaches 83-85% of the throughput of the bare engine on the
same structure at 1080 atoms and 92-93% at 10985 atoms; `bench/baselines/icelake-cpu-advice-2026-11-15/lammps/` has
the measurements and `bench/baselines/cpu-lammps-2026-11/` where the difference goes. `TM_LAMMPS_PROFILE=1` prints each rank's engine time
record (halo exchange, convolutions, graph rebuilds) when the run ends.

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
per-atom virials (`compute stress/atom`, #429) with `pair_style turbomace` on the CPU and CUDA. Each bond's
contribution, its vector times the energy's gradient with respect to it (symmetrised), goes half to each of its
two atoms, the convention of mace-torch's atomic stresses; the atoms' values sum to the global virial. The
KOKKOS style (`turbomace/kk`) and the Metal engine raise an error for per-atom virials, and polar models have none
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

Polar models (MACE-POLAR, {doc}`polar`) run with `pair_style turbomace` on CUDA (#429). Give the whole
structure's total charge and spin multiplicity as keywords; the box is read from LAMMPS every step, so NPT works:

```
pair_style turbomace polar.tmace precision fp64 charge 0 spin 1
```

Each rank computes the long-range sums (structure factors, Fukui totals and their gradients) over its own atoms, and
MPI adds them up over all ranks, as under `domains=` in Python (#427). This needs a box periodic in all three
directions (`boundary p p p`): the sums of open and slab boxes run in real space over pairs of atoms and would need
every atom on every rank. An external field, the CPU and Metal engines and the KOKKOS style are not available for
polar models, and they have no per-atom virials.

## macOS and Metal

On a Mac, `device metal` (or `auto`, the default) runs the model on the Apple GPU with the same
Metal engine as `turbomace.load(..., device="metal")`: float32 on the GPU, with geometry, energy sums,
forces and the virial in float64 on the host. Two limits follow from the engine:

- **One MPI rank.** The Metal engine has no exchange of layer features between ranks, so the pair
  style folds each ghost atom onto the atom it is an image of and runs the whole periodic system on
  the rank. `device metal` on more than one rank is an error; `auto` on several ranks runs on the CPU.
- **`precision fp32` only** (Apple GPUs have no float64). `device metal` with `fp64` is an error;
  `auto` with `fp64` runs on the CPU.

```bash
mpirun -np 1 lmp -in in.water -var ...     # with "pair_style turbomace model.tmace device metal"
```

Energies, forces, per-atom energies and the virial agree with `turbomace.compute` on the Metal GPU to
float32 rounding: on a 216-atom H/C/O box (synthetic model, M1 Max), 9e-9 eV/atom, 3e-7 eV/Å and
8e-4 bar of a 7.7e4 bar pressure. Over 300 NVE or NPT steps the potential energies stay within 4e-6
eV/atom of `device cpu` (fp32) and NVE conserves energy as well as on the CPU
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

On BlueBEAR's OpenMPI 5.0.3, CUDA-aware transfers need the UCX transport (`--mca pml ucx`,
or `OMPI_MCA_pml=ucx`): its default single-node transport crashed on GPU pointers despite
reporting CUDA support. Use the transport supported by your site's MPI build. The gain is a few percent on two GPUs in one node and grows with the number of
ranks.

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

and run with the KOKKOS suffix:

```bash
mpirun --mca pml ucx -np 4 lmp -k on g 4 -sf kk -pk kokkos newton on neigh half -in in.water -var ...
```

The plugin must be loaded into the LAMMPS it was compiled against, and LAMMPS must use double
precision KOKKOS (the default). Keep `newton on neigh half` in the KOKKOS launch options:
the pair style requests its own full list, while KOKKOS rejects global `neigh full` with Newton
pair enabled. `-pk kokkos gpu/aware on|off` controls GPU-aware exchanges here. In
practice `turbomace/kk` is about as fast as the plain plugin, because the engine dominates the step.

## Accuracy and limits

Tested LAMMPS configurations match `model.compute` to rounding across the recorded MPI-rank
counts; fp64 checks reach 1e-10 eV/atom and 1e-10 eV/Å. This is measured scope, not an error bound
for every model or decomposition. Not available yet:
the Metal engine on more than one rank, per-atom virials on Metal and with KOKKOS, polar (long-range
electrostatic) models on the CPU, on Metal, with KOKKOS or in open and slab boxes, D4 dispersion,
and models with per-atom input features. For speed, see
{doc}`../performance`; for building on a cluster with modules, see {doc}`hpc`.
