# LAMMPS

`pair_style turbomace` runs a TurboMACE model inside [LAMMPS](https://www.lammps.org), on NVIDIA
GPUs (one GPU per MPI rank) or on CPUs. LAMMPS does what it always does (domain decomposition,
neighbour lists, integration, fixes, output); the pair style evaluates each rank's atoms with the
TurboMACE engine. It reads `.tmace` files directly and does not need Python at run time.

```text
plugin       load /path/to/turbomaceplugin.so
pair_style   turbomace model.tmace precision fp32
pair_coeff   * * H O
```

The pair style is a LAMMPS *plugin*: you build it against the LAMMPS you already have and load it
with `plugin load`, without rebuilding LAMMPS.

## Build the plugin

You need:

- a TurboMACE build directory containing `libturbomace_lammps.so` (Linux; built by default, with the
  CUDA engine when TurboMACE was built with CUDA);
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

For CPU runs, build the library for your CPU: `-Ccmake.define.TURBOMACE_LAMMPS_MARCH=native` (or
`x86-64-v4` on AVX-512 machines, `x86-64-v3` on AVX2 ones). On an Ice Lake Xeon the portable default was 36-53%
slower per step than `x86-64-v4` (MACE-OMAT-0 medium, 1080 and 10985 atoms). The Python package picks its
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
| `device` | `auto`, `cuda`, `cpu` | `auto` | `auto` uses a GPU if the process sees one, otherwise the CPU |
| `gpu_aware` | `no`, `yes`, `auto` | `no` | Pass GPU buffers directly to MPI (see below) |
| `ghbuf` | `auto`, `no`, `yes` | `auto` | CUDA: per-edge gradient rows for the convolutions' backward pass (see below) |
| `chunk` | integer | `256` | Largest number of feature columns per message between ranks |

Each rank uses GPU number `local rank % visible GPUs`; set `TM_LAMMPS_DEVICE` to choose a GPU
explicitly. On the CPU, each rank runs `OMP_NUM_THREADS` OpenMP threads, and few ranks with many
threads each are fastest: on 16 cores, 2x8 (ranks x threads) was 2-7% and 4x4 5-16% slower than 1x16, since
every rank also evaluates its ghost atoms in the first layer and exchanges them in every layer after it. Pin
each rank to its own cores. At one rank the pair style reaches 78-85% of the throughput of the bare engine on
the same structure (more of it on larger systems); `bench/baselines/cpu-lammps-2026-11/` has the measurements
and where the difference goes. `TM_LAMMPS_PROFILE=1` prints each rank's engine time
record (halo exchange, convolutions, graph rebuilds) when the run ends.

On the CPU the convolutions' backward pass handles the two directions of a bond together when both
atoms belong to the rank, and makes a second, smaller pass over the bonds that come from ghost atoms
(`TM_CONV_FUSE_PART` in [configuration](../reference/configuration.md)). Before, one ghost atom sent
the whole rank to the slower two-pass path. On SrTiO3 with MACE-OMAT-0 medium (1080 and 10,985 atoms,
Ice Lake, 16 cores, fp32 and fp64) a step takes 4.9-6.8% less time on 2 ranks of 8 threads, 5.5-7.4%
less on 1 rank of 16 threads and 3.0-5.6% less on 4 ranks of 4 threads.

On CUDA the convolutions' backward pass writes one row of gradients per edge and then sums them per atom
(`TM_CONV_GHBUF` in [configuration](../reference/configuration.md)). It is the fastest path, and `ghbuf auto`
uses it whenever it fits on the GPU, but it holds 2 KiB per edge in fp32 (4 KiB in fp64) on MACE-OMAT-0 medium.
On SrTiO3 with 40,000 atoms on one A100 the GPU peak was 13.1 GB with it and 5.0 GB with `ghbuf no`, which ran
at 4.05e5 instead of 4.74e5 atom-steps/s (15% slower). Use `ghbuf no` when the GPU is shared or you want the
largest system per GPU; `yes` uses the rows even when the automatic rule would not. The CPU ignores it.

### What is computed

Energy, forces, per-atom energies (`compute pe/atom`) and the global virial (so `press` and NPT
barostats work). Per-atom virials (`compute stress/atom`) are not available and raise an error.
Models that need per-atom input features (charge or spin embeddings) are rejected.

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
reports CUDA support. The gain is a few percent on two GPUs in one node and grows with the number of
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
precision KOKKOS (the default). `-pk kokkos gpu/aware on|off` controls GPU-aware exchanges here. In
practice `turbomace/kk` is about as fast as the plain plugin, because the engine dominates the step.

## Accuracy and limits

LAMMPS results match `turbomace.compute` on the same configuration to rounding, on any number of
ranks (in fp64, energies within 1e-10 eV/atom and forces within 1e-10 eV/Å). Not available yet:
the Metal engine, per-atom virials, and models with per-atom input features. For speed, see
{doc}`../performance`; for building on a cluster with modules, see {doc}`hpc`.
