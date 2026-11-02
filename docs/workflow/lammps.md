# LAMMPS

`pair_style turbomace` runs a TurboMACE model inside LAMMPS on CUDA GPUs (one GPU per MPI rank) or on CPUs.
LAMMPS does the domain decomposition, ghost atoms, neighbour lists, migration, integration and I/O; the pair
style evaluates each rank's owned and ghost atoms with the CUDA or CPU engine. Message passing needs the features of
ghost atoms at every layer, so before each interaction layer after the first the engine fills the ghosts'
layer inputs from their owners, and after that layer's backward pass it returns the ghosts' gradients (the
same per-layer exchange as {doc}`compute`'s `turbomace.dd`). The exchanged values are everything a layer reads
at its edges' senders: the convolution's input features and, in attention blocks, the sender term of the
edge MLP. Ghosts that are periodic images of a rank's own atoms are copied locally; rows owned by other ranks
go directly to and from those ranks with MPI. The ghost shell is one cutoff (plus skin) wide, not one cutoff
per layer, and on the GPU the interaction layers skip the ghosts' per-atom work.

It is a LAMMPS plugin: build it against the headers of the LAMMPS you run, then load it with
`plugin load` (no LAMMPS rebuild). The plugin reads the `.tmace` file natively and drives the engine through
`libturbomace_lammps.so`, a C library built with TurboMACE (`cpp/include/turbomace/lammps_api.h`; the CPU
engines always, the CUDA engine with the CUDA backend): no Python at run time.

```text
plugin       load /path/turbomaceplugin.so
pair_style   turbomace model.tmace precision fp32
pair_coeff   * * H O
```

- `pair_style turbomace <model.tmace> [precision fp32|fp64] [chunk N] [device cuda|cpu|auto]
  [gpu_aware yes|no|auto]`:
  - `precision` as in `turbomace.load` (default `fp32`);
  - `chunk` caps the columns per message of the per-layer exchange (default 256);
  - `device`: `auto` (default) uses a GPU when the process sees one, else the CPU; `cpu` runs the CPU engine
    with `OMP_NUM_THREADS` OpenMP threads per rank;
  - `gpu_aware`: `yes` passes the engine's device buffers straight to MPI for the exchange with other ranks
    (no host staging); `auto` does so when the MPI reports CUDA support (`MPIX_Query_cuda_support`); `no`
    (default) stages through pinned host memory. The MPI's *transport* must handle device memory: OpenMPI
    built with CUDA reports support, but its default single-node path (`pml ob1`) crashes on device pointers;
    use `mpirun --mca pml ucx` (or `OMPI_MCA_pml=ucx`).
- `pair_coeff * * El1 El2 ...`: one element symbol per atom type, in type order. Every element must be in the
  model.
- Needs `newton pair on` (the default) and atom IDs. Each rank uses GPU `local rank % visible GPUs`
  (`TM_LAMMPS_DEVICE` overrides). Global energy, forces, per-atom energies and the global virial (the engine's
  exact edge virial, not `fdotr`) are supported; per-atom virials are not. Models that need per-atom input
  features (charge or spin embeddings) are rejected.

## KOKKOS

A plugin built with `TURBOMACE_KOKKOS=ON` also registers `pair_style turbomace/kk` (and `turbomace/kk/device`),
which `-sf kk` selects. It is device resident: positions are read from the KOKKOS device view in place, the
edges are built on the GPU from the KOKKOS neighbour list (only when it is rebuilt), forces and per-atom
energies are added on the device. With `-pk kokkos gpu/aware on` (the KOKKOS default when the MPI reports CUDA
support) the per-layer exchange with other ranks goes through device buffers too; with `gpu/aware off`
through pinned host memory. As above, the MPI transport must handle device memory (OpenMPI: `--mca pml ucx`).
Only the halo discovery at neighbour-list rebuilds runs on the host.

```bash
mpirun --mca pml ucx -np 4 lmp -k on g 4 -sf kk -pk kokkos newton on neigh half -in in.water
```

The pair style asks for its own full neighbour list, so the KOKKOS `neigh` setting does not matter (`neigh
full` with `newton on` is refused by KOKKOS itself). The LAMMPS build must use double precision KOKKOS
(the default).

## Building

TurboMACE provides `libturbomace_lammps.so` in its build directory (`build/cuda` with the cluster scripts; a
build without CUDA has the CPU engines only; `-DTURBOMACE_LAMMPS_MARCH=native` compiles its CPU engine for the
build machine, which is 1.4-1.7x faster than the portable default). The plugin needs the LAMMPS `src` headers of the exact release you run (`lmp -h` prints it;
the PLUGIN package must be installed) and an MPI matching that build.

```bash
scripts/lammps/fetch_headers.sh stable_22Jul2025 ../lammps_src     # headers only, outside the repository
cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=../lammps_src/src \
      -DTURBOMACE_LAMMPS_LIBRARY=$PWD/build/cuda/libturbomace_lammps.so
cmake --build build/lammps                                          # build/lammps/turbomaceplugin.so
```

For the KOKKOS variant, compile against the KOKKOS LAMMPS build itself (its full source tree and cmake build
directory) with its `nvcc_wrapper`:

```bash
cmake -S lammps -B build/lammps-kk -DLAMMPS_HEADER_DIR=<lammps>/src \
      -DTURBOMACE_LAMMPS_LIBRARY=$PWD/build/cuda/libturbomace_lammps.so \
      -DCMAKE_CXX_COMPILER=<lammps>/lib/kokkos/bin/nvcc_wrapper -DTURBOMACE_KOKKOS=ON \
      -DLAMMPS_BUILD_DIR=<lammps cmake build dir> -DKokkos_ARCH=sm_80
cmake --build build/lammps-kk
```

The plugin resolves Kokkos from the `lmp` binary (LAMMPS exports its symbols for plugins), so it must be loaded
into the LAMMPS it was compiled against.

On BlueBEAR `scripts/cluster/build_lammps_plugin.sh` builds the plain plugin against the
`LAMMPS/22Jul2025-foss-2024a-kokkos` module (whose KOKKOS is OpenMP only), and `scripts/cluster/lammps_env.sh`
runs a command with that module and the CUDA libraries:

```bash
scripts/cluster/lammps_env.sh mpirun -np 4 lmp -in lammps/examples/in.water \
    -var model MACE-OFF23_small.tmace -var plugin build/lammps/turbomaceplugin.so -var data data.water
```

## Accuracy and speed

`tests/test_lammps.py` (needs `TM_LAMMPS_PLUGIN` and `TM_LAMMPS_RUN`; the KOKKOS variant `TM_LAMMPS_KK_PLUGIN`
and `TM_LAMMPS_KK_RUN`) compares LAMMPS on 1 and 2 ranks with `turbomace.compute`, for both variants: energy within 1e-10 eV/atom, forces within 1e-10 eV/A and pressure to rounding in fp64;
float32 to its rounding. After 100 NVE steps on 2 ranks with neighbour-list rebuilds and migration, the forces
equal `turbomace.compute` on the final positions to 1e-9 eV/A. MACE-OFF23 small on water (1536 atoms, 1, 2 and
4 ranks, fp64): energies within 4e-12 eV/atom, forces within 8e-15 eV/A, pressure within 5e-11 bar; 200 NVE
steps with 8 rebuilds on 4 ranks end within 7e-12 eV/A of a fresh evaluation.

### Against pair_symmetrix

Both pair styles in one LAMMPS binary (stable_30Sep2026_update1, Kokkos CUDA for the A100, built with
symmetrix-xl's own build helper; symmetrix used as a black box through its documented interface: converted
model, prepared fp32 device artifact, `symmetrix/mace/float32/kk ... no_domain_decomposition streamed_edges
direct`), MACE-OMAT-0 medium, fp32, SrTiO3, one A100 80 GB, one rank, 1 A skin, seconds per MD step:

| atoms | pair_symmetrix (capacity / speed profile) | pair_style turbomace | speed-up |
|---|---|---|---|
| 40,000 | 0.182 | 0.106 | 1.72x |
| 975,560 | 4.47 / 4.56 | 2.55 | 1.75x |
| 13,140,360 | out of memory | 52.7 | |

Two A100s, two ranks, 975k atoms: symmetrix (`mpi_message_passing`, `-pk kokkos ... gpu/aware off`: this
OpenMPI is not GPU-aware, and Kokkos border communication with device buffers crashes) 2.54 s per step,
TurboMACE 1.36 s (1.87x); from one to two GPUs symmetrix gains 1.76x, TurboMACE 1.88x.

`turbomace/kk` against the plain plugin, same runs: 40k atoms 0.106 s per step both; 975k atoms on one GPU
2.53 s against 2.55 s. The engine dominates the step, so keeping positions, forces and the edge list on the
device saves little at these sizes.

GPU-aware exchange, two A100s, 975k atoms, seconds per step (OpenMPI 5.0.3 with `--mca pml ucx`):

| | host-staged exchange | GPU-aware exchange |
|---|---|---|
| `pair_style turbomace` | 1.354 | 1.285 (`gpu_aware yes`) |
| `pair_style turbomace/kk` | 1.350 | 1.273 (`gpu/aware on`) |

Energies agree to float32 rounding. The exchange is a few percent of the step on two GPUs of one node; its share,
and the gain, grow with the number of ranks and across nodes.

On CPUs (`device cpu`; `libturbomace_lammps.so` built with `-DTURBOMACE_LAMMPS_MARCH=native`; Xeon Platinum
8360Y, 32 cores, MACE-OMAT-0 medium fp32, SrTiO3, 1 A skin), seconds per step:

| atoms | 1 rank x 32 threads | 2 x 16 | 4 x 8 | 8 x 4 | 16 x 2 | 32 x 1 | `turbomace.compute` (32 threads) |
|---|---|---|---|---|---|---|---|
| 2,560 | 0.161 | 0.149 | 0.144 | 0.142 | 0.148 | 0.157 | 0.108 |
| 8,640 | 0.475 | 0.466 | 0.453 | 0.452 | 0.466 | 0.485 | 0.370 |

Energies agree to float32 rounding across all layouts. As on the GPU, the CPU engine sorts a rank's ghosts after its
owned atoms and the row-local ops after the first interaction layer skip them (`TM_SKIP_GHOSTS=0` turns that
off: then 0.204 to 0.376 s at 2,560 atoms and 0.562 to 0.824 s at 8,640, slower with more ranks, because each rank
carries a ghost shell of one cutoff plus skin, here 2.2 to 3 times its own atoms). What remains against
`turbomace.compute` is the skin pairs (about 10%), the ghosts' first-layer inputs, the convolutions' sender
passes over ghost rows and the exchange.

Energies agree to float32 rounding (975k atoms: 1.8e-7 eV/atom). The largest system on one A100: symmetrix
975k atoms (1.31M needs another 2.5 GiB, 1.71M a 33 GiB buffer), TurboMACE 13.1M atoms (14.9M runs out of
memory). Our bare engine on the same atoms takes 2.30 s at 975k and 92 ms at 40k. Inside LAMMPS the ghost atoms
sort after the owned ones and the interaction layers run only over the owned rows (the ghosts' layer inputs
arrive through the exchange, so their per-atom layer work is skipped); what remains is mostly the skin pairs
and the exchange. Before the ghost rows were skipped the plugin took 116 ms (40k), 2.62 s (975k) and 1.41 s
(975k on two GPUs). The per-layer exchange keeps periodic images of a rank's own atoms on the GPU (on one rank
that is every ghost) and sends only the rows other ranks need, directly to the owning rank with MPI.

Not done yet: the Metal engine (no per-layer exchange there), per-atom virials, and a run across nodes.
