# Run a model in LAMMPS

The `turbomace` pair style loads a `.tmace` file directly into LAMMPS. LAMMPS handles neighbour lists, integration and domain decomposition. The plugin runs the TurboMACE CPU, CUDA, Metal or experimental HIP engine. Simulations require no Python.

## Build the plugin

Use headers from the **same release** as your LAMMPS executable (`lmp -h`), the same MPI implementation, and a LAMMPS build with the PLUGIN package. This example is for a CUDA build on Linux, from the TurboMACE checkout.

```bash
TURBOMACE_CUDA=ON python -m pip install . -Cbuild-dir=build/release
scripts/lammps/fetch_headers.sh stable_22Jul2025 ../lammps_src

cmake -S lammps -B build/lammps \
    -DLAMMPS_HEADER_DIR="$PWD/../lammps_src/src" \
    -DTURBOMACE_LAMMPS_LIBRARY="$PWD/build/release/libturbomace_lammps.so"
cmake --build build/lammps
```

Replace the example tag with your release. For a CPU-only build, use `TURBOMACE_CUDA=OFF`. On macOS use `libturbomace_lammps.dylib`. Keep the x86 CPU variant libraries beside the base library when deploying.

On Linux AArch64, the BLAS linked into `lmp` can override the plugin's BLAS. If either CPU GEMM resolves to [Cray LibSci](../getting-started/installation.md#cray-libsci-on-linux-aarch64), TurboMACE stops at CPU engine creation to avoid crashes or incorrect energies on Grace. Link `lmp` and the plugin against OpenBLAS, or preload OpenBLAS on every rank. For example, with Slurm, use an absolute path visible on all nodes.

```bash
srun env LD_PRELOAD="/path/to/libopenblas.so.0${LD_PRELOAD:+:$LD_PRELOAD}" lmp -in in.mace
```

## Set up an input file

After `read_data`, load the plugin and map each LAMMPS atom type to its element in atom-type index order.

```text
plugin       load /path/to/turbomaceplugin.so
pair_style   turbomace water.tmace device cuda precision fp32
pair_coeff   * * H O
```

Use `units metal`, atom IDs and Newton pair updates. Every element must appear in the potential. The [complete water input](https://github.com/SMTG-Bham/TurboMACE/blob/main/lammps/examples/in.water) includes the unit settings, thermostat and timestep. With its model and data file in the working directory, run it with

```bash
mpirun -np 1 lmp -in lammps/examples/in.water \
    -var model water.tmace -var plugin "$PWD/build/lammps/turbomaceplugin.so" \
    -var data data.water
```

The log names the version and commit of the TurboMACE library that ran, for example `TurboMACE 0.1.1 (commit a87ada76)`. `modified` marks a build from a source tree with uncommitted changes.

`device auto` prefers CUDA, then an available Metal GPU for fp32, then CPU. The default precision is fp32. `precision mixed` (CUDA only) is fp32 with compensated half-precision tensor-core products, faster on large systems; see [mixed precision](../accuracy.md#mixed-precision-cuda) for its error. `head NAME` selects one head for every rank. `compute pe/atom` reads per-atom energies. The ordinary pair style supports `compute stress/atom` on models with per-atom virials.

## MPI, Metal and KOKKOS

Run one MPI rank per CUDA GPU. Ranks of one machine copy the halo from GPU to GPU if their processes can map each other's GPU memory (CUDA IPC). The start-up line then names the GPU to GPU exchange. This also works when each rank sees only its own GPU. Where a process cannot map the memory of another one, and across machines, the halo goes through host memory (`TM_LAMMPS_PEER=0` always). Use `gpu_aware yes` only with a verified CUDA-aware MPI transport. BlueBEAR's Open MPI needs UCX (`--mca pml ucx`) for device buffers. With conda-forge Open MPI, check that UCX has CUDA support and Open MPI's CUDA collectives are enabled. `ghbuf no` reduces CUDA backward-pass memory when needed. `chunk N` limits a halo message to N feature columns: by default the CPU sends each layer input in one message and a GPU at most 256 columns.

Metal supports fp32 and exchanges halo features through host memory. Ranks on a single Mac share its GPU. Use the same MPI compiler as LAMMPS for the plugin (`-DMPI_CXX_COMPILER=...`). Multi-Mac runs are unqualified.

On CUDA the engine finds the neighbours on the GPU, and LAMMPS builds no neighbour list on the CPU. The run's summary then shows no time under `Neigh` and no neighbours, unless another command such as `compute rdf` asks LAMMPS for a list. `pair_style turbomace/kk` takes the list that KOKKOS builds on the GPU below 2^21 atoms per rank, and the engine's search from there on or with `TM_LAMMPS_SEARCH=1`. With the search a rank can have more than 2^31 pairs. The engine stores up to 2^31 - 1 pairs while they take less than 40% of the device memory (25% in fp64). Above that it recomputes them at every step, which was 5 to 13% slower at 2 to 20 million atoms per GPU (`TM_LAMMPS_STORE_EDGES`). Runs that leave pairs out (`neigh_modify exclude`, `pair_style hybrid`, NULL types, molecular atom styles) and models with long-range sums keep the LAMMPS list, with at most 2^31 - 1 pairs per rank. `TM_LAMMPS_SEARCH=0` always uses the LAMMPS list.

On one A100 or B200, try `neighbor 2.0 bin`. Runs on one rank skip the neighbours in the skin there ([`TM_SKIN_ROWS`](../reference/configuration.md)), so a wide skin saves list builds at little cost. Several ranks read the whole list.

On a CPU, the model gets only the pairs of the LAMMPS list within the cutoff plus 0.5 Å, chosen anew from the same list when an atom has moved 0.25 Å. Several ranks exchange only the ghost atoms of those pairs. A wide skin therefore costs the model little time, and LAMMPS's default of 2 Å suits most runs. `TM_LAMMPS_SKIN=n` sets another width in Å.

On a CPU, one rank uses [as many of the `OMP_NUM_THREADS` threads as are fastest](../reference/configuration.md#threads) for the model. With several ranks, each uses all of its threads.

LAMMPS builds neighbour lists on one thread per rank. With the OPENMP package (`-D PKG_OPENMP=ON`), `package omp N` builds them on N threads; pair turbomace needs no suffix and gives the same results.

For CUDA KOKKOS, use a double-precision KOKKOS LAMMPS build. The plugin has been tested with `stable_30Sep2026_update1`. Configure its build with `-DTURBOMACE_KOKKOS=ON`, `-DLAMMPS_BUILD_DIR` pointing to that build, its `nvcc_wrapper` as C++ compiler and the matching `Kokkos_ARCH`. Launch with `-k on g 4 -sf kk -pk kokkos newton on neigh half` for four GPUs. The KOKKOS variant supports ordinary short-range models and global virials. Use the plain style for per-atom virials.

## Verify the benchmark layout

With a matching CPU plugin and a local model that covers Sr, Ti and O,
set the paths and run the CPU tests and a short benchmark first.

```bash
export TM_LAMMPS_PLUGIN="$PWD/build/lammps/turbomaceplugin.so"
export TM_LAMMPS_RUN='mpirun -np {n} lmp'
python -m pytest -q -rs -m 'not cuda and not hip and not metal' \
    tests/interfaces/test_lammps.py tests/interfaces/test_lammps_hip.py
python -m bench.lammps_md --model omat.tmace --variant cpu --ranks 1,2 \
    --threads 2 --cells 1 --warmup 1 --steps 2 --output lammps-cpu.json
```

The full CPU selection uses up to four MPI ranks. Build LAMMPS with
`-DPKG_EXTRA-PAIR=ON` for the three `dispersion/d3` overlay checks.
Check the skips for optional model packages and ISA builds. In `test_lammps.py`, select
CUDA with `-m cuda` and Metal with `-m metal`. Keep the screen output
enabled for all launchers.

In each benchmark row, `mpi_grid` is the observed processor grid.
Its product must equal `ranks`. LAMMPS reports `lammps_procs` as ranks
times its own `lammps_threads` per rank. The `threads` field records
the requested `OMP_NUM_THREADS`. A LAMMPS build without OpenMP can still
load a threaded plugin. Check both thread counts when comparing runs.

The benchmark checks both loop summaries against the requested atom and
step counts. It verifies precision and records the reported `pair_style`.
The CUDA variants request CUDA explicitly. Rebuild older Kokkos plugins
that print only `KOKKOS gpu/aware exchange`. The benchmark needs the
actual exchange mode to distinguish `kk` from `kk_staged`.

## Try the AMD HIP plugin

The experimental plugin uses the short-range model, with fp32 or fp64
features. LAMMPS supplies the full list and explicit ghost coordinates.
Use `newton on` so LAMMPS returns ghost forces to their owners. The engine
keeps a prepared graph until the neighbour list, row ownership, species
or chunk size changes. It exchanges layer features and their gradients
through pinned host memory between ranks. Images of local atoms stay on
the device. Direct GPU-aware MPI is unqualified and disabled.

Use a [ROCm source build](../getting-started/installation.md#build-from-source)
and matching LAMMPS headers. For example, on an MI210 with ROCm 6.3.4
and an MPI LAMMPS build with the PLUGIN package, set `LAMMPS_SRC` to
the root of the matching LAMMPS source tree first. Run these commands
from the TurboMACE tree.

```bash
export ROCM_PATH=/opt/rocm-6.3.4
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
export CMAKE_PREFIX_PATH="$ROCM_PATH:${CMAKE_PREFIX_PATH:-}"
TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON python -m pip install . -Cbuild-dir=build/amd \
    -Ccmake.define.CMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
export TM_HIP_LIB="$PWD/build/amd/libturbomace_lammps_hip.so"
cmake -S lammps -B build/amd-plugin -DLAMMPS_HEADER_DIR="$LAMMPS_SRC/src" \
    -DTURBOMACE_LAMMPS_LIBRARY="$TM_HIP_LIB"
cmake --build build/amd-plugin
```

The ordinary plugin was built against `stable_22Jul2025`.
The base library remains usable without ROCm. Set
`TURBOMACE_LAMMPS_HIP_LIB=OFF` in CMake to omit the second library.

```text
plugin load /absolute/path/to/build/amd-plugin/turbomaceplugin.so
pair_style turbomace model.tmace device hip precision fp64 gpu_aware no
pair_coeff * * H C O
```

Select `device hip` explicitly. The local MPI rank selects a visible HIP
ordinal modulo the device count. `TM_LAMMPS_DEVICE` overrides it. An
unavailable device is an error. The existing `auto` order stays unchanged.
Use a short-range model without per-atom feature inputs. Global virials
and per-atom energies are available. Per-atom virials, mixed precision,
`ghbuf yes`, long-range models and `fourier_d3` are unsupported.

Native callers keep the v13 table. The optional symbol
`turbomace_lammps_hip_api()` returns the HIP v1 table or a null pointer.
Check the symbol, pointer and version before using `devices` or
`load_head`. Use the ordinary table from the same library for `info`,
`compute` and `destroy`. Device inputs and outputs use HIP pointers.
Halo metadata and the global virial use host arrays. Leave
`TM_DEVICE_EXCHANGE` clear. See the contract in
`cpp/include/turbomace/lammps_api.h`.

### Build KOKKOS for HIP

The following configuration uses the full `stable_30Sep2026_update1`
source tree, the bundled Kokkos, rocThrust and `hipcc`. Match both the
architecture and the MPI installation to the plain plugin. Set
`LAMMPS_SRC` to this checkout and use a separate build directory for
each layout.

```bash
export KK_BUILD="$PWD/build/lmp-kk"
cmake -S "$LAMMPS_SRC/cmake" -B "$KK_BUILD" -DCMAKE_CXX_COMPILER=hipcc \
    -DCMAKE_CXX_STANDARD=20 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DBUILD_MPI=ON -DBUILD_OMP=OFF -DPKG_PLUGIN=ON -DPKG_KOKKOS=ON \
    -DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_AMD_GFX90A=ON -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_HIP_MULTIPLE_KERNEL_INSTANTIATIONS=OFF \
    -DKOKKOS_PREC=double -DKOKKOS_LAYOUT=legacy
cmake --build "$KK_BUILD" --target lmp
cmake -S lammps -B build/amd-kk-plugin -DCMAKE_CXX_COMPILER=hipcc \
    -DTURBOMACE_KOKKOS=ON -DLAMMPS_BUILD_DIR="$KK_BUILD" \
    -DLAMMPS_HEADER_DIR="$LAMMPS_SRC/src" -DTURBOMACE_LAMMPS_LIBRARY="$TM_HIP_LIB"
cmake --build build/amd-kk-plugin
```

The plugin reads the HIP target, precision and layout from the configured
build. It uses contiguous triples directly and packs strided coordinates
on the GPU when `KOKKOS_LAYOUT=default` requires it. It constructs edges
from the full Kokkos list and adds forces on device, including ghosts.
It synchronizes per-atom energies to the host only when LAMMPS requests
them. Use the Kokkos device and `gpu/aware off`. The pair style requests
a full list independently of the package default.

### Check the LAMMPS backends

These are build and host checks so far. Numerical qualification and timing
on AMD devices remain open in #254 and #261. With the development
dependencies installed and the matching executables available:

```bash
export TM_LAMMPS_HIP_PLUGIN="$PWD/build/amd-plugin/turbomaceplugin.so"
export TM_LAMMPS_HIP_RUN='mpirun -np {n} lmp'
export TM_LAMMPS_KK_HIP_PLUGIN="$PWD/build/amd-kk-plugin/turbomaceplugin.so"
export TM_LAMMPS_KK_HIP_RUN="mpirun -np {n} $KK_BUILD/lmp -k on g {n} -sf kk -pk kokkos newton on neigh half"
python -m pytest -m hip -rs tests/interfaces/test_lammps_hip.py
python -m bench.lammps_md --model omat.tmace --variant hip,kk_hip --ranks 1,2 \
    --precision fp64 --output lammps-amd.json
```

The example assumes two visible cards on one node. The Kokkos test and
benchmark append `gpu/aware off` to the launch command. Check that all
twelve device cases run. Four verify refusals for `gpu_aware yes` and
`newton off`. The other eight compare energies, individual atom energies,
forces and the six independent virial components with CPU results on
the actual frames. Run both Kokkos layouts. Compare warmed loop seconds
and atom-steps/s on the same idle devices with identical MPI placement.
The HIP motion tests and benchmark set `TM_LAMMPS_PROFILE=1` and
require a report per rank. To require every test and keep the profiles,
use the [allocation-specific checks](hip.md#require-allocation-specific-checks)
with `--require lammps kokkos`.
Profiles include the last owned, ghost and edge counts, cumulative staged
MPI bytes, retained pinned capacity, Linux peak RSS and the process peak
of TurboMACE device buffers on that ordinal. Library workspaces, Kokkos
views and driver allocations require a separate device profiler. Use
`compute turbomace/timing` for synchronized stage timings in a separate run.

## Select model-specific options

| Model or correction | How to use it |
| --- | --- |
| Charge/spin embeddings | Freeze the values at export with `--total-charge` and `--total-spin`. Per-atom embedding inputs are unsupported. |
| [Run a MACE-POLAR model](polar.md) | Use `charge Q spin M`. Fully periodic, field-free calculations support several ranks. Open systems, slabs or `efield EX EY EZ` require one rank. |
| [Apply a uniform electric field with MACEField](macefield.md) | Choose `device cpu`, `device cuda` or `device metal` and set `efield EX EY EZ` in V/Å. All three support multiple ranks. `pair_style turbomace/kk` refuses MACEField models. |
| [Evaluate latent charges with MACELES](maceles.md) | Use a fully periodic box on any supported rank count or an open box on one rank. Distributed runs use the direct sum. |
| [Dispersion corrections](dispersion.md) | `fourier_d3 S6 S8 A1 A2` enables FourierD3 on a fully periodic box with the plain pair style. Python dispersion settings are external to the file. This option cannot return per-atom virials. D4 is unavailable here. |

For stage timings, add `compute t all turbomace/timing` and sample the values with `fix ave/time` or `thermo_style`. `c_t[1]` is total pair time, `c_t[4]` and `c_t[5]` are forward and backward, and `c_t[10]` is the slowest-to-mean rank ratio. Enabling the compute introduces synchronization at stage boundaries.
