# Run a model in LAMMPS

The `turbomace` pair style loads a `.tmace` file directly into LAMMPS. LAMMPS handles neighbour lists, integration and domain decomposition. The plugin runs the TurboMACE CPU, CUDA or Metal engine and requires no Python during a simulation.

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

Run one MPI rank per CUDA GPU. Halo exchange stages through host memory by default. Use `gpu_aware yes` only with a verified CUDA-aware MPI transport. BlueBEAR's Open MPI needs UCX (`--mca pml ucx`) for device buffers. With conda-forge Open MPI, check that UCX has CUDA support and Open MPI's CUDA collectives are enabled. `ghbuf no` reduces CUDA backward-pass memory when needed. `chunk N` limits a halo message to N feature columns: by default the CPU sends each layer input in one message and a GPU at most 256 columns.

Metal supports fp32 and exchanges halo features through host memory. Ranks on a single Mac share its GPU. Use the same MPI compiler as LAMMPS for the plugin (`-DMPI_CXX_COMPILER=...`). Multi-Mac runs are unqualified.

CUDA runs from 2^21 atoms per rank find their neighbours in the engine, and LAMMPS builds no neighbour list, so a rank can have more than 2^31 pairs. The engine stores up to 2^31 - 1 pairs while they take less than 40% of the device memory (25% in fp64). Above that it recomputes them at every step, which was 5 to 13% slower at 2 to 20 million atoms per GPU (`TM_LAMMPS_STORE_EDGES`). Runs that leave pairs out (`neigh_modify exclude`, `pair_style hybrid`, NULL types, molecular atom styles) and models with long-range sums keep the LAMMPS list, with at most 2^31 - 1 pairs per rank. `TM_LAMMPS_SEARCH=0` always uses the LAMMPS list.

On one A100 or B200, try `neighbor 2.0 bin`. Runs on one rank skip the neighbours in the skin there ([`TM_SKIN_ROWS`](../reference/configuration.md)), so a wide skin saves list builds at little cost. Several ranks read the whole list.

LAMMPS builds neighbour lists on one thread per rank. With the OPENMP package (`-D PKG_OPENMP=ON`), `package omp N` builds them on N threads; pair turbomace needs no suffix and gives the same results.

For CUDA KOKKOS, use a double-precision KOKKOS LAMMPS build. The plugin has been tested with `stable_30Sep2026_update1`. Configure its build with `-DTURBOMACE_KOKKOS=ON`, `-DLAMMPS_BUILD_DIR` pointing to that build, its `nvcc_wrapper` as C++ compiler and the matching `Kokkos_ARCH`. Launch with `-k on g 4 -sf kk -pk kokkos newton on neigh half` for four GPUs. The KOKKOS variant supports ordinary short-range models and global virials. Use the plain style for per-atom virials.

## Select model-specific options

| Model or correction | How to use it |
| --- | --- |
| Charge/spin embeddings | Freeze the values at export with `--total-charge` and `--total-spin`. Per-atom embedding inputs are unsupported. |
| [Run a MACE-POLAR model](polar.md) | Use `charge Q spin M`. Fully periodic, field-free calculations support several ranks. Open systems, slabs or `efield EX EY EZ` require one rank. |
| [Apply a uniform electric field with MACEField](macefield.md) | Choose `device cpu`, `device cuda` or `device metal` and set `efield EX EY EZ` in V/Å. All three support multiple ranks. `pair_style turbomace/kk` refuses MACEField models. |
| [Evaluate latent charges with MACELES](maceles.md) | Use a fully periodic box on any supported rank count or an open box on one rank. Distributed runs use the direct sum. |
| [Dispersion corrections](dispersion.md) | `fourier_d3 S6 S8 A1 A2` enables FourierD3 on a fully periodic box with the plain pair style. Python dispersion settings are external to the file. This option cannot return per-atom virials. D4 is unavailable here. |

For stage timings, add `compute t all turbomace/timing` and sample the values with `fix ave/time` or `thermo_style`. `c_t[1]` is total pair time, `c_t[4]` and `c_t[5]` are forward and backward, and `c_t[10]` is the slowest-to-mean rank ratio. Enabling the compute introduces synchronization at stage boundaries.
