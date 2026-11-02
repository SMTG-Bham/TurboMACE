# LAMMPS

`pair_style turbomace` runs a TurboMACE model inside LAMMPS on CUDA GPUs, one GPU per MPI rank. LAMMPS does
the domain decomposition, ghost atoms, neighbour lists, migration, integration and I/O; the pair style
evaluates each rank's owned and ghost atoms with the CUDA engine. Message passing needs the features of
ghost atoms at every layer, so before each interaction layer after the first the engine sends the border
atoms' layer inputs to the ranks that hold them as ghosts, and after that layer's backward pass it returns
the ghosts' gradients, both through LAMMPS forward and reverse communication (the same per-layer exchange
as {doc}`compute`'s `turbomace.dd`). The ghost shell is one cutoff (plus skin) wide, not one cutoff per layer.

It is a LAMMPS plugin: build it against the headers of the LAMMPS you run, then load it with
`plugin load` (no LAMMPS rebuild). The plugin loads the model through Python once, at `pair_style` time
(`turbomace.load`), and then calls the engine through a small C interface (`cpp/include/turbomace/lammps_api.h`),
so no Python runs during the steps.

```text
plugin       load /path/turbomaceplugin.so
pair_style   turbomace model.tmace precision fp32
pair_coeff   * * H O
```

- `pair_style turbomace <model.tmace> [precision fp32|fp64] [chunk N]`: `precision` as in `turbomace.load`
  (default `fp32`); `chunk` caps the columns per message of the per-layer exchange (default 256).
- `pair_coeff * * El1 El2 ...`: one element symbol per atom type, in type order. Every element must be in the
  model.
- Needs `newton pair on` (the default) and atom IDs. Each rank uses GPU `local rank % visible GPUs`
  (`TM_LAMMPS_DEVICE` overrides). Global energy, forces, per-atom energies and the global virial (the engine's
  exact edge virial, not `fdotr`) are supported; per-atom virials are not.

## Building

The plugin needs the LAMMPS `src` headers of the exact release you run (`lmp -h` prints it; the PLUGIN
package must be installed), an MPI matching that build and Python with development headers.

```bash
scripts/lammps/fetch_headers.sh stable_22Jul2025 ../lammps_src     # headers only, outside the repository
cmake -S lammps -B build/lammps -DLAMMPS_HEADER_DIR=../lammps_src/src
cmake --build build/lammps                                          # build/lammps/turbomaceplugin.so
```

On BlueBEAR `scripts/cluster/build_lammps_plugin.sh` does both against the `LAMMPS/22Jul2025-foss-2024a-kokkos`
module, and `scripts/cluster/lammps_env.sh` runs a command with that module and the TurboMACE environment:

```bash
scripts/cluster/lammps_env.sh mpirun -np 4 lmp -in lammps/examples/in.water \
    -var model MACE-OFF23_small.tmace -var plugin build/lammps/turbomaceplugin.so -var data data.water
```

At run time `import turbomace` must work in the Python LAMMPS embeds. For a virtual environment set
`TM_PYTHON_SITE` to its `site-packages` (the plugin adds it with `site.addsitedir`, so an editable install's
import hook works too).

## Accuracy and speed

`tests/test_lammps.py` (needs `TM_LAMMPS_PLUGIN` and `TM_LAMMPS_RUN`) compares LAMMPS on 1 and 2 ranks with
`turbomace.compute`: energy within 1e-10 eV/atom, forces within 1e-10 eV/A and pressure to rounding in fp64;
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
TurboMACE 1.41 s (1.80x); from one to two GPUs symmetrix gains 1.76x, TurboMACE 1.86x.

Energies agree to float32 rounding (975k atoms: 1.8e-7 eV/atom). The largest system on one A100: symmetrix
975k atoms (1.31M needs another 2.5 GiB, 1.71M a 33 GiB buffer), TurboMACE 13.1M atoms (14.9M runs out of
memory). Our bare engine on the same atoms takes 2.30 s at 975k and 92 ms at 40k. Inside LAMMPS the ghost atoms
sort after the owned ones and the interaction layers run only over the owned rows (the ghosts' layer inputs
arrive through the exchange, so their per-atom layer work is skipped); what remains is mostly the skin pairs
and the exchange. Before the ghost rows were skipped the plugin took 116 ms (40k) and 2.62 s (975k); the
two-GPU figures below predate it. The per-layer exchange keeps periodic images of a rank's own atoms on the GPU (on one rank that is every
ghost) and sends only the rows other ranks need, directly to the owning rank with MPI, staged through pinned
host memory.

Not done yet: a Kokkos/device-resident version (the exchange and the positions and forces go through host
memory), CPU and Metal engines (the per-layer exchange is CUDA only), and a native `.tmace` reader.
