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

One A100, MACE-OFF23 small, fp32, 192k water atoms on one rank: 186 ms per step against 116 ms for the bare
engine call on the same atoms. The difference is the ghost atoms (29% more atoms here, which every layer
processes), the skin pairs in the graph (zero beyond the cutoff; LAMMPS's default 1 A skin) and the per-layer
exchange through host memory. The ghost and border fractions shrink as domains grow. For the fastest single
large system across GPUs use `turbomace.dd` ({doc}`compute`).

Not done yet: a Kokkos/device-resident version (the exchange and the positions and forces go through host
memory), CPU and Metal engines (the per-layer exchange is CUDA only), and a native `.tmace` reader.
