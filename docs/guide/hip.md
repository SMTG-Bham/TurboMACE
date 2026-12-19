# Run on AMD GPUs with HIP

The experimental Linux HIP backend supports fp64 and fp32 MACE inference with spline or exact radial functions. Generic eager execution is the default. Explicit tiling and optional runtime specialisation or graph replay have separate controls and qualification scope. The tested hardware is the MI210 (gfx90a, wave64, ROCm 6.3.4). Trained-model exceptions and compiler-dependent errors are listed in [Accuracy and validation](../accuracy.md). Radeon and wave32 remain unqualified. The PyPI wheels do not include HIP. [Build from source](../getting-started/installation.md#build-from-source) to compile the extension.

## Compute from ASE structures

```python
from ase.build import bulk
import turbomace as tm

model = tm.load("model.tmace", device="hip:0", precision="fp32")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
out = model.compute(atoms, node_energy=True)
print(out["energy"], out["forces"].shape)
```

Host calls build neighbour lists on CPU and finish device work before returning. Geometry and outputs are float64 at both feature precisions. `max_atoms` bounds batches of independent structures. A typed allocation failure can trigger a smaller batch. An individual structure must still fit.

The ASE calculator, host-driven ASE MD and optimisation, [Vibrations, phonons and thermochemistry](vibrations.md) and [Split independent structures across GPUs](multi-gpu.md) inference can use this route. An explicit D2, D3 or D4 correction runs on the host. TurboMACE's native MD, relaxation and PIMD drivers, torch-sim, LAMMPS and domain decomposition have no HIP path. See [Capability matrix](../reference/capabilities.md) for model coverage.

## Keep tensors on the device

Use a ROCm build of PyTorch that matches the native HIP runtime major and minor versions. PyTorch names a ROCm device `cuda:N` and TurboMACE names the same device `hip:N`.

```python
import torch
import turbomace as tm
from ase.build import bulk
from turbomace.neighbors import build_graph

torch.cuda.init()
model = tm.load("model.tmace", device="hip:0")
atoms = bulk("Cu", cubic=True)
g, _, _ = build_graph([atoms], model.r_max, model.species_of)
arrays = (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)
inputs = [torch.as_tensor(x, device="cuda:0").contiguous() for x in arrays]
version = tm.next_graph_version()
out = model.compute_torch(*inputs, g.n_systems, version=version, check_geometry=True)
```

Geometry is float64 and indices are int32. Increment the version when species, system assignments, edges or image indices change. When using integer image shifts, supply current cells as well. `prepare_graph` can retain the topology across calls. Position derivatives use `torch_op.energy`. Resident calls exclude host dispersion.

Calls enqueue on the current PyTorch stream. Order external producers and consumers with events or `wait_stream`. Warm, untiled calls with cached topology and `check_geometry=False` can enqueue asynchronously. Graph preparation, feature checks and geometry checks may synchronize. Use `model.engine.check_geometry()` to check the last call. Serialize calls sharing a model.

## Fit a graph into memory

HIP defaults to untiled execution with checkpointing off. With the arena planner enabled, set a positive `model.engine.tile_rows` to limit receiver rows per tile. `keep_tiles=-1` lets available memory decide whether to retain backward values. `lazy_tile_lists=1` builds lists as needed. Tiling leaves geometry and exact radial buffers at full-graph size.

Use `model.engine.auto_checkpoint = -1` to allow interaction-layer recomputation when the untiled estimate exceeds available memory. `release_workspace()` refreshes the estimate. Recovery requires a typed allocation failure. Extreme ROCm exhaustion can abort the process. See [Options and environment variables](../reference/configuration.md) for controls and [Test experimental HIP execution modes](hip-runtime-preparation.md) for experimental execution modes.
