# Split independent structures across GPUs

Use `MultiGPU` to spread a batch of independent structures over the GPUs of one node. Each structure runs whole on one GPU. To simulate one structure that is too large or too slow for a single GPU, see [Simulate very large systems](large-systems.md) instead.

## Evaluate a batch

`MultiGPU.load` loads the same potential on each device. `compute` splits the batch by atom count, runs the devices in parallel and returns the results in input order, in the same format as `model.compute`.

```python
from ase.build import bulk
from turbomace import MultiGPU

structures = [bulk("Cu", cubic=True) * (n, n, n) for n in (2, 3, 4, 5)]
multi = MultiGPU.load("model.tmace", devices=["cuda:0", "cuda:1"], precision="fp32")
out = multi.compute(structures)
print(out["energy"])  # one value per input structure
```

One Python process drives all the GPUs, so start the script with `python`, not `torchrun`. Omit `devices` to use every GPU that PyTorch can see. Each structure must fit on its device, and a batch with fewer structures than GPUs leaves some GPUs idle.

On AMD GPUs, ROCm PyTorch finds the devices. Without it, pass `devices=["hip:0", "hip:1"]`. HIP supports `multi.compute` only. See [Run on AMD GPUs with HIP](hip.md).

## Relaxation, MD and PIMD on CUDA

Pass `multi` wherever the drivers take a model. MD with a native or PLUMED bias needs a single device. This continues the script above.

```python
from turbomace.md import Langevin, MD, NVT
from turbomace.relax import FIRE, Relaxation

relaxed = Relaxation(multi, optimizer=FIRE()).run(structures, fmax=0.02)
dynamics = MD(multi, ensemble=NVT(Langevin(friction=0.01)), seed=7, noise="hash")
runs = dynamics.run(structures, steps=1000, temperature=300)
```

Each result list is in input order. A per-structure `temperature` list and per-structure constraints follow their structures to the device. `noise="hash"` draws the thermostat noise from the seed, atom and step, so a run does not depend on how the batch is split. An MD `callback` runs in each device's worker thread. With `return_stats=True`, the statistics come back as a dictionary keyed by device.

For [path-integral molecular dynamics](pimd.md), pass `multi` as the model or call `multi.pimd(structures, beads=16, ...)`. Each walker keeps its beads and checkpoint on one device, and a replica-exchange group stays on one device. Give the exchange groups as indices into the full input list.

See the [`MultiGPU` API](../reference/modules/turbomace.rst) for all options.
