# Split independent structures across GPUs

Use `MultiGPU` when a batch contains multiple independent structures. One process on one node loads the same potential on each device, splits the batch by atom count and returns results in input order. See [Distribute one structure across GPUs](large-systems.md) to distribute a single periodic structure.

```python
from ase.build import bulk
from turbomace import MultiGPU

structures = [bulk("Cu", cubic=True) * (n, n, n) for n in (2, 3, 4, 5)]
multi = MultiGPU.load("model.tmace", devices=["cuda:0", "cuda:1"], precision="fp32")
out = multi.compute(structures)
print(out["energy"])  # one value per input structure
```

Omit `devices` to discover PyTorch-visible GPUs. CUDA PyTorch selects CUDA; ROCm PyTorch selects HIP. On AMD, specify distinct `hip:N` devices explicitly. HIP supports `multi.compute`. Each structure must fit on its assigned device. Small batches can leave GPUs idle.

## Relaxation, MD and PIMD on CUDA

```python
from turbomace.md import Langevin, MD, NVT
from turbomace.relax import FIRE, Relaxation

relaxed = Relaxation(multi, optimizer=FIRE()).run(structures, fmax=0.02)
dynamics = MD(multi, ensemble=NVT(Langevin(friction=0.01)), seed=7, noise="hash")
runs = dynamics.run(structures, steps=1000, temperature=300)
```

Per-structure temperatures and constraints follow the structures. `noise="hash"` makes MD noise depend on the seed, atom and step, allowing comparisons across device splits. An MD callback runs on each device's worker thread.

For [Path-integral molecular dynamics](pimd.md), pass the CUDA `MultiGPU` model or call `multi.pimd(structures, beads=16, ...)`. A walker's beads and checkpoint stay together on one device. A replica-exchange group also stays together. Specify indices into the original input when constructing its groups.
