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

For [path-integral molecular dynamics](pimd.md), pass `multi` as the model or call `multi.pimd(structures, beads=16, ...)`. By default each walker keeps its beads and checkpoint on one device, and a replica-exchange group stays on one device. Give the exchange groups as indices into the full input list.

### Share one ring across GPUs

For a long path or a single exchange ladder, use `split_beads=True`.

```python
ring, stats = multi.pimd(structures[0], beads=32, steps=500, temperature=300,
                         split_beads=True, checkpoint_dir="ring", return_stats=True)
print(stats["cuda:0"].force_batches)
```

The first device advances all paths, evaluates the bias and decides
exchanges. It sends contiguous bead ranges to the other devices and
collects their forces, energies and any strain derivatives. Each range
contains the same walkers, so the atom counts are balanced to within one
bead. `max_atoms` still limits individual force calls on each GPU. Extra
devices beyond the number of beads are idle.

The first device reports aggregate statistics. The checkpoint directory
has one `latest` file, as for a single device. Use a fresh directory when
switching from a pool that split whole walkers. Use the same model and
numerical settings on all devices. This option supports full-bead Trotter
and Eco runs. Contractions and Suzuki–Chin forces are unsupported.

This scheduling option is experimental. Transfers and extra launches can
outweigh the saving on small paths. Measure the same case with
`turbomace bench pimd --multi-gpu --split-beads --model MODEL.tmace`
on the intended GPUs. To compare an entire temperature ladder, use

```bash
turbomace bench pimd --multi-gpu --model MODEL.tmace --devices cuda:0 cuda:1 \
    --split-beads --walkers 4 --exchange-interval 10 --output ladder.json
```

Inspect every timed repeat for exchange counts, final bead displacements and
differences in the logged energies before comparing the fastest times.

See the [`MultiGPU` API](../reference/modules/turbomace.rst) for all options.
