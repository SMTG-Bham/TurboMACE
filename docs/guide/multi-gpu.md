# Several GPUs: batches of structures

{class}`turbomace.MultiGPU` spreads a batch of independent structures over the GPUs of one node. It holds one
model per CUDA or HIP device, sends each structure to one device, runs the devices in parallel and returns the
results in input order. Use it for high-throughput screening: many relaxations, many MD replicas, or large
single-point batches.

For one structure too large for a single GPU, see {doc}`large-systems` instead.

## CUDA inference and simulations

```python
from ase.build import bulk

from turbomace import MultiGPU
from turbomace.md import NVT, Langevin
from turbomace.relax import FIRE

structures = [bulk("Cu", "fcc", a=3.6 + 0.01 * i, cubic=True) * (3, 3, 3) for i in range(32)]

multi = MultiGPU.load("model.tmace", devices=["cuda:0", "cuda:1"], precision="fp32")
print(len(multi), "devices")

res = multi.compute(structures)                               # same format as TurboMACE.compute
relaxed = multi.relax(structures, optimizer=FIRE(), fmax=0.02)
runs = multi.md(structures, ensemble=NVT(Langevin(friction=0.01)), temperature=300, steps=1000)
print(res["energy"][:3], relaxed[0].energy, runs[0].log["temperature"][-1])
```

This runs as one process on a node with several GPUs; no `torch.distributed` set-up is needed. Reusable configurations
accept `multi` directly: `MD(multi, ensemble=NVE()).run(structures, steps=1000)` or
`Relaxation(multi, optimizer=FIRE()).run(structures, fmax=0.02)`.

| Call | Accepts | Returns |
| --- | --- | --- |
| `MultiGPU.load(path, devices=None, **load_kwargs)` | a `.tmace` path or `Program`; `devices` such as `["cuda:0", "cuda:1"]` (default: every PyTorch-visible GPU, including ROCm); `precision`, `radial`, `spline_tol`, `dispersion`, ... as in {func}`turbomace.load` | a `MultiGPU` |
| `MultiGPU(models)` | models of the same potential on distinct CUDA devices or distinct HIP devices | a `MultiGPU` |
| `multi.compute(structures, forces=True, stress=True, node_energy=False, max_atoms=None)` | `ase.Atoms` or a list | the dictionary of {meth}`turbomace.TurboMACE.compute` |
| `multi.relax(structures, **kwargs)` | the constructor and `run` arguments of {class}`turbomace.relax.Relaxation` except `model` | a `RelaxResult` for one `Atoms`, otherwise a list |
| `multi.md(structures, **kwargs)` | the constructor and `run` arguments of {class}`turbomace.md.MD` except `model` | an `MDResult` for one `Atoms`, otherwise a list |

Per-structure arguments are split with the structures: a `temperature` list in `md`, and a list of
constraint lists (one per structure) in both drivers. With `return_stats=True`, the statistics come back as a
dictionary keyed by device. Callbacks run in the devices' worker threads; synchronize shared callback state yourself.
Replica-exchange groups stay together on one device.

A single `Atoms` passed to `multi.compute` is evaluated by the first model. No operation splits
one structure over the devices; use domain decomposition for that.

## HIP inference

```python
multi = MultiGPU.load("model.tmace", devices=["hip:0", "hip:1"], precision="fp32")
result = multi.compute(structures)
```

Explicit HIP device selection does not require PyTorch. Default device discovery does, and uses
ROCm devices when that is the installed Torch build. HIP supports inference here; `multi.md`
and `multi.relax` reject it. All models must use the same backend, potential, precision and
settings; the wrapper checks backend and device uniqueness but does not compare model weights.
See {doc}`hip` for qualification and the dynamic-LibSci cold-preparation serialization rule.

## How the work is split

The largest structures are assigned first, each to the device with the fewest atoms so far. Every device
then runs its share with the ordinary single-GPU code, in its own thread (the engine releases the Python
GIL while it computes), batching as `relax` and `md` always do. Throughput scales with the number of devices
when there are enough structures to fill each one; with only a few structures, the largest one sets the time.

On two A100 80 GB GPUs, 24 SrTiO3 cells (450k atoms in total, MACE-OMAT-0 medium, fp32) evaluated 1.94 times
and relaxed 1.99 times as fast as on one GPU.

## Results compared with one GPU

- Energies, forces and stresses agree with a single-GPU run to rounding (a different batch can change the
  summation order).
- MD initial velocities follow each structure. Deterministic dynamics agree to numerical tolerance;
  small force rounding differences can grow along a trajectory.
- Thermostat noise is drawn per batch by default, so Langevin and other stochastic trajectories differ from a
  single-GPU run, with the same statistics. Pass `noise="hash"` to `md` to make the noise depend only on the
  seed, the atom and the step, and the noise independent of how the structures are split. Floating-point path differences can
  still change a long trajectory.

## Requirements

- A CUDA or HIP build and at least one matching visible GPU; empty discovery raises
  `ValueError: no visible GPU devices`. Native simulations require CUDA.
- One model per device; giving two models on the same device raises `ValueError`.
- On a Slurm cluster, request the GPUs on one node (for example `--gres=gpu:2`); see {doc}`hpc`.
