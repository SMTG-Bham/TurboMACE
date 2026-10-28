# torch-sim model

`TorchSimModel` wraps a TurboMACE model as a torch-sim `ModelInterface`, so it can drive torch-sim molecular dynamics and relaxation. It needs the `torchsim` extra (`torch-sim-atomistic`); importing `turbomace.torchsim` without it raises `ImportError`.

```python
import turbomace as tm
from turbomace.torchsim import TorchSimModel

tm_model = tm.load("model.tmace", device="cuda")
ts_model = TorchSimModel(tm_model, skin=0.5)
```

An integrator example is in {doc}`../examples/index`.

## Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | | A `TurboMACE` instance or a `.tmace` path (loaded on `device`, default the CPU, with `radial` and `spline_tol`) |
| `device` | the model's device | torch device; its type must match the model's device type, otherwise `ValueError` (a Metal model matches `mps`; given a path with an `mps` device the model is loaded for Metal in fp32) |
| `dtype` | `torch.float64` | dtype of the returned tensors. Must be `torch.float32` on `mps` (Apple GPUs have no float64) |
| `compute_forces` | `True` | Return forces |
| `compute_stress` | `True` | Return stress |
| `skin` | `0.5` (Å) | Verlet skin; `0` rebuilds the neighbour list on every call |
| `radial`, `spline_tol` | unset (`"spline"`, `1e-7` for a path) | Applied when `model` is a path. With a loaded model a differing value raises `ValueError`; set them in `tm.load` |
| `neighbor_list_fn` | `cuda_neighbor_list` on CUDA models, torch-sim's `torchsim_nl` on the CPU | A custom neighbour-list function with the torch-sim signature. `turbomace.neighbors.cuda_neighbor_list` is a GPU cell list with that signature (CUDA build only); on an A100 it is 2-3.6x faster than `torch_sim.neighbors.alchemiops_nl_cell_list` with identical edge sets (see `PERF_NOTES.md`). It is the default on CUDA models. |

On the Apple GPU (`device=torch.device("mps")`, `dtype=torch.float32`, a Metal model) the state tensors are float32 and are read by the engine in place. The neighbour list, the Verlet-skin test and the cell shifts are handled on the host in float64 (unified memory), so each step reads the positions back once.

`skin` must be finite and non-negative, otherwise `ValueError`. `compute_forces` and `compute_stress` can also be changed afterwards as attributes.

## Neighbour list reuse

The neighbour list is built at `r_max + skin` and reused while no atom has moved far enough to matter. Edges beyond `r_max` contribute exactly zero, so reuse is exact. The list is rebuilt when:

- the largest displacement since the last build, doubled, reaches the skin;
- the number of atoms or systems changes, or the atomic numbers or the system assignment change;
- the cell has changed so much that a pair could have entered the cutoff (the strain rule below), or the periodic boundary conditions change.

The list is built out to `r_max + skin` and reused while `2u + eps (r_max + skin) < skin`, where `u` is the largest displacement of any atom relative to its affinely deformed position at the last build (`x - f0 C`, with `f0` the fractional coordinates then) and `eps = ||C0^-1 (C - C0)||` is the strain relative to the cell at the last build. A pair that was not in the list was at least `r_max + skin` long when the list was built and its length changes by at most `eps` times that plus `2u`, so none can have entered `r_max` while the inequality holds: reuse is exact, also under a changing cell (barostat, cell filter). The cell and the positions are compared by value on every step, so writes that bypass a tensor's version counter (through `.data` or a numpy view) are seen. Two fallbacks: with no periodic direction the cell is ignored, and with a singular cell and a periodic direction (where `C0^-1` does not exist) any change of the cell rebuilds. With `skin=0` every call rebuilds. The ASE calculator uses the same rule (see {doc}`ase`). See the {doc}`../faq`.

## Batching

torch-sim states hold several systems. `TorchSimModel` evaluates all systems of a state in one engine call, and works with torch-sim's autobatchers. Batched calls give the highest GPU throughput; the numbers in {doc}`performance` use eight systems per call.

## Features

Charge and spin of a model with embeddings are read from the torch-sim state (`charge` and `spin`, or `total_charge` and `total_spin`); see {doc}`features`.

## Stress and non-periodic systems

Stress is the engine's virial divided by the cell volume; for systems that are not periodic in all directions it is returned as zeros.
