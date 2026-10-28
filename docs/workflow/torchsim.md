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
| `device` | the model's device | torch device; its type must match the model's device type, otherwise `ValueError` |
| `dtype` | `torch.float64` | dtype of the returned tensors |
| `compute_forces` | `True` | Return forces |
| `compute_stress` | `True` | Return stress |
| `skin` | `0.5` (Å) | Verlet skin; `0` rebuilds the neighbour list on every call |
| `radial`, `spline_tol` | unset (`"spline"`, `1e-7` for a path) | Applied when `model` is a path. With a loaded model a differing value raises `ValueError`; set them in `tm.load` |
| `neighbor_list_fn` | torch-sim's `torchsim_nl` | A custom neighbour-list function with the torch-sim signature |

`skin` must be finite and non-negative, otherwise `ValueError`. `compute_forces` and `compute_stress` can also be changed afterwards as attributes.

## Neighbour list reuse

The neighbour list is built at `r_max + skin` and reused while no atom has moved far enough to matter. Edges beyond `r_max` contribute exactly zero, so reuse is exact. The list is rebuilt when:

- the largest displacement since the last build, doubled, reaches the skin;
- the number of atoms or systems changes, or the atomic numbers or the system assignment change;
- **the cell changes, or the periodic boundary conditions change.**

Any cell or PBC change rebuilds the list, because a bound based on old image shifts cannot guarantee that newly reachable periodic images are included after a cell deformation. As a consequence, variable-cell runs (NPT, cell filters) rebuild every step. A proven strain bound that would allow reuse is tracked as a GitHub issue. Writing identical values back into the cell tensor does not trigger a rebuild; only an actual change of the cell or PBC values does. With `skin=0` every call rebuilds. See the {doc}`../faq`.

## Batching

torch-sim states hold several systems. `TorchSimModel` evaluates all systems of a state in one engine call, and works with torch-sim's autobatchers. Batched calls give the highest GPU throughput; the numbers in {doc}`performance` use eight systems per call.

## Features

Charge and spin of a model with embeddings are read from the torch-sim state (`charge` and `spin`, or `total_charge` and `total_spin`); see {doc}`features`.

## Stress and non-periodic systems

Stress is the engine's virial divided by the cell volume; for systems that are not periodic in all directions it is returned as zeros.
