# torch autograd op

`turbomace.torch_op.energy` exposes the per-system energy as a differentiable torch op, so TurboMACE can sit inside larger torch computations such as combined potentials, constraints or structure optimisation with torch optimisers. The backward pass uses the engine's hand-written gradient.

```python
import torch
from turbomace.torch_op import energy

pos = positions.clone().requires_grad_(True)       # float64, shape (N, 3)
e = energy(model, pos, species, system, sender, receiver, shifts, n_systems=1)
e.sum().backward()
forces = -pos.grad
```

On a Metal model, `positions` and `shifts` on the `mps` device are float32 and are used in place; the energy and the gradient are float32 `mps` tensors.

The index tensors and `shifts` follow the `compute_torch` convention: `species`, `system`, `sender` and `receiver` are contiguous `int32` tensors. `shifts` is contiguous `float64` on CPU/CUDA and the Metal CPU-tensor path, or `float32` on MPS, with all inputs on the same device. An optional `version` argument works as in {doc}`compute`.

## Limits

`n_systems` follows `compute_torch`: it must be a nonnegative host integer that
fits in int32, and positive for nonempty positions. Floats, booleans and tensors
are rejected without silently converting them to integers.

:::{warning}
Only first-order derivatives with respect to positions are supported. Requests that build a derivative graph (`create_graph=True`) and higher-derivative APIs, including Hessians, raise `RuntimeError`. Gradients with respect to model weights are not provided.
:::

Training and Hessian-based workflows therefore need another tool. The gradient with respect to the strain is not part of this op; use `compute` or `compute_graph` for stress.
