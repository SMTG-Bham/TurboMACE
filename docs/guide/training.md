# Training: second derivatives and weight gradients

The engines give energies and first derivatives (forces, stress), with the model weights fixed. Training a model,
force matching and autograd Hessians need more: gradients with respect to the weights, and derivatives of the forces
(`create_graph=True`). `turbomace.torch_op.energy` gives second derivatives in the positions (through this path) for a
CPU or CUDA float64 model loaded with `radial="exact"`, on the model's device, and raises `RuntimeError` for any other
model.
`turbomace.training.TrainableProgram` provides them, and weight gradients, through a separate, much slower path: it
evaluates the model's program with plain torch operations (the reference executor the engines are tested against), on
the CPU or a CUDA device, in float64 or float32, with the weights as
`torch.nn.Parameter`. The energy is differentiable to any order in the positions, the edge shifts and the weights.

```python
import torch
import turbomace as tm
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram

program = tm.Program.load("model.tmace")
net = TrainableProgram(program)            # trainable weights: net.parameters()
opt = torch.optim.Adam(net.parameters(), lr=1e-4)

model = tm.load(program)                   # only for its element map and cutoff
g, _, _ = build_graph(structures, model.r_max, model.species_of)
as_t = lambda x: torch.from_numpy(x)
args = (as_t(g.positions), as_t(g.species), as_t(g.system), as_t(g.sender), as_t(g.receiver),
        as_t(g.shifts), g.n_systems)

for _ in range(100):
    opt.zero_grad()
    energies, forces = net.energy_forces(*args)            # forces keep their graph (create_graph=True)
    loss = ((energies - e_ref) ** 2).mean() + ((forces - f_ref) ** 2).mean()
    loss.backward()                                        # d(loss)/d(weights), through the forces
    opt.step()

tm.load(net.to_program()).compute(atoms)                   # the trained model on the fast engine
net.to_program().save("trained.tmace")
```

`forward` takes the graph of {doc}`interfaces` (`torch_op.energy`): positions and shifts as float64 CPU tensors,
the index tensors as any integer type, and `features=` for joint-embedding features and per-structure heads
(`{"head": [...]}` for a program exported with several heads). It returns the per-system energies;
`energy_forces` also returns the forces, differentiable in turn. For a Hessian, use `torch.autograd.functional.hessian`
on `net(...)`. For a stress or virial loss, strain the positions and the (Cartesian) shifts with a strain per
structure that requires gradients and differentiate with respect to it; the shifts may require gradients here.
The result is the engine's `dE_dstrain` (the stress times the cell volume):

```python
pos, species, system, sender, receiver, shifts, n = args
eps = torch.zeros(n, 3, 3, dtype=torch.float64, requires_grad=True)
b = system.long()
energies = net(pos + torch.einsum("ni,nij->nj", pos, eps[b]), species, system, sender, receiver,
               shifts + torch.einsum("ei,eij->ej", shifts, eps[b[sender.long()]]), n)
de_dstrain, = torch.autograd.grad(energies.sum(), eps, create_graph=True)   # (n, 3, 3)
```

## What is trained

The parameters are the program's weight tensors: the element embedding, the radial MLPs (weights, biases,
LayerNorm and the pair inputs of the non-linear blocks), every linear and per-element linear map, the symmetric
contraction weights, the attention edge MLP and the readouts. `net.weights` holds them, keyed by the program tensor
name (`"linear_w#12"` is the key `"linear_w_12"`; `net.tensor_names` maps them back). To freeze some, set
`requires_grad_(False)` on them.

Fixed: the coupling coefficients of the convolution and of the symmetric contraction (constants of the
architecture), everything stored as op attributes (scale and shift, radial basis frequencies, ZBL constants, covalent
radii), the joint embedding's weights (charge and spin features are embedded in NumPy), and the reference energies
`e0` unless `TrainableProgram(program, train_e0=True)` (mace-torch keeps its atomic energies fixed too).

The density normalisation `1 / (a rho + b)` is kept as attributes of the `node_div` ops; their `a` and `b` are
parameters (`net.attr_names`), because the non-linear interaction blocks train them in mace-torch (`beta`, `alpha`).
The density blocks use the same op with the constants `a = b = 1`, which mace-torch does not train: they are fixed by
default (not parameters, written back unchanged by `to_program()`), so the parameters stay within mace-torch's model.
`TrainableProgram(program, train_density_norm=True)` makes them parameters too. The two kinds of `node_div` are told
apart from the program: a non-linear block's output is added to its residual before the gate, a density block's is not.

The program's tensors are a reparametrisation of the mace-torch weights the exporter read: e3nn's normalisation
constants are folded into them and per-element maps are expanded. The model is the same function and the gradients
are exact for it (checked against mace-torch's), but learning rates and weight decay do not carry over from a
mace-torch training run one to one.

## Accuracy and cost

The training path evaluates the radial MLP exactly, as `load(..., radial="exact")` does: its energies and forces
equal that engine's to rounding (1e-10 eV/atom, 1e-9 eV/A), and the default spline engine's to the spline tolerance.
Weight gradients of energy and force losses and position Hessian-vector products agree with mace-torch's own
autograd to 1e-7 relative (`tests/interfaces/test_training.py`).

It is much slower than the engine and slower than mace-torch itself; use it for fine-tuning and for derivatives the
engine does not give, not for inference. One training step (energies, forces with `create_graph=True`, a
force + energy loss and `loss.backward()`) on a 64-atom cell, 16 threads of a shared Ice Lake node, float64; the
mean of the medians of two runs of five calls each, with the fastest and slowest call in brackets:

| Model | Engine energy + forces (spline) | Training path, energy + forces | Training path, training step | mace-torch, energy + forces | mace-torch, training step |
| --- | --- | --- | --- | --- | --- |
| 16x0e+16x1o, 4450 edges | 1.4 ms (1.41-1.62) | 0.08 s (0.08-0.32) | 0.28 s (0.20-0.49) | 0.05 s (0.05-0.35) | 0.23 s (0.15-0.50) |
| 128x0e+128x1o, 5664 edges | 6.2 ms (5.9-6.7) | 0.67 s (0.62-0.90) | 1.6 s (1.46-1.96) | 0.45 s (0.40-0.75) | 1.3 s (1.17-1.78) |

A training step costs about 1.2 times mace-torch's and 250 times the engine's energy and forces. At 128 channels a
training step raised the process's peak memory by 5.8 GB over its state after loading, against 2.5 GB for
mace-torch's step, because the convolution and the symmetric contraction keep their per-edge and per-atom products
for the double backward.

## On a GPU

Move the module with `net.to("cuda", torch.float32)` (or `torch.float64`) and give `forward` tensors on that device and
of that dtype (the index tensors on the device, any integer type). Nothing else changes: the same pure-torch executor
runs on the CUDA tensors. The gain is limited because the path is built of unfused torch kernels (elementwise
products, `index_add`, gathers). Training step as above on an A100 80 GB (CUDA 12.6, torch 2.7.1), median of five
calls. `tests/backends/cuda/test_cuda_training.py` checks energies, forces, weight gradients and Hessian-vector
products against the CPU float64 module, to 1e-9 in float64 and 3e-3 in float32.

| Model, atoms | Dtype | Training path, training step | mace-torch, training step | Peak GPU memory, ours / mace-torch |
| --- | --- | --- | --- | --- |
| 16 channels, 64 atoms (4450 edges) | fp64 | 77 ms | 78 ms | 0.5 / 0.2 GiB |
| 16 channels, 64 atoms | fp32 | 73 ms | 75 ms | 0.3 / 0.1 GiB |
| 128 channels, 64 atoms (5664 edges) | fp64 | 91 ms | 82 ms | 4.7 / 1.6 GiB |
| 128 channels, 64 atoms | fp32 | 76 ms | 80 ms | 2.4 / 0.8 GiB |
| 128 channels, 256 atoms (22784 edges) | fp64 | 233 ms | 142 ms | 18.7 / 5.9 GiB |
| 128 channels, 256 atoms | fp32 | 147 ms | 110 ms | 9.4 / 3.0 GiB |

A step costs 1.0 to 1.6 times mace-torch's and about three times its memory. The small cases are limited by kernel
launches (the Python calls take longer than the GPU work). The 128-channel, 64-atom step is about 18 times faster than
on 16 CPU threads (1.6 s). A faster step needs native weight-adjoint kernels (design options on #516).

## Limits

- CPU and CUDA only (HIP and Metal are untested): tensors on another device than the weights raise `ValueError`,
  other dtypes than the weights' `TypeError`. `to_program()` writes float64 tensors whatever the dtype trained.
- Polar models (long-range electrostatics) raise `NotImplementedError`; a model with a dispersion correction raises
  `ValueError` (the correction is not part of the program; pass `model.program` to train the MACE part).
- The engines are unchanged: `compute` and the drivers never use this path. `torch_op.energy` uses it only to build a
  derivative graph (`create_graph=True`, Hessians), for a CPU or CUDA float64 `radial="exact"` model without
  dispersion or polar ops (on a CUDA model it runs on that GPU), and only for the derivatives with respect to the positions; first derivatives still come from the engine.
