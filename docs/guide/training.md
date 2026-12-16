# Train weights or compute second derivatives

Use `TrainableProgram` to fine-tune an exported model with an energy or force loss. It evaluates the exact radial networks using PyTorch operations and keeps the gradient graph through the forces. Use the inference engine for routine predictions.

## Fit energies and forces

The following step takes a batch of ASE `structures`, a reference energy per structure (`e_ref`, eV), and one reference force per atom (`f_ref`, eV/Å). Reference arrays must be PyTorch tensors on the same device and in the same dtype as the model.

```python
import torch
import turbomace as tm
from turbomace.neighbors import build_graph
from turbomace.training import TrainableProgram

program = tm.Program.load("model.tmace")
model = tm.load(program)
net = TrainableProgram(program)
opt = torch.optim.Adam(net.parameters(), lr=1e-4)
trainable = tuple(p for p in net.parameters() if p.requires_grad)
g, _, _ = build_graph(structures, model.r_max, model.species_of)
args = [torch.from_numpy(x) for x in
        (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)]

opt.zero_grad(set_to_none=True)
energies, forces = net.energy_forces(*args, g.n_systems)
loss = (energies - e_ref).square().mean() + (forces - f_ref).square().mean()
loss.backward(inputs=trainable)  # gradients for the weights only; see below
opt.step()
net.to_program().save("trained.tmace")
```

Install the `export` extra for this example. Some older e3nn versions need a scoped `torch.serialization.safe_globals([slice])` context when importing `e3nn.o3` under PyTorch's weights-only loading. Apply it only for the installed e3nn package you trust.

`loss.backward(inputs=trainable)` gives every trainable weight the same gradient as `loss.backward()`. This includes `train_e0`, density norms and gradients accumulated over several batches; frozen weights get none either way. The difference is that it skips accumulating a gradient into the positions, which no optimiser uses. On one B200 (MACE-OMAT-0 medium, PyTorch 2.9.1) a full step was 6–8% faster, from ethanol to 135-atom SrTiO₃ in fp32 and fp64, with the same peak memory (#800).

Use plain `loss.backward()`, or add the tensor to `inputs`, when anything other than the weights needs its gradient:
- positions you read gradients from;
- edge `shifts` that carry a strain for a stress loss;
- features produced by a learned model upstream.

The restricted form was not tested with `DistributedDataParallel` hooks or higher-order uses of the loss. It changes nothing in `TrainableProgram` itself. `trainable` is a snapshot: rebuild it whenever you change a weight's `requires_grad`, or a weight unfrozen later gets no gradient.

The example weights the two mean-squared losses equally. Choose weights appropriate to the units and scales of your targets. Reference atomic energies are fixed by default. Enable `train_e0=True` to fit them. Weights can be frozen individually with `requires_grad_(False)`.

## Choose a device and derivative

- CPU and CUDA are tested in float64 and float32. Move `net` and every input to the same device. Floating inputs must match the model dtype.
- For position Hessians from `torch_op.energy`, load a CPU or CUDA fp64 model with `radial="exact"` and request a derivative graph. Higher derivatives use the slower PyTorch implementation.
- For a strain derivative, apply the same differentiable strain to positions and Cartesian edge shifts before calling `net`. The energy gradient with respect to strain is stress times volume.
- This training path excludes polar electrostatics and external dispersion corrections. See the [training API](../reference/modules/training.rst) for parameter names and model restrictions.

## Replay a step as a CUDA graph

On a GPU, a small batch's training step is mostly kernel launches: MACE-OMAT-0 medium takes about 35 ms per step on a B200 for one ethanol molecule or for sixteen. `GraphedStep` records one whole step as a CUDA graph and replays it for each new batch of the same shape. The step covers clearing the gradients, energies and forces with `create_graph=True`, the loss, the backward pass to the parameters and the optimiser step.

```python
import torch
from turbomace.training import TrainableProgram
from turbomace.training_graph import GraphedStep, pad_edges

net = TrainableProgram(program).to("cuda", torch.float32)
lr = torch.tensor(1e-4, device="cuda")  # a tensor, so schedules reach the replayed step
opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=True)

def loss_fn(energy, forces, batch):
    return ((energy - batch["energy"]) ** 2).mean() + ((forces - batch["forces"]) ** 2).mean()

# batches: dicts of CUDA tensors (positions, species, system, sender, receiver, shifts, energy, forces)
n_edges = max(b["sender"].shape[0] for b in batches)
batches = [pad_edges(b, n_edges, r_max) for b in batches]
step = GraphedStep(net, opt, loss_fn, batches[0])
for batch in batches:
    loss = step(batch)  # a CUDA tensor; .item() synchronises
```

- **Speed.** On a B200, replay is 4.9× faster for one ethanol in fp32 (7.2 ms against 35.1 ms), 3.6× for 8 and 2.7× for 16 ([baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-graph-2026-12-16.md)). Recording takes about 60 ms.
- **Fixed shapes.** Every batch must have the recorded shapes, dtypes and number of systems. Features and heads are fixed too, unless every batch carries its own `"inputs"` from `net.prepare_inputs(system, n_systems, features)`; those are copied in per replay, so each batch can use its own heads. `pad_edges` brings batches to one edge count. Its extra edges join atom 0 to itself beyond the cutoff, so they change no energy, force or gradient.
- **Warm-up steps train.** `GraphedStep` runs `warmup` ordinary steps (default 3) on the example batch before recording, as PyTorch's capture needs, so the weights move.
- **Optimiser and loss.** The optimiser must step on the device: create Adam or AdamW with `capturable=True`. The loss function must not synchronise with the host, so no `.item()` and no boolean indexing.
- **Learning rate.** A float learning rate is recorded as a constant, so a later change wouldn't reach the replay. `GraphedStep` raises `ValueError` if one changes. To schedule the rate, pass a device tensor as `lr` and change it in place; PyTorch's schedulers do this for tensor rates.
- **Prepared inputs.** `net.prepare_inputs(system, n_systems, features)` builds the joint-embedding and head inputs on the device once. `net(..., inputs=...)` then makes no host copy. `GraphedStep` uses this for you.

