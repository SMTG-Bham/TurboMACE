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

## Muon on the channel matrices

`turbomace.optim.hybrid_optimizer` puts an orthogonalised-momentum (Muon) step on the hidden channel matrices and Adam on every other weight:

```python
from turbomace.optim import hybrid_optimizer, parameter_roles

opt = hybrid_optimizer(net, lr=1e-4, elements=[1, 6, 8], adam_kwargs=dict(fused=True))  # the data's elements
for batch in batches:
    opt.zero_grad()
    loss(net, batch).backward()
    opt.step()
```

- **Roles.** `parameter_roles(net)` sorts the weights from the program's data flow:
  - `"channel"`: the hidden `linear` maps, one matrix each, acting on channel space with the same map on every magnetic component;
  - `"element_channel"`: the `elem_linear` maps, one matrix per element;
  - `"readout"`: the maps that reach the energy only through linear maps and activations;
  - `"embedding"`, `"radial"`, `"contraction"`: the remaining weights.

  For MACE-OMAT-0 medium, Muon takes 25 tensors (35 matrices for H, C and O) and Adam the other 17. `elements` limits the element maps' Muon updates to the data's rows.
- **The step.** `ChannelMuon` keeps one momentum per matrix and batches equal shapes through five Newton–Schulz iterations. It scales the step by `0.2 √max(m, n)` to match Adam's update size.
  - A matrix with a non-finite gradient is skipped, and its momentum is kept.
  - Frozen weights (`requires_grad=False`) are left out.
  - `state_dict()` and `load_state_dict()` resume exactly.
- **Results.** On #806's held-out rMD17 fine-tuning, the hybrid lowered the median test errors against Adam on every weight. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/hybrid-muon-2026-12-15.md) (`turbomace bench hybrid-muon`). It is an option, not the default: three seeds on short, correlated trajectories are weak evidence.

## Choose a device and derivative

- CPU and CUDA are tested in float64 and float32. Move `net` and every input to the same device. Floating inputs must match the model dtype.
- For position Hessians from `torch_op.energy`, load a CPU or CUDA fp64 model with `radial="exact"` and request a derivative graph. Higher derivatives use the slower PyTorch implementation.
- For a strain derivative, apply the same differentiable strain to positions and Cartesian edge shifts before calling `net`. The energy gradient with respect to strain is stress times volume.
- This training path excludes polar electrostatics and external dispersion corrections. See the [training API](../reference/modules/training.rst) for parameter names and model restrictions.
