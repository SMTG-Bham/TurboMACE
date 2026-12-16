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

The restricted form also works with `DistributedDataParallel` and with higher-order uses of the weight gradient: `loss.backward(inputs=trainable, create_graph=True)` followed by a second derivative (a gradient penalty, for example) gives the same result as the unrestricted call. It changes nothing in `TrainableProgram` itself. `trainable` is a snapshot: rebuild it whenever you change a weight's `requires_grad`, or a weight unfrozen later gets no gradient.

Under `DistributedDataParallel`, take the energies through the wrapper and the forces with `torch.autograd.grad`:

```python
ddp = torch.nn.parallel.DistributedDataParallel(net)
positions = args[0].requires_grad_(True)
energies = ddp(positions, *args[1:], g.n_systems)
forces = -torch.autograd.grad(energies.sum(), positions, create_graph=True)[0]
loss = (energies - e_ref).square().mean() + (forces - f_ref).square().mean()
loss.backward(inputs=trainable)  # the gradients are averaged over the ranks as with loss.backward()
```

Do not call `net.energy_forces` (or `net(...)`) on the wrapped module: that skips the wrapper's forward, and the ranks' gradients are then not averaged, with no error, whichever backward you use.

The example weights the two mean-squared losses equally. Choose weights appropriate to the units and scales of your targets. Reference atomic energies are fixed by default. Enable `train_e0=True` to fit them. Weights can be frozen individually with `requires_grad_(False)`.

### One composition: leave the energy offset free

When every training structure has the same composition (fine-tuning on one molecule's conformers, for example), and the references come from another electronic-structure method than the model's training data, the model's energies are typically off by a near-constant offset. The total-energy MSE above then spends its early updates on that offset. `centred_energy_mse` removes it: it is the residuals' variance (the energy MSE at the best constant offset), estimated without bias from a batch drawn uniformly from the `M` training structures:

```python
from turbomace.training import centred_energy_mse

e_shift = float(e_ref_train.mean())        # training references only, in float64
e_ref = (e_ref - e_shift).to(net_dtype)    # then cast: large absolute energies lose digits in float32
loss = centred_energy_mse(energies, e_ref, population=M, species=args[1], system=args[2]) \
    + (forces - f_ref).square().mean()
```

- Each batch needs at least two distinct structures; one structure has no energy information left once the offset is free, and the function refuses it rather than fitting forces alone. `species` and `system` are optional; given, they check that the batch has one composition.
- After training, fit the offset on the training residuals only, `offset = (e_ref_train - e_train).mean()`, and add it to the model's energies before comparing them with validation or test references. Calibrate any baseline you compare with the same way.
- With gradient accumulation or `DistributedDataParallel`, compute the loss per batch (or per rank) and average as usual: each batch's estimate is unbiased, so their mean is too. Do not pool the residuals of different batches into one centring.
- This is for one composition. Across compositions a single offset is not the only freedom: fit reference atomic energies (`train_e0=True`) instead.
- #805 reports, for single-molecule fine-tuning of MACE-OMAT-0 medium, lower validation errors after 80 updates with the centred loss than after 160 with the total-energy loss in 17 of 18 matched cases. Unequal sampling probabilities and mixed compositions are not covered by the function.

### Train only the elements in your data

A foundation model carries weights for every element it knows: 89 for MACE-OMAT-0, most of them in per-element tables. Fine-tuning data usually has a few elements, and the rows of the others get no gradient. Pass the data's elements to keep only their rows as parameters:

```python
elements = sorted({int(z) for atoms in training_set for z in atoms.numbers})  # every shard, chosen once
net = TrainableProgram(program, elements=elements)
...
net.to_program().save("trained.tmace")  # the full model: the other elements' rows unchanged, bit for bit
```

- **What changes:** the per-element weights (embedding, element-dependent linears and symmetric-contraction weights, pair embeddings and, with `train_e0=True`, `e0`) hold only the selected rows. Everything shared by all elements stays whole. For MACE-OMAT-0 medium and three elements, trainable parameters fall from 9.06 M to 0.75 M, and gradients and Adam's state fall by the same factor. The module's cached copies of the weights fall from 104 to 9 MiB in fp32. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-compact-2026-12-15.md) (`turbomace bench training-compact`).
- **Same training:** energies, forces, gradients and the exported program equal those of the full module trained the same way. A selected element missing from some batches keeps its optimiser state, as in the full module. Step time is unchanged on a B200 and on the CPU, so this saves memory, not time.
- **Choose the set once,** from all the training data, before building the optimiser. A graph with any other element is refused with an error rather than evaluated with frozen rows. The selection (`net.element_rows`) is part of `state_dict()`, and loading a state trained on other elements is refused.
- The exported program is the complete model: inference on any element works as before, with the untouched rows exactly the original ones.

## Choose a device and derivative

- CPU and CUDA are tested in float64 and float32. Move `net` and every input to the same device. Floating inputs must match the model dtype.
- For position Hessians from `torch_op.energy`, load a CPU or CUDA fp64 model with `radial="exact"` and request a derivative graph. Higher derivatives use the slower PyTorch implementation.
- For a strain derivative, apply the same differentiable strain to positions and Cartesian edge shifts before calling `net`. The energy gradient with respect to strain is stress times volume.
- This training path excludes polar electrostatics and external dispersion corrections. See the [training API](../reference/modules/training.rst) for parameter names and model restrictions.
