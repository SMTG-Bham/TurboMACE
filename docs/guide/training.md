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

## Fit the readouts in one solve

With every other weight fixed, the energy is affine in the final linear readouts: for MACE, the first layer's scalar readout and the last linear map of the non-linear one (144 weights in MACE-OMAT-0 medium). `turbomace.readout_fit` evaluates the energies, forces and their exact derivatives with respect to those weights once. It then solves a ridge regression for every penalty from one SVD and writes the result into a copy of the program:

```python
from turbomace.readout_fit import apply_fit, readout_features, ridge_path

train = readout_features(program, train_structures, device="cuda")  # E, F, dE/dw, dF/dw
valid = readout_features(program, valid_structures, device="cuda")
fits = ridge_path(train, train_energies, train_forces, lambdas=[10.0 ** k for k in range(-10, 2)])
best = min(fits, key=lambda fit: score(fit.predict(valid)))  # your validation criterion
apply_fit(program, best, train).save("refit.tmace")
```

- **Stress.** `readout_features(..., stress=True)` also caches stresses and their derivatives, for `ridge_path(..., stresses=...)`.
- **Readouts are found from the data flow.** `readout_weights(program)` lists the weights of the `linear` maps whose output only the energy sum reads; it excludes any map feeding an activation, another layer or a shared path. A multi-head program takes `head=`, and the fit changes only that head's readouts and offsets.
- **Objective.** The fit minimises energy and force-component mean-squared errors, each divided by its own count, plus `lambda |d|^2`. It also fits one unpenalised energy offset per element. Only the combinations of offsets that the training compositions determine are fitted: a single stoichiometry fixes only their composition-weighted sum. `fit.null_directions` lists the undetermined directions. `apply_fit` writes the minimum-norm offsets into `e0`.
- **Exactness.** Predictions from the cached features equal the exported program on the engine to rounding (2e-12 eV in fp64).
- **Results.** On rMD17 ethanol, malonaldehyde and uracil (64 frames to fit, 32 to validate), MACE-OMAT-0 medium's test errors fall from 48–67 meV and 262–314 meV/Å with an offset only to 11–22 meV and 50–66 meV/Å. That beats Adam on the same weights (21–29 meV, 66–79 meV/Å).
- **Cost.** Features dominate the cost, and each solve takes milliseconds.
  - One backward pass gives every structure's `dE/dw` in a batch.
  - The force derivatives need one more pass per readout weight, or one per atom coordinate seeded in every structure at once. `orientation="auto"` takes the one with fewer passes.
  - For the rMD17 molecules (192 frames) this takes 1.3–2.1 s per molecule on a B200 and 33 s on 10 CPU threads. Sweeping the 144 weights instead would take 6 s and 6 minutes.
  - See the baselines [readout-ridge](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-ridge-2026-12-15.md) and [readout-sweeps](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-sweeps-2026-12-15.md).
- **Limits.** Small penalties give large weight changes: |d| ≈ 460 for ethanol, against weights of order 1. Check force stability and out-of-distribution geometries before running dynamics with the result. Full fine-tuning reaches lower errors; this is a fast baseline or a starting point.

## Choose a device and derivative

- CPU and CUDA are tested in float64 and float32. Move `net` and every input to the same device. Floating inputs must match the model dtype.
- For position Hessians from `torch_op.energy`, load a CPU or CUDA fp64 model with `radial="exact"` and request a derivative graph. Higher derivatives use the slower PyTorch implementation.
- For a strain derivative, apply the same differentiable strain to positions and Cartesian edge shifts before calling `net`. The energy gradient with respect to strain is stress times volume.
- This training path excludes polar electrostatics and external dispersion corrections. See the [training API](../reference/modules/training.rst) for parameter names and model restrictions.
