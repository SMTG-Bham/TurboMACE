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

Install the `export` extra for this example.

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

By default the training path evaluates two operations in a projected order:
- **The symmetric contraction:** the monomials are multiplied by a dense constant map onto the weight basis, then by each atom's weights (#799).
- **The convolution:** each instruction's couplings are packed into a dense table, and the messages are formed by one batched product with the sender's features (#798).

It is the same function as the reference executor's order, which expands every sparse coupling across the channels. On a B200 a MACE-OMAT-0 force-training step is 9–21% faster and peaks 54–57% lower, and on the CPU it is 1.3–2.1× faster. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-conv-2026-12-16.md). With the optimiser step included and a new structure every step, it is 1.1–1.7× faster from 40 to 5,000 atoms of SrTiO₃, and it still fits 8,640 atoms in fp32 where the reference order runs out of memory on a 178 GiB card. See the [changing-structures baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-changing-2026-12-19-b200.md). `TrainableProgram(program, contraction="reference")` keeps the old order.

The example weights the two mean-squared losses equally. Choose weights appropriate to the units and scales of your targets. Reference atomic energies are fixed by default. Enable `train_e0=True` to fit them. Weights can be frozen individually with `requires_grad_(False)`.

### Use less memory: two ordinary passes

A loss on the forces needs the graph through them, which takes most of the memory of a step. `OneShift` estimates the same weight gradient from two ordinary passes instead: one at the positions, and one with the atoms moved by up to 0.01 Å along the force errors.

```python
from turbomace.training import OneShift

def loss_fn(energies, forces):
    return (energies - e_ref).square().mean() + (forces - f_ref).square().mean()

shift = OneShift(net)  # once, before the training loop

opt.zero_grad(set_to_none=True)
loss = shift.backward(loss_fn, *args, g.n_systems)  # in place of energy_forces and loss.backward
opt.step()
```

- **Cost.** On four CPU cores it was 1.0 to 1.4 times as fast as the exact gradient and kept 32–46% less memory for the backward pass (MACE-MP-0b2 small and MACE-MPA-0 medium, eight ethanols and 64 atoms of MgO). It has not been measured on a GPU yet. `turbomace bench training-changing MODEL.tmace --ways projected one-shift` compares the two there.
- **Accuracy.** Each gradient has a random error that averages out over the steps. For MACE-MP-0b2 small with the forces of MACE-MPA-0 medium as references it was 1–6% of the gradient, plus a bias of at most 0.4%. `OneShift(net, step=0.005)` halves the random error.
- **Outliers.** The length of the move follows from the force errors of the earlier batches, so keep one `OneShift` for the whole run. A structure with far larger errors moves by five steps at most, and its force gradient shrinks in proportion. `shift.limited` counts these structures.
- **Stress losses.** `OneShift(net, strain=True)` calls `loss_fn(energies, forces, de_dstrain)`.
- **Precision.** float32 is enough. TF32 matrix products are not, because the method subtracts two nearly equal gradients, so `backward` refuses them.
- **Several GPUs.** Under `DistributedDataParallel`, pass the wrapper: `OneShift(ddp)`.
- **Checkpoints.** Save `shift.state_dict()` with the optimiser's.
- Pass the same estimator as `one_shift=shift` to `GraphedStep` or `GraphedSteps` below to record both passes.

### Compare the gradient estimators on held-out frames

Use the rMD17 split 01 NPZ files for ethanol, malonaldehyde and uracil.
For each optimizer, both estimators start from the same weights and see
the same batches. Each rate starts with a fresh `OneShift`. Its signs use
their own generator, independent of the batch sampler.

```bash
turbomace bench hybrid-muon omat-0-medium.tmace DATA_DIR --device cuda \
    --gradients exact one-shift --arms adam hybrid --json fits.json
```

The default search uses seeds 17, 29 and 51. It chooses the rate and
checkpoint on validation loss and evaluates the selected model on the
test frames once. Compare `adam` with `adam_one_shift` and `hybrid` with
`hybrid_one_shift` by seed. Each `curve` includes the cumulative number
of limited systems for the estimator. Use `--seeds 17 --rates 3e-5
--checkpoints 1 4 --molecules ethanol` for a short check.
[The three-seed CPU example](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/one-shift-cpu-2026-12-27.md)
shows how to interpret a reduced update budget.

Use `turbomace bench training-changing --paired omat-0-medium.tmace --plan-only`
to inspect the padded input sizes on CPU. Omit `--plan-only` on an exclusive
CUDA device for matched timing, allocator peaks and replay checks. Each
force-only timing case has one shape and includes the optimizer step.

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
- The loss is in eV², like the energy MSE it replaces, so weigh it against the force MSE (eV²/Å²) as you would that one. The example weights them equally.
- After training, fit the offset on the training residuals only, `offset = (e_ref_train - e_train).mean()`, and add it to the model's energies before comparing them with validation or test references. Calibrate any baseline you compare with the same way.
- With gradient accumulation or `DistributedDataParallel`, compute the loss per batch (or per rank) and average as usual: each batch's estimate is unbiased, so their mean is too. Do not pool the residuals of different batches into one centring.
- With a weighted sampler (structures drawn with replacement with probabilities `p_i`), pass `weights=1 / p` for the batch instead of `population`. Without them the loss fits the sampler-weighted variance, not the training set's. The weighted loss stays exactly invariant to the offset on every batch; its bias is of order `1/b`, so prefer batches of more than a few structures.
- This is for one composition. Across compositions a single offset is not the only freedom: fit reference atomic energies (`train_e0=True`) instead.
- #805 reports, for single-molecule fine-tuning of MACE-OMAT-0 medium, lower validation errors after 80 updates with the centred loss than after 160 with the total-energy loss in 17 of 18 matched cases. This repository's `turbomace bench centred-energy` reproduces that comparison's second subset on a B200 ([baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/centred-energy-2026-12-16.md)). For mixed compositions, calibrate with `CompositionOffsets` below.

### Calibrate per-element offsets on the training set

`CompositionOffsets` fits per-element energy offsets to the training residuals alone, by least squares in the composition directions the training set identifies. With one composition it is the mean offset above. With mixed compositions it fits as many directions as the rank of the training composition matrix and leaves the rest at zero. Applying it to a composition outside that span raises `ValueError`, because the training data do not determine that offset.

```python
from turbomace.training import CompositionOffsets, composition_counts

counts = composition_counts(species, system, n_train, n_elements)  # (M, Z), from the training graph
fit = CompositionOffsets(counts, e_ref_train - e_train)            # float64 residuals, training structures only
e_test_calibrated = e_test + fit(composition_counts(species_test, system_test, n_test, n_elements))
```

Per-element offsets cancel in every energy difference that conserves atoms, such as formation and reaction energies and differences between structures of one composition, so the calibration changes none of them. `fit.rank` and `fit.rms` report the identified directions and the training residual left.

### Train only the elements in your data

A foundation model carries weights for every element it knows: 89 for MACE-OMAT-0, most of them in per-element tables. Fine-tuning data usually has a few elements, and the rows of the others get no gradient. Pass the data's elements to keep only their rows as parameters:

```python
elements = sorted({int(z) for atoms in training_set for z in atoms.numbers})  # every shard, chosen once
net = TrainableProgram(program, elements=elements)
...
net.to_program().save("trained.tmace")  # the full model: the other elements' rows unchanged, bit for bit
```

- **What changes:** the per-element weights (embedding, element-dependent linears and symmetric-contraction weights, pair embeddings and, with `train_e0=True`, `e0`) hold only the selected rows. Everything shared by all elements stays whole. For MACE-OMAT-0 medium and three elements, trainable parameters fall from 9.06 M to 0.75 M, and gradients and Adam's state fall by the same factor. The module's cached copies of the weights fall from 104 to 9 MiB in fp32. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-compact-2026-12-15.md).
- **Same training:** energies, forces, gradients and the exported program equal those of the full module trained the same way. A selected element missing from some batches keeps its optimiser state, as in the full module. Step time is unchanged on a B200 and on the CPU, so this saves memory, not time.
- **Choose the set once,** from all the training data, before building the optimiser. A graph with any other element is refused with an error rather than evaluated with frozen rows. The selection (`net.element_rows`) is part of `state_dict()`, and loading a state trained on other elements is refused.
- The exported program is the complete model: inference on any element works as before, with the untouched rows exactly the original ones.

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

For a small set, `leave_one_out=True` estimates the errors on each structure when
it is omitted. All the fits still use the whole set. This example scores the
energy and force components with equal weights and keeps a penalty floor of
`1e-4` for stability in dynamics.

```python
import numpy as np

fits = ridge_path(train, train_energies, train_forces,
                  lambdas=[10.0 ** k for k in range(-4, 2)], leave_one_out=True)
best = min(fits, key=lambda fit: np.mean(fit.loo_energy**2) + np.mean(fit.loo_forces**2))
print(best.lam, np.mean(abs(best.loo_energy)), np.mean(abs(best.loo_forces)))
```

The residuals are reference minus prediction in input order. `loo_stress` contains the six
Voigt components per structure when fitting stresses. Leaving one frame out of a correlated
trajectory can be too optimistic. Pass `groups=block_ids`, one label per structure, to omit
all frames with the same label together. Check the chosen model on an independent test set.

The calculation reuses the singular vectors. For each penalty and group, it solves a system
no larger than the smaller of the group's row count and the number of weights plus independent
offsets. Row weights keep their full-data normalisation. If a group contains the only example of
an element or a composition direction, its energy offset cannot be predicted and the call raises
`ValueError`. The streaming accumulator discards the individual rows needed for this calculation.

- **Stress.** `readout_features(..., stress=True)` also caches stresses and their derivatives, for `ridge_path(..., stresses=...)`.
- **Datasets that don't fit in memory.** `ridge_path` holds every structure's features at once, and the force derivatives alone take 3 × atoms × weights numbers. `RidgeAccumulator` folds them in block by block instead: each `add` keeps a QR factor of the rows so far, about (elements + weights)² numbers whatever the dataset size, so a block's features can be dropped once added. `path` then gives the same fits as `ridge_path` on all the rows, with the energy, force and stress weights chosen when solving. An accumulator of validation structures scores any fit exactly with `errors(fit)`, also without keeping their features:

  ```python
  from turbomace.readout_fit import RidgeAccumulator

  train, valid = RidgeAccumulator(), RidgeAccumulator()
  for chunk, energies, forces in train_chunks:  # forces: the chunk's atoms, concatenated
      train.add(readout_features(program, chunk, device="cuda"), energies, forces)
  for chunk, energies, forces in valid_chunks:
      valid.add(readout_features(program, chunk, device="cuda"), energies, forces)
  fits = train.path(lambdas=[10.0 ** k for k in range(-10, 2)])
  before = valid.errors()  # original model
  calibrated = valid.errors(train.fit_offsets())  # training offsets alone
  scores = valid.path_errors(fits)
  best = fits[(scores["energy"] ** 2 + scores["forces"] ** 2).argmin()]
  fitted = apply_fit(program, best, train)
  ```

  The accumulator remembers the readouts' names and shapes for `apply_fit`.
  You can release every feature block as soon as you add it.
  `path_errors` returns the validation RMSE for each penalty in input order.
  An entry of `None` in the list of fits scores the original model.
  When energy zeros differ between datasets, compare with `calibrated` too.
  This control uses only the training compositions and energy residuals.
  It keeps the original readout weights, forces and stresses. Use
  `train.fit_offsets(rcond=...)` with the same rank cutoff as `train.path`.
  For a single formula only its combination of element offsets is determined.
  The control uses the minimum-norm solution and exposes the remaining
  directions through `null_directions`. See the [small periodic comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/materials-offsets-2026-12-29.md).
- **Readouts are found from the data flow.** `readout_weights(program)` lists the weights of the `linear` maps whose output only the energy sum reads; it excludes any map feeding an activation, another layer or a shared path. A multi-head program takes `head=`, and the fit changes only that head's readouts and offsets.
- **Objective.** The fit minimises energy and force-component mean-squared errors, each divided by its own count, plus `lambda |d|^2`. It also fits one unpenalised energy offset per element. Only the combinations of offsets that the training compositions determine are fitted: a single stoichiometry fixes only their composition-weighted sum. `fit.null_directions` lists the undetermined directions. `apply_fit` writes the minimum-norm offsets into `e0`.
- **Exactness.** Predictions from the cached features equal the exported program on the engine to rounding (2e-12 eV in fp64).
- **Results.** On rMD17 ethanol, malonaldehyde and uracil (64 frames to fit, 32 to validate), MACE-OMAT-0 medium's test errors fall from 48–67 meV and 262–314 meV/Å with an offset only to 11–22 meV and 50–66 meV/Å. That beats Adam on the same weights (21–29 meV, 66–79 meV/Å).
- **Cost.** Features dominate the cost, and each solve takes milliseconds.
  - One backward pass gives every structure's `dE/dw` in a batch.
  - The force derivatives need one more pass per readout weight, or one per atom coordinate seeded in every structure at once. `orientation="auto"` takes the one with fewer passes.
  - Try `readout_features(..., seed_block=4)` to differentiate four directions together. The final block can be shorter. Mixed-size structures contribute only at local coordinates they contain, and each structure keeps its own six stress components. Larger blocks require more intermediate storage. Time them on your model and device before changing the default of one.
  - For repeated shapes, `orientation="timed"` samples both directions once per layout (numbers of atoms per structure and total edges) in the call. It measures preparation and the first block, then times three more blocks and uses the median to estimate the rest. The direction predicted by `"auto"` runs last. If it wins, the same sweep finishes the missing rows of that batch. The first probe is released before the second starts. Inspect `features.sweep_timings` for costs in seconds and the `reused` flag. The timings are included in `features.seconds`. The plan stores no tensors and no graph crosses a batch boundary.
  - With CUDA, `capture=True` records the derivative block for the current batch. It keeps that batch's forward tensors alive through the last replay, copies each result out before reusing the buffer and releases the recording after transferring the features to the host. The timing estimate includes recording and warm-up. Use `features.record_seconds` for recording time outside the probes. A reused recording is counted only in the probe. Compare against eager evaluation first.
  - For the rMD17 molecules (192 frames) this takes 1.3–2.1 s per molecule on a B200 and 33 s on 10 CPU threads. Sweeping the 144 weights instead would take 6 s and 6 minutes.
  - **Memory.** The force derivatives keep the derivative graph of each batch until its last pass. The peak is 3.5–3.8× that of `forces=False` with the weight sweep, and 4.5–5.0× with the coordinate sweep: about 230 MiB per 9-atom molecule in fp64 and 115 MiB in fp32. Lower `batch_size` if it does not fit.
  - See the baselines [readout-ridge](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-ridge-2026-12-15.md), [readout-sweeps](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-sweeps-2026-12-15.md) and [its memory](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-sweeps-memory-2026-12-19-rtx4080.md).
- **Limits.** Small penalties give large weight changes: |d| ≈ 460 for ethanol, against weights of order 1. Validation alone picks such fits (λ = 1e-10 to 1e-7 on rMD17), and in 1000 K NVT they broke bonds the base model keeps in 3 of 10 molecules (ethanol, uracil, azobenzene). With a floor of λ = 1e-4, no fit broke a bond the base model keeps, at 1–16 meV more test energy error. Use a floor, or check force stability in hot dynamics, before running dynamics with the result; see the [16 December](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-stability-2026-12-16-b200.md) and [19 December](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/readout-stability-2026-12-19-b200.md) stability baselines. Full fine-tuning reaches lower errors; this is a fast baseline or a starting point.

## Compare fits on periodic systems

Use `turbomace bench materials-transfer MODEL.tmace CASE --loo --json result.json`
to compare readout ridge, Adam with several energy losses and matrix optimizers.
The [input format and protocol](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md)
use separate ASE extended XYZ splits. Fit the reference energies on training
data and choose the checkpoint on validation errors. Set `--targets` for
energy per atom (meV), force components (meV/Å) and stress components (GPa)
before running. The report charges each method for preparing its own fit,
including ridge feature generation, and records the first time all three
validation errors meet their targets.

In the [small Ni/Cu and Si/Ge comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/materials-transfer-cpu-2026-12-26.md),
ridge reached the three targets on both tasks. Its fitted forces changed
by 65–68 meV/Å on unrelated structures. Include geometries outside the fit
in `retention.xyz` to check this effect before running dynamics.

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
- **Compact models and other roles.** `elements` uses atomic numbers, including after `TrainableProgram(..., elements=...)` has selected compact rows. To include the radial networks, pass `muon_roles=("channel", "element_channel", "radial")`. Scalars and vectors stay with Adam. Set `max_matrix_dim=512` to leave matrices larger than 512 along either dimension with Adam too.
- **The step.** `ChannelMuon` keeps one momentum per matrix and batches equal shapes through five Newton–Schulz iterations. It scales the step by `0.2 √max(m, n)` to match Adam's update size.
  - To set the RMS explicitly for each matrix, pass `normalize_rms=True`. Nonzero updates above the norm floor have RMS `lr * scale`.
  - A matrix with a non-finite gradient is skipped, and its momentum is kept.
  - Frozen weights (`requires_grad=False`) are left out.
  - `state_dict()` and `load_state_dict()` resume exactly.
- **Results.** On #806's held-out rMD17 fine-tuning, the hybrid lowered the median test errors against Adam on every weight. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/hybrid-muon-2026-12-15.md) (`turbomace bench hybrid-muon`). It is an option, not the default: three seeds on short, correlated trajectories are weak evidence.

### Try SOAP on the channel matrices

```python
opt = hybrid_optimizer(net, matrix_optimizer="soap", lr=3e-5, adam_lr=1e-4,
                       frequency=10, max_matrix_dim=512)
```

This variant of [SOAP](https://arxiv.org/abs/2409.11321) applies Adam in
the eigenbases of exponentially averaged left and right gradient products.
Each element matrix has its own pair of bases. On the first update and
every `frequency` valid updates after that, a full eigensolve updates
the bases. The first moment stays in the original coordinates. The
second moment is diagonal in the moving basis. On refresh, squared
overlaps of the axes carry that diagonal into the new basis. This
approximates the covariance by dropping off-diagonal entries.

Use float32 or float64 and tune the rate independently. Eigensolves
require eager execution and can be expensive. Compare elapsed time and
memory as well as steps. A nonfinite matrix skips its update and keeps
its previous moments, bases and count. Save the optimizer state along
with the model when resuming. Repeated eigenvalues can give different
axes if they are recomputed from scratch.

## Choose a device and derivative

- CPU and CUDA are tested in float64 and float32. Move `net` and every input to the same device. Floating inputs must match the model dtype.
- For position Hessians from `torch_op.energy`, load a CPU or CUDA fp64 model with `radial="exact"` and request a derivative graph. Higher derivatives use the slower PyTorch implementation.
- For a strain derivative, apply the same differentiable strain to positions and Cartesian edge shifts before calling `net`. The energy gradient with respect to strain is stress times volume. `net.energy_forces_strain(...)` does this for you: it returns energies, forces and each system's strain derivative `de_dstrain` (`(n_systems, 3, 3)`, eV), all differentiable. Stress in ASE's sign is `de_dstrain / volume`.
- This training path excludes polar electrostatics and external dispersion corrections. See the [training API](../reference/modules/training.rst) for parameter names and model restrictions.

## Replay a step as a CUDA graph

On a GPU, a small batch's training step is mostly kernel launches: MACE-OMAT-0 medium takes about 35 ms per step on a B200 for one ethanol molecule or for sixteen. `GraphedStep` records one whole step as a CUDA graph and replays it for each new batch of the same shape. The default step covers clearing the gradients, energies and forces with `create_graph=True`, the loss, the backward pass to the parameters and the optimiser step.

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
- **Fixed shapes.** Every batch must have the recorded shapes, dtypes and number of systems. Features and heads are fixed too, unless every batch carries its own `"inputs"` from `net.prepare_inputs(system, n_systems, features)`; those are copied in per replay, so each batch can use its own heads. Fixed per-system values (heads, per-system features such as total charge and spin) belong to the system index: each batch's atoms take their own system's rows inside the step, however the atoms are split between systems. Per-atom features stay with the example's atoms, row for row. A batch carrying `"inputs"` when the step was recorded with `features` is refused, since they would not be read. `pad_edges` brings batches to one edge count. Its extra edges join atom 0 to itself beyond the cutoff, so they change no energy, force or gradient.
- **Record both passes of OneShift.** Use `one_shift=OneShift(net)` to estimate the gradient on replay. Match `strain=True` on both objects for stress losses. Use one estimator per net across all recorded shapes. The scale and outlier count stay at fixed addresses. A new estimator gets its first scale from the first example even with `train_warmup=False`. With that setting warm-up restores the scale, count and random stream. A skipped nonfinite step restores the estimator but consumes its random signs. Capture with the default CUDA generator, or supply a generator on the same device if PyTorch supports registering it with the graph. Load the estimator state and random stream before recording a resumed run. TF32 remains unsupported.
- **Warm-up steps train by default.** `GraphedStep` runs `warmup` ordinary steps (default 3) on the example batch before recording, as PyTorch's capture needs, so the weights move. With `train_warmup=False` it puts the weights and the optimiser state back afterwards, so recording trains nothing. State the optimiser first creates during the warm-up goes back to zeros, Adam's and AdamW's initial state. For another optimiser, take one ordinary step first.
- **Optimiser and loss.** The optimiser must step on the device: create Adam or AdamW with `capturable=True`. The loss function must not synchronise with the host, so no `.item()` and no boolean indexing.
- **Learning rate.** A float learning rate is recorded as a constant, so a later change wouldn't reach the replay. `GraphedStep` raises `ValueError` if one changes. To schedule the rate, pass a device tensor as `lr` and change it in place; PyTorch's schedulers do this for tensor rates.
- **Prepared inputs.** `net.prepare_inputs(system, n_systems, features)` builds the joint-embedding and head inputs on the device once. `net(..., inputs=...)` then makes no host copy. `GraphedStep` uses this for you.
- **Batch entries.** A label the recording didn't read, a missing label, or a non-tensor entry (a loss weight, say) other than the recorded value raises `ValueError`, rather than the replay training on the recorded values. Make a value a tensor to vary it per batch.
- **What the recording holds.** The graph holds the weights' and the optimiser state's storage, the trainable set and the optimiser's options. If any of these change, the next call raises `ValueError` instead of training the old ones. That covers `net.to()`, a replaced parameter or `.data`, `requires_grad_`, `optimizer.load_state_dict`, `add_param_group`, and changed `betas` or weight decay. Make a new `GraphedStep` after such a change. A plain `net.load_state_dict` copies into the existing weights, and the recording stays valid. Keys a scheduler adds to the parameter groups, such as `initial_lr`, are ignored. With the batch checks, this adds about 30 µs of host time per call: 27 µs before, 60 µs now, on MACE-OFF23 small on an RTX 4080 SUPER. Measured wall time per step stayed within noise, 2.6 ms for one ethanol.
- **Training some elements.** A module made with `elements=` records like any other. A recorded step cannot raise, so a batch holding another element gets NaN energies for those systems, and the loss is NaN; with `skip_nonfinite=True` the step is skipped. The example batch is checked when the step is made.
- **Resume from a checkpoint.** Save `net.state_dict()` and `opt.state_dict()`. To resume, load both into a new module and optimiser, then make the `GraphedStep` with `train_warmup=False`. The resumed steps then train as an eager run resumed from the same file. They aren't bit for bit the unbroken run when torch's default dtype is float64, because PyTorch's `load_state_dict` stores a capturable Adam's step count as float32.
- **Several shapes.** Make one `GraphedStep` per batch shape on the same module and optimiser, with `train_warmup=False` so that making each one trains nothing. They train the same weights and Adam state, and alternating them matches the eager run step for step. Each recording keeps its own memory pool.
- **Stress losses.** With `GraphedStep(..., strain=True)` the loss is called as `loss_fn(energy, forces, batch, de_dstrain)`, with the strain derivatives of `energy_forces_strain`. Put the volumes in the batch to turn them into stresses. The replay matches eager steps on `energy_forces_strain`, with shifts and edges changing between batches.
- **Many shapes: `GraphedSteps`.** It keeps one recording per shape for you, in a bounded cache:

  ```python
  from turbomace.training_graph import GraphedSteps

  steps = GraphedSteps(net, opt, loss_fn, r_max=model.r_max, edge_bucket=256, max_graphs=16)
  for batch in batches:         # any atom and edge counts
      loss = steps(batch)
  steps.stats                   # calls, hits, recordings, evictions, record_seconds, pool_bytes, padded_edges
  ```

  - Each batch's edges are padded with `pad_edges` up to the next multiple of `edge_bucket`. Counts on opposite sides of a bucket boundary use separate recordings. Atom counts stay exact.
  - Call `steps.plan(host_batches)` to predict cache activity from an empty cache before training. Use the same shapes, labels and order you intend to train on. The difference between `recordings` and `unique_shapes` counts extra recordings after evictions. Compare it with `padded_edges` when sizing buckets. This also works on CPU with `GraphedSteps(None, None, None, r_max=model.r_max)`.
  - A new shape is recorded with `train_warmup=False`, then replayed, so every call is exactly one training step on its batch. When `max_graphs` recordings are held, the least recently used one is dropped.
  - **Memory.** By default all recordings share one memory pool (`share_pool=True`), so they hold about one recording's working memory between them. Each recording's own pool is about 1.2 GB for eight molecules of about 150 atoms on MACE-OMAT-0 medium. The returned loss, and the outputs of `steps.last`, are then valid only until the next call, whatever its shape. Read or copy them first; device work queued before the next call, such as `total += loss`, is safe.
  - **Cache size.** Give `max_graphs` room for every shape that recurs. If shapes keep getting evicted and recorded again, training runs slower than eager steps: up to 3× slower in the benchmark below.
  - Batches of one shape must have one number of systems. Each batch must therefore carry a per-system tensor, such as the reference energies, or you pass `n_systems=lambda batch: ...`.
  - A recording costs about as much as a few eager steps (the warm-up plus the capture). It pays off when shapes repeat: a hit rate well above 50%. `turbomace bench training-graph-buckets` measures whole epochs; see the [19 December baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/training-graph-buckets-2026-12-19-b200.md).
- **Validation between replays.** Eager evaluations of `net` between calls, with or without gradients of the positions or under `torch.inference_mode()`, leave the recording alone.
- **Gradient accumulation.** With `accumulate=k`, `example` and each call take a sequence of `k` batches. Each batch's `loss / k` is back-propagated into the same gradients, and the optimiser steps once, all in one graph. The returned loss is the mean. `step.energy` and `step.forces` are then tuples, one entry per batch.
- **Skip non-finite steps.** With `skip_nonfinite=True`, a step whose loss or any gradient is not finite leaves the weights and the optimiser state as they were, step count included. The decision is made on the device, without a host synchronisation. `step.skipped` says whether the last call was skipped, and `step.skips` counts the skips. This keeps a second copy of the weights and the optimiser state, and adds a copy and a select per tensor to each step.

