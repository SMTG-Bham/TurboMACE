# OPES expanded ensembles

A single trajectory can sample a mixture of temperatures, or temperatures and
pressures. Each structure learns its own free-energy offsets. The reference
temperature must match the constant MD target.

```python
from turbomace.md import MD, MultiThermal, OPESExpanded

bias = OPESExpanded(
    MultiThermal(300, temperature_range=(280, 400)),
    pace=50, observation_steps=100, colvar="COLVAR", deltafs="DELTAFS",
)
result = MD(model, timestep=0.5, log_interval=1).run(
    atoms, temperature=300, steps=50000, bias=bias
)
production = result.log[result.log["step"] > 5000]
weights = bias.weights(production, temperature=350)
mean_energy = weights @ production["U"]
```

For explicit targets use `MultiThermal(300, temperatures=[280, 300, 350, 400])`.
A range with `temperature_steps=8` gives eight geometrically spaced temperatures.
Without a count, the two half-widths at half maximum of the relative effective
sample size determine the spacing in inverse temperature, as in PLUMED 2.10.
The default automatic ladder limit is 128 states per structure. Raise
`max_states` for larger grids.

## Pressure sampling

```python
from turbomace.md import Bussi, CRescale, MultiThermalMultiBaric, NPT

grid = MultiThermalMultiBaric(
    temperature=300, pressure=0.1, temperatures=[290, 300, 310],
    pressures=[0.05, 0.1, 0.15],
)
bias = OPESExpanded(grid, pace=20, observation_steps=50)
md = MD(model, ensemble=NPT(Bussi(tau=100), CRescale(pressure=0.1)))
result = md.run(atoms, steps=50000, temperature=300, bias=bias)
production = result.log[result.log["step"] > 1000]
mean_volume = bias.weights(production, 305, pressure=0.08) @ production["Vol"]
```

Pressures are in GPa. The NPT barostat must use the reference pressure.
The grid is a Cartesian product with pressure varying fastest. Alternatively
set `pressure_range=(0.05, 0.15)` with an optional `pressure_steps` for linear
spacing. Automatic sizing uses enthalpy for temperature and volume for pressure.

## Estimator and output

With inverse temperature β and volume Ω, each reduced difference is
`x_i = (β_i − β) U + (β_i p_i − β p) Ω`. Thermal-only sampling omits the
volume term. The bias is `V = −log(mean(exp(β ΔF_i − x_i))) / β`.
The driver uses the full model energy before restraints, including dispersion
and composite contributions. It scales model forces and strain derivatives
by `1 + ∂V/∂U` and adds `Ω ∂V/∂Ω` to the strain diagonal. This reuses the
model evaluation.

Observations are taken every `pace` steps, starting at step `pace`. A single
observation uses step zero. The initial unbiased average of `exp(−x_i)`
counts as one sample. Subsequent updates use the bias evaluated before
the update. The driver ends a chunk at initialization to size the grid.
Production state and updates stay on the device.

* COLVAR follows the MD log interval and contains time (fs), U (eV), optional
  Vol (Å³), and bias (eV). Supply one output path per structure for batches.
* DELTAFS follows PLUMED with PRINT_STRIDE=1. Each row records time, rct
  (the running c(t)), then DeltaF values in eV. Pressure labels use eV/Å³.
  Requested rows are buffered on device until the run finishes.
* `bias.weights("COLVAR", 350)` uses every row and returns normalized
  weights proportional to `exp(β V − x_target)`. Use a sliced MD log to
  discard equilibration. Check effective sample size before trusting averages.

For a continuation, save `bias.state_dict()` with the returned atoms, restore
with `load_state_dict` on an identically configured bias, and supply the
completed step count as `first_step`. Keep timestep, seed and ensemble fixed.
Use hash noise for reproducible stochastic restarts. DELTAFS retains prior rows
when enabled throughout. COLVAR covers the current call, so use a new path
per segment. Exchange and Monte Carlo moves are unsupported.

Reference: Invernizzi, Piaggi and Parrinello, [Phys. Rev. X 10, 041034
(2020)](https://doi.org/10.1103/PhysRevX.10.041034).

## CUDA performance

On NVIDIA Ampere and newer GPUs with Triton, `MultiThermal` can compute the
bias, force derivative and free-energy update in one kernel per step. This
path uses double precision and requires every walker to fill the same number
of states, up to 128, with no DELTAFS output. An explicit temperature list
satisfies the size requirement when it has at most 128 entries. Other
configurations use PyTorch operations. The first run can take longer while
Triton compiles the kernel. Floating-point reductions can round differently
between the two implementations.

To measure overhead, set `TM_EXPANDED_MODEL` to an OFF23-small model and run
`pytest -s tests/md/test_expanded_mace.py` on a CUDA node. The timing test
warms up both cases, then alternates their order over six pairs of 600-step
runs on 1,029 atoms. It reports the ratio of median step times for a
295/300/305 K expansion (pace 10) and unbiased dynamics.

On an A100, the median step took 1.5820 ms without bias and 1.5923 ms
with the three-temperature expansion, an overhead of 0.65%. This result
applies to the fused thermal path and the model and ladder above.
