# Troubleshooting

## Can I use fp32 on the CPU?

Yes: `load(..., device="cpu", precision="fp32")` runs float32 features and activations with `sgemm`, while geometry, spline tables and outputs remain float64. It is about 1.9 times faster than fp64 and agrees with fp64 to about 1e-7 eV/atom in energy and 4e-6 eV/Å in forces on MACE-OMAT-0 medium. An installation from before CPU fp32 was added raises `ValueError` for this combination.

## I see a `TurboMACEWarning`

The engine used a slower fallback and tells you once per model: the exact radial MLP because the spline tables exceed the memory budget, generic CUDA kernels because NVRTC specialisation was not possible, generic Metal kernels because a symmetric contraction is too large for the model-specialised ones (or shader compilation failed), or a lower CPU instruction-set module than the one you forced with `TM_ISA`. Results are still correct. See {doc}`workflow/configuration` for the cases and how to turn the warning into an error.

## Why is the radial network a spline?

Evaluating the radial MLP per edge is a large part of the cost, so TurboMACE tabulates it at load time. The default `spline_tol=1e-7` keeps the error far below the model's own accuracy (about 1e-8 eV/atom on MACE-MP-medium). The exact MLP (`radial="exact"`, CPU only) is the validation reference. CUDA supports only the spline mode.

## Why does the first call take longer?

On CUDA the first call on a model compiles specialised NVRTC kernels, which costs about one to three seconds, and a single first call in a process can stall a further 10 ms or so. Warm up with a few calls before timing. On Metal the first call compiles the shaders (about a second). On any backend the first call also prepares the engine and spline tables.

## How do I disable the NVRTC kernels?

Set `TM_JIT=0`. The generic CUDA kernels are used instead. This is useful for debugging; it is slower. The engine also falls back to them automatically if NVRTC compilation fails or the model is too large for the specialised kernels.

## How often is the neighbour list rebuilt in an NPT or cell-relaxation run?

Only when a pair could have entered the cutoff: `TorchSimModel` and `TurboMACECalculator` reuse the list while `2u + eps (r_max + skin) < skin`, with `u` the displacement relative to the affinely deformed reference positions and `eps` the strain since the last build (see {doc}`workflow/torchsim`). Slow barostat or cell-filter steps use up the skin much more slowly than atomic motion does. With `skin=0` the list is rebuilt on every call, and it is also rebuilt when the periodic flags, the atomic numbers or the number of atoms change. If you see a rebuild on every step, the skin is too small for the motion per step (try a larger `skin`), or the cell is singular in a periodic direction.

## Should I relax structures with `turbomace.relax` or through torch-sim?

For many structures, use `turbomace.relax.relax` (see {doc}`workflow/relax`). It drives the engine directly with one host synchronisation per step and keeps the cell variable as a log-strain, so no step takes a matrix logarithm on the CPU. It also replaces finished structures in flight. A structure reported as `failed` had its volume leave 1/3 to 3 times its start, or produced a non-finite energy or forces. That usually means the starting geometry is unphysical for the model.

## Should I run molecular dynamics with `turbomace.md` or through torch-sim?

For NVE and NVT at a fixed cell, use `turbomace.md.md` (see {doc}`workflow/md`). It runs many structures or replicas in one engine call per step with one host synchronisation per step and no per-step Python state objects. torch-sim remains the route for NPT, Nosé-Hoover and its other workflows; `TorchSimModel` is unchanged.

## `import turbomace` fails with a missing CUDA library

The CUDA build links `libnvrtc` and the driver library. Load the CUDA module (on BlueBEAR, `source scripts/cluster/env.sh`) and run on a node with a GPU driver. See {doc}`installation`.

## `RuntimeError`: turbomace was built without CUDA support

The extension was built without `nvcc`, or with `TURBOMACE_CUDA=OFF`. Rebuild with `TURBOMACE_CUDA=ON` and check `import turbomace._core as c; c.has_cuda`.

## `ValueError: elements [...] are not supported by this model`

The structure contains an element that the exported model was not trained on. Check `model.atomic_numbers`.

## `RuntimeError: edge N has undefined geometry`

An edge has length zero, below 1e-12 A or not finite: coincident atoms (also across a periodic image), a NaN or inf position, or a periodic shift that is missing from a graph you built yourself. The CPU and Metal engines check this on every call (CUDA does not yet). Fix the structure or the graph.

## Why does a Metal model refuse `device="mps"` or fp64?

`"metal"` is the device name (`"mps"` is torch's). Apple GPUs have no float64, so `precision="fp32"` is required and torch tensors on `mps` are float32. mace-torch itself cannot run on the Apple GPU either (its model casts energies to float64); the comparison benchmarks use mace-torch on the CPU there.

## A coincident-atoms error

`RuntimeError: neighbour list: coincident atoms ...` means two atoms (or an atom and a periodic image) sit at exactly the same position. Fix the structure.

## `ValueError: model needs per-graph feature ...`

The model needs a feature (for example a charge or spin embedding) that has no default. Set it in `atoms.info`; see {doc}`workflow/features`.

## The torch op raises `RuntimeError` in backward

Only first-order derivatives are supported. Remove `create_graph=True` and Hessian calls; see {doc}`workflow/torch_op`.

## The spline table is too large

The tables have a memory budget (512 MB by default). Past it the CPU falls back to the exact radial MLP and emits a `TurboMACEWarning` (a test on SrTiO3 with MACE-OMAT-0 medium and eight listed elements made the step about 20 times slower: 1.5 s instead of 76 ms for 40 atoms on one thread), and CUDA raises an error. The tables are already built only for the elements that are in the structure, so passing `elements=[...]` does not help and a longer list makes it worse. Raise `spline_tol`, or use fewer distinct elements. If steps suddenly become much slower after adding an element, this is the likely cause; `model.notices` holds the message.

## How do I reproduce a benchmark?

Use the suite, not ad hoc scripts. Keep the result JSON, the configuration, the Git revision and the environment snapshot, and run on an otherwise idle machine:

```bash
python -m bench.suite run --config bench/configs/cpu.json --output bench/results/cpu.json --require-all
```

See {doc}`workflow/performance`.

## A model export fails

Only `MACE` and `ScaleShiftMACE` models are exported. With torch 2.6 or later, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (the export command does this by default).

## Documentation does not build

```bash
python -m pip install -r docs/requirements.txt
make -C docs clean html
```

The documentation build treats warnings as errors. Fix broken cross-references and import failures instead of suppressing them.
