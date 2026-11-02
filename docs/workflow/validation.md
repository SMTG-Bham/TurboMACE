# Validation and accuracy

TurboMACE is validated against mace-torch, which is used as the numerical oracle in the tests. This page lists what is checked, to what tolerance, and what is known not to hold.

The {doc}`28 October 2026 follow-up <validation-2026-10-28>` records the current
CPU/CUDA numerical fixes, full-suite results, checkpoint and dynamics qualification,
and the timing regressions that still need controlled measurement. Metal changes
in that follow-up were source-reviewed only.

```{toctree}
:hidden:

validation-2026-10-28
dispersion-validation
```

## Repository audit — 30 October 2026

The CPU selection (`-m "not cuda and not slow"`) passed **847 tests**, with
**89 skipped** and **330 deselected**. A subsequent focused run of the torch
autograd tests passed **13 tests**, including three new system-count checks
added after the CPU run. These are separate validation runs.

All **five smoke benchmark cases** passed execution and accuracy checks.
The Sphinx HTML documentation built with warnings treated as errors.
CUDA and Metal runtime validation was unavailable in this environment, and
the slow qualification tests were excluded from the CPU selection.

## Tolerances

Absolute tolerances against mace-torch (fp64 reference), from the benchmark suite defaults and `CONTRIBUTING.md`:

| Mode | Energy, eV/atom | Force, eV/Å | Stress, eV/Å³ |
| --- | ---: | ---: | ---: |
| fp64 exact | 1e-10 | 1e-9 | 1e-10 |
| fp64 spline | 1e-6 | 1e-5 | 1e-6 |
| fp32 | 2e-5 | 2e-4 | 2e-5 |

In practice the achieved errors are tighter than the gates: exact mode is within 1e-10 eV/atom of mace-torch; spline mode at the default `spline_tol=1e-7` is about 1e-8 eV/atom and 2e-6 eV/Å on MACE-MP-medium; fp32 is within about 2e-5 eV/atom and 2e-4 eV/Å on the tested variants. The spline values are measured on MACE-MP-medium and may differ for other models.

Only requested outputs are checked, and stress is checked for fully periodic systems. Every operation's backward pass is checked against fp64 central finite differences.

## What is tested

Regression tests also cover atomic-number and element-preselection validation,
independent program weight storage and safe extension of loaded programs, invalid
MD/relaxation controls, strict system counts through the torch autograd wrapper,
and CUDA buffer-size overflow before releasing live
storage. The buffer overflow test uses a fake CUDA allocator and runs without a
GPU; it does not replace CUDA runtime qualification.

| Area | Result |
| --- | --- |
| Exporter and torch reference executor | 24 architecture variants match mace-torch to about 1e-15 |
| CPU engine, fp64 | Exact mode within 1e-10 eV/atom; spline mode about 1e-8 eV/atom. Tested on macOS (Accelerate) and Linux (OpenBLAS and gcc). |
| CUDA engine, fp64 | Matches the CPU engine to 1e-11 (scaled with output magnitude) and mace-torch within the spline tolerances on an A100 |
| CUDA engine, fp32 | Within about 2e-5 eV/atom and 2e-4 eV/Å of mace-torch on the tested variants |
| CPU engine, fp32 | All 24 model variants (every head) against mace-torch at 2e-5 eV/atom, 2e-4 eV/Å and 2e-5 on stress (scaled by the reference magnitude, as CUDA fp32), with splined and with exact radial functions; agreement with the fp64 engine and determinism; synthetic models only so far |
| ASE calculator, torch-sim model, torch op, native neighbour list | Tested; the torch-sim model is also tested on GPU |
| CUDA kernels under `compute-sanitizer` | `scripts/cluster/racecheck.slurm`: racecheck reports 0 hazards on the NVRTC-specialised kernels (fp64 and fp32 `corr4`, `residual`, the attention variants, eager and with CUDA-graph replay) and on the generic kernels; synccheck and memcheck report 0 errors on fp64 `corr4`. Small test systems only (A100, CUDA 12.6). The GPU neighbour list kernels were run under memcheck, racecheck, synccheck and initcheck on the equality, batching, coincident-atom and alchemiops tests: 0 errors and 0 hazards. |
| Metal engine (fp32) | Eleven model variants against mace-torch at 2e-5 eV/atom, 2e-4 eV/Å and 2e-5 on stress, agreement with the CPU fp32 engine, determinism, the zero-copy `mps` tensor path, torch-sim on `mps`, the torch op; synthetic models only so far |
| Charge and spin features | Done on CPU and CUDA |

Run the CPU validation with:

```bash
python -m pytest -q -m "not cuda and not slow" tests/
```

On a GPU node, run `tests/test_cuda.py` and `tests/test_torchsim.py` as well. Atomic-energy capture and replay checks need a fresh process: `TM_GRAPH=1 pytest tests/test_cuda.py -k atomic_energy_output_modes`.

After any change to the CUDA convolution kernels, the generic path must be exercised too, in a fresh process with `TM_JIT=0 TM_GRAPH=0`. The default NVRTC path can hide bugs in the generic kernels.

## Qualification set

`tests/qualification/` is one named set with fixed pass criteria, meant to be run on every release and after any engine change. Each check records its achieved error next to its criterion, and the table is written to `build/qualification/results.md` (and `results.json`), so a shrinking margin is visible while the tests still pass.

| Item | File | What it checks | Cost |
| --- | --- | --- | --- |
| 1 Parity | `test_q1_parity.py` | CPU exact and spline against mace-torch for the 24 variants; CUDA fp64 against the CPU engine and fp32 against mace-torch; JIT against generic kernels and graph replay against eager (fresh processes); bitwise repeatability on CPU and CUDA; a real checkpoint via `TM_QUAL_CHECKPOINT` | default; `cuda`; `slow` |
| 2 Consistency | `test_q2_consistency.py` | Finite-difference forces at 1e-2 to 1e-6 Å and stress at strain 1e-4, exact and spline, cubic and triclinic | default |
| 3 Smoothness | `test_q3_smoothness.py` | Dimer and crowded-bond scans: spline against exact without steps, continuity at the cutoff, force work against the energy change, edge-count changes, mace-torch scan | default |
| 4 Invariances | `test_q4_invariances.py` | Translation, rotation, permutation, batch splitting (all at 1e-11), offsets of 1e6 and 1e9 Å, wrapped coordinates | default |
| 5 Rejection | `test_q5_rejection.py` | Each invalid structure raises, and the next valid call is bitwise identical to the one before | default |
| 6 Dynamics | `test_q6_dynamics.py` | NVE drift (exact and spline, fp64 and fp32), NPT with and without list reuse, Langevin against mace-torch | `slow` |
| 7 Performance | `bench/baselines/` | Recorded `bench.suite` baselines for CUDA and CPU including 1000-atom cases | see its README |

```bash
python -m pytest -q tests/qualification                       # default items, CPU
python -m pytest -q tests/qualification -m "cuda"             # on a GPU node
python -m pytest -q tests/qualification -m "slow"             # dynamics
cat build/qualification/results.md
```

What the first run showed, before the FP64 coefficient-storage fix (synthetic seeded model, so these are historical observations, not limits for a real checkpoint):

- Spline finite-difference forces stop improving around a displacement of 1e-4 Å (error about 5e-6 eV/Å at `spline_tol=1e-10`), while exact mode keeps converging to round-off (about 1e-10 eV/Å at 1e-5 Å). That is the knot discontinuity described under Known limits.
- At the default `spline_tol=1e-7` the spline stress differs from mace-torch by up to 6e-5 eV/Å³ on a randomised model with very large outputs. The parity gate uses `spline_tol=1e-10`; the default-tolerance errors are only recorded.
- The CUDA fp64 engine differs from the CPU engine by about 2e-11 relative with the AVX modules (`TM_ISA=v3`, `v4`) and up to 1e-9 relative on models whose outputs reach 1e29; the baseline module meets 1e-11. The CUDA-versus-CPU gate in `tests/test_cuda.py` is therefore relative, at 1e-9.
- Over 150 NPT steps the list was built 6 times with `skin=0.5` and 301 times with `skin=0`, and the two trajectories were identical.
- E20 for `turbomace.md`'s own NpT (stochastic cell rescaling, isotropic and anisotropic; `test_md_npt_reuse_matches_fresh_lists`): with the same counter-based noise, 150 steps with the list reused (6 and 7 builds) and rebuilt every step (151 builds) agree to 1e-13 Å in positions and cell and 2e-15 eV/Å³ in the pressure series. The long-run comparison on a real model is in {doc}`md` (NpT).
- Forces at a 1e9 Å offset move by about 2e-7 eV/Å.

The real-checkpoint parity and bond-scan tests run when `TM_QUAL_CHECKPOINT` names
a cached model file. Native spline regressions in `tests/test_spline_accuracy.py`
check polynomial endpoints and runtime evaluations on either side of knots.
Increase `TM_QUAL_NPT_STEPS` (default 150), `TM_QUAL_ENSEMBLE_REPLICAS` (default 4)
and `TM_QUAL_ENSEMBLE_STEPS` (default 200) for longer qualification. The ensemble
comparison uses independent paired trajectories to estimate uncertainty in means
and quantiles; it tests agreement with MACE, not canonical sampling or convergence
of every physical observable. Phonons and broader checkpoint coverage remain separate
qualification tasks; the long-run pressure across rebuilds (E20) is checked for MACE-OMAT-0
on SrTiO3 in {doc}`md`.

## Determinism

Reductions in the engine are deterministic, and CUDA results repeat from run to run (tested). The CPU engine's reductions are deterministic as well. Receiver-tiled CUDA runs (large systems, or `engine.tile_rows`) are deterministic too, but sum in a different order from untiled runs: they agree to about 1e-15 relative in fp64 and about 1e-6 in fp32, not bit for bit. Buffer planning (`TM_PLAN`), checkpointing, the GPU graph build and integer image shifts do not change any result bit.

## Behaviour contracts

These conditions raise instead of returning a number. They are tested and should not be relaxed silently.

- CUDA or CPU `compute_torch` with int32 `shifts` (image indices) without `cells` as a float64 `(S, 3, 3)` tensor on the model's device, or with `sender=receiver=shifts=None` for any version, atom count or system count other than the last `prepare_graph` call (CPU: also nonfinite cells, and a call with edge arrays replaces the prepared graph). Metal has no `prepare_graph`.

| Condition | Result |
| --- | --- |
| Coincident atoms, including periodic images (exact zero displacement from the original positions, not after wrapping), in the native neighbour list | `RuntimeError` |
| Non-finite positions or cell, singular periodic cell, invalid cutoff | `RuntimeError` |
| Non-finite positions or shifts, zero edge length, or an edge distance/inverse not representable by the backend (CPU/Metal evaluations and checked CUDA paths) | `RuntimeError`, the engine stays usable |
| Invalid tensor dtype (`compute_torch`) | `TypeError` |
| Wrong device, layout, shape or system count | `ValueError` |
| Invalid `device`, `radial` or `precision`; `radial="exact"` on CUDA or Metal; fp64 on Metal; `device="mps"` (the name is `"metal"`) | `ValueError` |
| A model feature missing from `atoms.info` with no default | `ValueError` |
| Feature values that are non-finite, wrongly shaped or out of range | `ValueError` |
| Out-of-range graph indices (species, system, sender, receiver) | `RuntimeError` from the engine, before cached metadata changes |
| `create_graph=True` or Hessians through the torch op | `RuntimeError` |
| `skin` negative or non-finite in `TorchSimModel` | `ValueError` |
| Elements not in the model | `ValueError` |
| Spline tables over the memory budget on CUDA or Metal | `RuntimeError` |

All tensor metadata is checked before raw pointers reach native code. CPU and Metal
evaluations validate finite geometry and edge distances. CUDA `compute_graph`
checks automatically after the host output transfer. Resident CUDA
`compute_torch(..., check_geometry=True)` synchronizes and raises recoverable
geometry errors; its default remains asynchronous and requires valid geometry.
An asynchronous call can be checked with `model.engine.check_geometry()` before
the next evaluation overwrites its status. The low-level CUDA pointer API still
requires trusted pointers, buffer sizes and graph-version management.

## Known limits

:::{warning}
Review these before using TurboMACE in a production simulation.
:::

- **Spline continuity at knots.** FP64 CPU/CUDA tables now retain double coefficients, reducing coefficient-induced value/derivative jumps to double roundoff. FP32 and Metal tables retain float coefficients and their rounding floor. `spline_error` now measures sampled stored-polynomial errors, excluding backend evaluation roundoff; it is not a global bound. Cubic Hermite remains generally non-C2, and phonon/Hessian convergence still requires displacement sweeps. The first-run finite-difference observations above predate the FP64 storage fix.
- **Chebyshev radial basis.** mace-torch's Chebyshev basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences, and therefore differ from mace-torch's forces for such models.
- **Large atomic offsets.** CPU/CUDA final energy assembly retains double offsets and outputs even with FP32 features; Metal's host-array API also preserves double offsets. Resident MPS outputs are float32, so sub-ULP interaction changes at a large total energy cannot be represented. Compensated system sums can differ from summing already-rounded MPS node energies. Float64 output assembly also has finite representability limits.
- **Undefined geometry.** Native CPU/CUDA neighbor builders reject nonfinite inputs and exact collisions. Checked engine paths also reject unrepresentable edge distances. The default asynchronous CUDA tensor path still requires caller-valid geometry; use the checked mode above when rejection is needed. Checks do not guarantee finite model outputs for every extreme but representable geometry.
- **Cutoff behaviour of source models.** Some synthetic source models (nonlinear, nonlinear_mixed, attention) already jump at the cutoff in the original MACE; that is source-model behaviour, not a conversion error. Real checkpoints have not all been bond-scanned.
- **Variable-cell simulations.** The neighbour list is reused under a changing cell with a bound that guarantees no pair is missed (tested against fresh lists and with adversarial cases). Pressure bias across neighbour rebuild cycles in long NPT runs has not been qualified, so treat NPT results with care.
- **Translations far from the origin.** Translating a system by 1e9 Å moves exact forces by about 3e-8 eV/Å (conditioning from subtracting large coordinates, not broken invariance). Use wrapped coordinates for long trajectories.
- **Allocation failure.** A CUDA device allocation failure (out of memory, from `cudaMalloc` or cuBLAS) is raised as `torch.cuda.OutOfMemoryError` and leaves the engine usable: it drops its captured graph, cached graph version and prepared tables, so the next call rebuilds them as a freshly loaded engine would (`relax`, `md`, `compute` and torch-sim back off to smaller batches this way). Other CUDA runtime failures invalidate the engine and require reloading the model. Ordinary geometry errors remain recoverable. This is not transactional recovery of an arbitrary runtime failure; host allocation limits and extreme-size arithmetic still need qualification.
- **Models not yet run.** MACE-MP-0 medium, MACE-OMAT-0 medium and MACE-OFF23 small and medium have been run as real foundation models (OFF23: `tests/test_mace_off.py` against mace-torch on water, periodic organics with H C N O S F P Cl and a cluster; fp64 within 2e-11 eV/atom and 2.6e-7 eV/A, CUDA fp32 within 7e-8 eV/atom and 1.8e-6 eV/A; it needs `TM_MACE_OFF_DIR`). MP-0 small, MPA-0, multihead models and models using the NonLinear block or embeddings are covered by synthetic models only.
- **Scale.** The energy per atom of a perfect crystal is independent of the supercell size up to 64,000 atoms on CPU (fp64 and fp32) and Metal (1e-13 and 2e-9 eV/atom; 2 s and 0.4 s for 64,000 atoms, `tests/test_scale.py` covers 27,000). Systems over 2^31 flat feature elements on GPU (CUDA) have not been tested.
