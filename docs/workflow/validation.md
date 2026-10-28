# Validation and accuracy

TurboMACE is validated against mace-torch, which is used as the numerical oracle in the tests. This page lists what is checked, to what tolerance, and what is known not to hold.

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

| Area | Result |
| --- | --- |
| Exporter and torch reference executor | 24 architecture variants match mace-torch to about 1e-15 |
| CPU engine, fp64 | Exact mode within 1e-10 eV/atom; spline mode about 1e-8 eV/atom. Tested on macOS (Accelerate) and Linux (OpenBLAS and gcc). |
| CUDA engine, fp64 | Matches the CPU engine to 1e-11 (scaled with output magnitude) and mace-torch within the spline tolerances on an A100 |
| CUDA engine, fp32 | Within about 2e-5 eV/atom and 2e-4 eV/Å of mace-torch on the tested variants |
| CPU engine, fp32 | Nine model variants against mace-torch at 2e-5 eV/atom, 2e-4 eV/Å and 2e-5 on stress, agreement with the fp64 engine, exact radial mode and determinism; synthetic models only so far |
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

What the first run showed (synthetic seeded model, so these are starting points, not limits for a real checkpoint):

- Spline finite-difference forces stop improving around a displacement of 1e-4 Å (error about 5e-6 eV/Å at `spline_tol=1e-10`), while exact mode keeps converging to round-off (about 1e-10 eV/Å at 1e-5 Å). That is the knot discontinuity described under Known limits.
- At the default `spline_tol=1e-7` the spline stress differs from mace-torch by up to 6e-5 eV/Å³ on a randomised model with very large outputs. The parity gate uses `spline_tol=1e-10`; the default-tolerance errors are only recorded.
- The CUDA fp64 engine differs from the CPU engine by about 2e-11 relative with the AVX modules (`TM_ISA=v3`, `v4`) and up to 1e-9 relative on models whose outputs reach 1e29; the baseline module meets 1e-11. The CUDA-versus-CPU gate in `tests/test_cuda.py` is therefore relative, at 1e-9.
- Over 150 NPT steps the list was built 6 times with `skin=0.5` and 301 times with `skin=0`, and the two trajectories were identical.
- Forces at a 1e9 Å offset move by about 2e-7 eV/Å.

Not covered by the set yet: a real-checkpoint spline run (needs a checkpoint file), per-knot jumps (knots are not exposed to Python), pressure bias over long NPT runs, and an ensemble comparison over many independent trajectories.

## Determinism

Reductions in the engine are deterministic, and CUDA results repeat from run to run (tested). The CPU engine's reductions are deterministic as well.

## Behaviour contracts

These conditions raise instead of returning a number. They are tested and should not be relaxed silently.

| Condition | Result |
| --- | --- |
| Coincident atoms, including periodic images (exact zero displacement from the original positions, not after wrapping), in the native neighbour list | `RuntimeError` |
| Non-finite positions or cell, singular periodic cell, invalid cutoff | `RuntimeError` |
| An edge of length zero, below 1e-12 A or not finite, at any entry point (CPU and Metal engines; not CUDA) | `RuntimeError`, the engine stays usable |
| Invalid tensor dtype (`compute_torch`) | `TypeError` |
| Wrong device, layout, shape or system count | `ValueError` |
| Invalid `device`, `radial` or `precision`; `radial="exact"` on CUDA or Metal; fp64 on Metal; `device="mps"` (the name is `"metal"`) | `ValueError` |
| A model feature missing from `atoms.info` with no default | `ValueError` |
| Feature values that are non-finite, wrongly shaped or out of range | `ValueError` |
| Out-of-range graph indices (species, system, sender, receiver) | `RuntimeError` from the engine, before cached metadata changes |
| `create_graph=True` or Hessians through the torch op | `RuntimeError` |
| `skin` negative or non-finite in `TorchSimModel` | `ValueError` |
| Elements not in the model | `ValueError` |
| Spline tables over the memory budget on CUDA | `RuntimeError` |

All tensor metadata is checked before raw pointers reach native code. The low-level CUDA pointer API is a trusted interface and is not validated.

## Known limits

:::{warning}
Review these before using TurboMACE in a production simulation.
:::

- **Spline continuity at knots.** Spline coefficients are rounded to float, so adjacent polynomials do not share endpoint values and derivatives exactly. At the default `spline_tol=1e-7` the knot jumps are about 7.6e-8 in value and 1.9e-7 in derivative. Centred finite-difference forces therefore diverge from the reported force as the displacement shrinks (3.5e-5 eV/Å at 1e-4 Å, 3.6e-3 at 1e-6 Å; exact mode is about 1e-8 and 1e-11). `spline_error` estimates the sampled interpolation error before quantisation, not the error of the stored tables. Phonon and Hessian convergence (the splines are not generally C2) has not been qualified.
- **Chebyshev radial basis.** mace-torch's Chebyshev basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences, and therefore differ from mace-torch's forces for such models.
- **fp32 total energies with large atomic offsets.** The CPU fp32 engine and Metal add the element reference energies and the shift in float64, so their error does not depend on the offset (about 7e-8 eV/atom at offsets of -1000 and -5000 eV/atom, against 7e-6 and 3e-4 before). The CUDA fp32 engine still adds them in float32 and loses resolution at large offsets, and float32 `mps` outputs keep float32 resolution of the total. Prefer fp64 when the absolute total energy matters to high precision on CUDA.
- **Undefined geometry.** The CPU and Metal engines (fp64, fp32, host and zero-copy paths) reject any edge of length zero, below 1e-12 A or not finite with `RuntimeError`, in every entry point. The CUDA engine does not check yet (a flag would have to be read without a per-step host sync). The zero-copy Metal kernel works in float32, so it also rejects lengths below about 1e-19 A that underflow there.
- **Cutoff behaviour of source models.** Some synthetic source models (nonlinear, nonlinear_mixed, attention) already jump at the cutoff in the original MACE; that is source-model behaviour, not a conversion error. Real checkpoints have not all been bond-scanned.
- **Variable-cell simulations.** The neighbour list is reused under a changing cell with a bound that guarantees no pair is missed (tested against fresh lists and with adversarial cases). Pressure bias across neighbour rebuild cycles in long NPT runs has not been qualified, so treat NPT results with care.
- **Translations far from the origin.** Translating a system by 1e9 Å moves exact forces by about 3e-8 eV/Å (conditioning from subtracting large coordinates, not broken invariance). Use wrapped coordinates for long trajectories.
- **Allocation failure.** Out-of-memory recovery is consistent at the device-buffer level only; do not rely on recovering the engine after a failed large allocation.
- **Models not yet run.** Only MACE-MP-0 medium and MACE-OMAT-0 medium have been run as real foundation models; MP-0 small, MPA-0, OFF23, multihead models and models using the NonLinear block or embeddings are covered by synthetic models only.
- **Scale.** The energy per atom of a perfect crystal is independent of the supercell size up to 64,000 atoms on CPU (fp64 and fp32) and Metal (1e-13 and 2e-9 eV/atom; 2 s and 0.4 s for 64,000 atoms, `tests/test_scale.py` covers 27,000). Systems over 2^31 flat feature elements on GPU (CUDA) have not been tested.
