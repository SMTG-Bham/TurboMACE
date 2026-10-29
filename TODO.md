# TODO: what is still needed to publish TurboMACE

Status reconciled for the 29 October 2026 merge. `CLAUDE.md` ("NEEDS TESTING", "Qualification backlog", "STILL NEEDS WRITING")
has the detail behind most items; this list is the order to work through them in.

## Blocking any release
- [ ] Fix GitHub Actions billing so CI can start (jobs currently fail in 2-4 s: "recent account payments have
      failed or your spending limit needs to be increased"), then get `ci.yml` green: CPU tests on Linux and
      macOS, the `nvidia/cuda` compile job.
- [ ] Add a top-level MIT `LICENSE` file and complete the package metadata: authors, project URLs, classifiers,
      keywords. Preserve the native dispersion licences and third-party notices; `pyproject.toml` now declares
      `MIT AND LGPL-3.0-or-later AND Apache-2.0`.
- [ ] Run the CUDA suite and the CUDA benchmark matrix on the A100 against the merged `main`;
      `bench/baselines/a100-cuda.json` is the reference. The later RTX 4080 SUPER runs, including dispersion,
      are recorded in `docs/workflow/validation-2026-10-28.md` and `docs/workflow/dispersion-validation.md`.
- [ ] Run `wheels.yml` (cibuildwheel) and install the wheels into clean Linux and macOS environments; check the
      macOS wheel with and without a Metal device (Metal is built by default on macOS).
- [ ] Tag a first release (0.1.0) and write a changelog.

## Needed to back the accuracy and speed claims
- [ ] Run real trained models, not only synthetic ones: MACE-MP-0 small, MPA-0 (Density + Agnesi + ZBL), OFF23, a
      real multihead model, a real embedding-spec model (OMOL) or NonLinear block. Check accuracy against
      mace-torch and speed on CPU, CUDA and Metal.
- [ ] Run the qualification set (`tests/qualification/`) on Metal and additional real checkpoints; the
      28 October follow-up includes cached MACE-MP-0 medium parity and bond scans.
- [ ] Re-record the benchmark baselines on idle, controlled hardware: the M1 Max baseline
      (`bench/baselines/m1max-metal.json`) was taken on a busy laptop (up to 2x run-to-run variation) and the
      Ice Lake CPU baseline on a shared node. Use repeats and report spread.
- [ ] Redo the symmetrix-xl comparison on one machine with matched threads and precision, ideally with a CUDA
      comparison on the A100 (symmetrix has no Metal backend); keep the setup notes in `bench/README.md` current.
- [ ] Run `bench/compare_serial.py` and `bench/compare_batched.py` with a real checkpoint (e.g. MACE-MP-0 medium) on
      CPU, CUDA and Metal; archive the JSON next to the baselines.
- [ ] Benchmark the AttResidual block (it materialises E x K weights; memory could be large).

## Known correctness gaps (`CLAUDE.md`, "Qualification backlog")
- [x] E16 for FP64 CPU/CUDA: retain double spline coefficients and measure sampled error after storage.
- [ ] E16 remaining: the FP32/Metal rounding floor and phonon/Hessian convergence for non-C2 splines.
- [x] E17: reject undefined geometry on every entry point: CPU engines and Metal (host and zero-copy) done.
- [x] E17 on CUDA: `compute_graph` checks automatically; `compute_torch` remains asynchronous by default,
      with `check_geometry=True` or an explicit engine check before the next evaluation for recoverable errors.
- [ ] E18: bond scans (dimers, crowded bonds) per real checkpoint through mace-torch, CPU, spline and GPU.
- [x] CUDA allocation/runtime failures invalidate the engine and require reload; capture and resource cleanup
      are exception-safe and allocation-failure injection is tested.
- [ ] Transactional whole-engine allocation-failure recovery; resource limits for very large image enumerations.
- [x] fp32 total energies with large atomic offsets: CPU/CUDA and Metal host outputs preserve double offsets.
      Resident MPS outputs remain float32 and cannot preserve sub-ULP changes at large total energies.
- [ ] E19-E21 before trusting accelerated simulations: phonon/Hessian convergence, pressure bias across neighbour
      rebuilds (needed before NPT), ensemble distributions and effective samples per second.
- [x] Scale test above 10k atoms on CPU and Metal (27k atoms in `tests/test_scale.py`, 64k checked).
- [ ] Scale tests still open: more than 2^31 flat feature elements on GPU (CUDA), spline-table memory with many
      elements and pair-dependent radials.
- [ ] torch-sim on GPU in long runs: autobatching with the Verlet skin, NPT and cell filters.

## Metal backend follow-ups
- [ ] Layer-2 conv receiver pass is ALU/latency bound: move the per-edge T[M,m1] sums out of the per-channel loop.
- [ ] Grouped multi-path GEMM (a custom in-encoder GEMM was no faster than MPS).
- [ ] Compare against mace-torch on MPS (mace-torch currently cannot run on the Apple GPU: its model casts
      energies to float64).
- [ ] torch-sim's own `validate_model_outputs` fails on MPS inside torch-sim (int64 `allclose` under a float64
      default dtype); report upstream or work around.
- [ ] A test for the conv compile-failure fallback notice (no trigger exists yet).

## Features and scope
- [ ] LAMMPS pair style (needs ghost-atom feature exchange between layers or a 2x cutoff ghost recompute, and a
      C++ `.tmace` reader). Decide whether the first release claims MD use without it.
- [ ] Exact radial mode on CUDA and Metal (both require splines); mixed heads in one batch; per-atom virials.
- [ ] Remaining CUDA and CPU performance ideas in `CLAUDE.md` and `PERF_NOTES.md`.

## Documentation and housekeeping
- [x] Metal and the comparison benchmarks are documented: `README.md`, `docs/` (installation, configuration,
      compute, torch-sim, torch op, performance, validation, faq, index, API), `PERF_NOTES.md`, `bench/README.md`.
- [ ] Get the docs build warning-free with `-W`: in a bare venv with `docs/requirements.txt`, autodoc reports 4
      warnings (`turbomace.neighbors` and `turbomace.ase` fail to import; the same on the commit before the Metal
      docs). Check the Read the Docs environment and `docs/conf.py` mocks.
- [ ] Add `CITATION.cff` and a short statement of how the engine was developed independently of symmetrix and the
      other reference code (clean room, see `CLAUDE.md`).
- [ ] Decide the paper or preprint scope: engine design, accuracy qualification, benchmarks on named hardware,
      comparison with mace-torch and symmetrix-xl.
