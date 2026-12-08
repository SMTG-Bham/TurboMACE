# Contributing to TurboMACE

## 1. Speed first, at every stage
Efficiency and speed are the top priority. Only correctness against the accuracy targets outranks them.

- **Hot-path layouts and kernels.** Contiguous layouts, no per-call allocation, no host-device syncs, no Python in the per-step loop beyond one binding call.
- **Simple vs fast.** When a simpler and a faster implementation compete, the faster one wins unless it costs accuracy. Temporary simplifications are tracked as `TODO(perf)` with the expected cost.
- **Benchmarks.** Every PR that touches the engine runs `bench/` and reports wall time, atoms·steps/s and peak memory. A regression of more than 3% must be justified.
- **Profiling.** Profile before and after any non-trivial change (perf/Instruments/VTune on CPU; Nsight Systems/Compute on GPU).
- **Competing designs.** Implement both behind a switch, benchmark them, and keep the winner per backend.
- **Validation code stays off the default path.** That means the exact radial-MLP mode and the torch reference executor.

Use `make dev` for the local Conda environment and `make test` for CPU validation.
Run `make bench-smoke` to check the benchmarking pipeline, then `make bench-cpu`
for representative CPU measurements. For GPU runs and custom workloads, see
[bench/README.md](bench/README.md). Retain the JSON reports and the environment
snapshot (`make snapshot`), and use `python -m bench.suite compare baseline.json
candidate.json` on the same hardware and configuration to check the 3% threshold.
Shared CI runners check benchmark execution and accuracy, not timing regressions;
performance gates belong on an otherwise idle, controlled machine.

### Test runtime and shared fixtures

`python -m pytest -q -m "not cuda and not slow" --durations=20` runs the same
selection as `make test` and reports the slowest tests. The test configuration
defaults OpenMP, OpenBLAS and MKL to one thread before collection; explicit
environment settings take precedence. Keep the selection and thread counts the
same when comparing suite timings.

Architecture parity tests share exported programs and oracle outputs through
the session-scoped `variant_cases` fixture. Each request gets independent copies;
native engines stay local to the tests so graph caches, options and notices are
tested afresh. Use `make_model` directly when changing weights or testing export
failures. Shared test definitions belong in support modules, not in `test_*.py`
files imported by other tests.

Reuse identical reference calculations across parameter cases, while retaining
all candidate configurations, scan points, trajectory lengths and accuracy
criteria.

Each code path is asserted once, in its designated home: parity of every
architecture variant with mace-torch in `tests/qualification/test_q1_parity.py`
(exact mode for every variant, spline mode for the variants whose radial code
differs), one test per behaviour contract and per fallback notice, and one
minimal A/B case per environment switch. Parametrize only over values that
select different code: not every model and precision for a check made on the
host, and not every invalid value of one validation branch. A/B tests that need
a fresh process run one subprocess per switch value and compute every model and
precision inside it. Statistical tests keep a clear margin over several seeds. The `slow` marker includes extended dynamics qualification as well as
tests needing foundation models; run those explicitly for full qualification. They find
the checkpoints through environment variables and skip with the variable to set when it is
missing: `TM_OMAT_TMACE` (MACE-OMAT-0 medium `.tmace`, `tests.support.helpers.omat_checkpoint`),
`TM_MACE_OFF_DIR` (MACE-OFF23 small and medium), `TM_MPA0_MODEL` (MACE-MPA-0 medium) and `TM_MACEFIELD_MH1`
(MACEField-MH-1, `tests/parity/test_macefield_mh1.py`).

Keep same-environment determinism checks exact. Historical trajectory fixtures
also need fixed input atom identities and a documented allowance for platform
math-library roundoff; do not regenerate them to hide a failure. The replay
evidence and limits for the MD/relaxation recordings are in
`tests/fixtures/ensembles_golden/README.md`. Engine accuracy gates are separate
and must not be weakened to accommodate a fixture portability problem.

## 2. Clean-room provenance
TurboMACE is written only from:
- the design notes kept in the repository (`archive/PERF_NOTES-2026-10.md` in [TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store)) and the user documentation in `docs/` (usage and configuration, not a derivation of the model);
- the MACE and e3nn papers;
- the public mace-torch and e3nn model APIs, which the exporter calls;
- for MACEField models (#545 part B): the public API of mace-field (https://github.com/mdi-group/mace-field, MIT
  licence, distribution `mace-field-torch`) as the export-time API and, as a black box, the numerical oracle in tests
  (Oskar's decision, 27 Nov 2026). Its source code is not read to design TurboMACE's field blocks.

Feature-specific sources, agreed by the maintainer on 27 November 2026. Each is used as mace-torch is: through its
public API (at export time where it reads a model format) and as a black-box oracle in tests, with pinned fixtures
where the package is not installed. Do not copy their implementations. Test-only packages are never runtime
dependencies of TurboMACE.
- metatrain and metatomic (BSD-3-Clause): reading metatrain `.ckpt` and metatomic `.pt` MACE models at export time,
  and their predictions as the oracle (#548).
- J. Nam, J. Peng and R. Gómez-Bombarelli, arXiv:2404.10746 (2024), for the alchemical formulation, with its public
  code, `learningmatter-mit/alchemical-mlip` (MIT), as a black-box test oracle (#546).
- mace-field (`mdi-group/mace-field`, MIT) and its paper (Martin, Ganose, Kapil, Li and Butler, "General learning of
  the electric response of inorganic materials"): its public model API at export time and as the test oracle for
  MACEField models (#545). Its released MACEField-MH-1 foundation checkpoint (release 1.1.0, MIT, sha256
  `3e654f1c...`) is downloaded as a test fixture, outside the repository (Oskar's approval, 2 Dec 2026; #641). So are
  its other released checkpoints, for inspection: MACEField-MH-0-omat-dielectric (release 1.0.2) and the v1.0
  `MACE-field-dielectric`, `-ferroelectrics` and `-mp-0b3-medium-mh` models (Oskar's approval, 3 Dec 2026; #641).
  Each is checked against the sha256 that GitHub publishes for the release asset.
- X. Gonze and C. Lee, Phys. Rev. B 55, 10355 (1997), for the non-analytic (dipole-dipole) correction of the phonon
  dynamical matrix, and phonopy (BSD-3-Clause) as a black-box test oracle for it: used only as an installed package
  (its Gonze method selected explicitly), its outputs compared, its source never read (Oskar, 2 Dec 2026; #641).
- simple-dftd3 (D3 variants, #550) and the `les` package with mace-torch's `MACELES` (#544): black-box test oracles
  only.

The native D3/D4 component in `cpp/dispersion` was explicitly migrated from
Vanderfast. Its original revision and file hashes are in `UPSTREAM.json` in
that directory; preserve its source licence, scientific data provenance and
third-party notices. This exception applies to dispersion, not to MACE operators.

**Do not open or copy code** from symmetrix, torch-sim internals, cuEquivariance or openEquivariance. You may still:
- use mace-torch as the numerical oracle in tests and as the export-time API;
- use torch-sim's public `ModelInterface` and neighbour-list signatures;
- benchmark other implementations as black boxes.

## 3. Accuracy
**Exact mode vs mace-torch (fp64), absolute tolerances:**
- Interaction energy within 1e-10 eV/atom.
- Forces within 1e-9 eV/Å.
- Stress within 1e-10 eV/Å³.

**Spline mode:** report the error achieved. Default targets are 1e-6 eV/atom and 1e-5 eV/Å.

**Backward passes:** every op's backward is checked against fp64 central finite differences.
