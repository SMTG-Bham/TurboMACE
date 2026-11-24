# Contributing to TurboMACE

## 1. Speed first, at every stage
Efficiency and speed are the top priority. Only correctness against the accuracy targets outranks them.

- **Hot-path layouts and kernels.** Contiguous layouts, no per-call allocation, no host-device syncs, no Python in the per-step loop beyond one binding call.
- **Simple vs fast.** When a simpler and a faster implementation compete, the faster one wins unless it costs accuracy. Temporary simplifications are tracked as `TODO(perf)` with the expected cost.
- **Benchmarks.** Every PR that touches the engine runs `bench/` and reports wall time, atoms·steps/s and peak memory. A regression of more than 3% must be justified.
- **Profiling.** Profile before and after any non-trivial change (perf/Instruments/VTune on CPU; Nsight Systems/Compute on GPU).
- **Competing designs.** Implement both behind a switch, benchmark them, and keep the winner per backend.
- **Keep validation outside timed inference.** The torch reference executor and mace-torch oracle
  are validation tools. Exact radial evaluation is also a supported runtime option and a
  documented fallback when spline tables exceed their budget.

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
precision inside it. Statistical tests keep a clear margin over several seeds.

The `slow` marker includes extended dynamics qualification as well as tests needing
foundation models; run those explicitly for full qualification. They find
the checkpoints through environment variables and skip with the variable to set when it is
missing: `TM_OMAT_TMACE` (MACE-OMAT-0 medium `.tmace`, `tests.support.helpers.omat_checkpoint`),
`TM_MACE_OFF_DIR` (MACE-OFF23 small and medium) and `TM_MPA0_MODEL` (MACE-MPA-0 medium).

Keep same-environment determinism checks exact. Historical trajectory fixtures
also need fixed input atom identities and a documented allowance for platform
math-library roundoff; do not regenerate them to hide a failure. The replay
evidence and limits for the MD/relaxation recordings are in
`tests/fixtures/ensembles_golden/README.md`. Engine accuracy gates are separate
and must not be weakened to accommodate a fixture portability problem.

## 2. Documentation

Keep documentation changes with the behaviour they describe. Use the public API and the current
implementation/tests as the source of truth; historical benchmark reports describe their recorded
revisions and do not establish current support.

- Getting-started pages cover installation and a first complete calculation.
- Task guides explain workflows, working examples, outputs and relevant limitations.
- The configuration reference owns option names, defaults and environment variables; link to it
  rather than repeating large option tables in guides.
- Accuracy and performance pages explain validation and measurement. Retain detailed timing
  history in `bench/baselines/<set>/` and link to it; do not prepend issue-status logs to user guides.
- Keep `archive/` frozen. Do not edit generated benchmark tables or plots by hand: use
  `python -m bench.report` and verify with `python -m bench.report --check`.

Build the documentation in a Python 3.12 environment. The native extension and heavy optional
dependencies are mocked for autodoc; a documentation build does not need a GPU or a model download:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` and check navigation, examples, tables and the changed pages.
Use `{doc}` links between documentation pages. For files outside `docs/`, use repository URLs so
the links also work on the published site; ordinary repository READMEs can use relative links.
Keep existing page paths/anchors where practical when reorganising material. External links can
be checked separately with `python -m sphinx -b linkcheck docs docs/_build/linkcheck`.

## 3. Clean-room provenance
TurboMACE is written only from:
- the retained design/performance notes (`archive/PERF_NOTES-2026-10.md`) and the user documentation in `docs/` (usage and configuration, not a derivation of the model);
- the MACE and e3nn papers;
- the public mace-torch and e3nn model APIs, which the exporter calls.

The native D3/D4 component in `cpp/dispersion` was explicitly migrated from
Vanderfast. Its original revision and file hashes are in `UPSTREAM.json` in
that directory; preserve its source licence, scientific data provenance and
third-party notices. This exception applies to dispersion, not to MACE operators.

**Do not open or copy code** from symmetrix, torch-sim internals, cuEquivariance or openEquivariance. You may still:
- use mace-torch as the numerical oracle in tests and as the export-time API;
- use torch-sim's public `ModelInterface` and neighbour-list signatures;
- benchmark other implementations as black boxes.

## 4. Accuracy
**Exact mode vs mace-torch (fp64), absolute tolerances:**
- Interaction energy within 1e-10 eV/atom.
- Forces within 1e-9 eV/Å.
- Stress within 1e-10 eV/Å³.

**Spline mode:** report the error achieved. Default targets are 1e-6 eV/atom and 1e-5 eV/Å.

**Backward passes:** every op's backward is checked against fp64 central finite differences.
