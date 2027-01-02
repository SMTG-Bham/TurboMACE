# Contributing to TurboMACE

Bug reports, documentation fixes, new model support and engine improvements are welcome.
Small fixes can go straight to a pull request. For a new backend, model family or simulation
method, the [issue tracker](https://github.com/SMTG-Bham/TurboMACE/issues) is a good place
to discuss the intended behaviour, the reference calculation and the hardware available for testing.
Before implementing a method, check which papers and reference packages you can use under
the [clean-room rules](#clean-room-rules).

## Reporting a bug

Open an issue with the smallest script and structure that reproduce the problem, the command
you ran, what you expected and what happened. Include the full traceback or native error
output if the run failed. [Report a bug](https://github.com/SMTG-Bham/TurboMACE/issues/new)

- **Installation or device problems.** Include the install or build command, the Git revision
  or package version, and the output of `turbomace doctor --json`. If the native extension
  fails to import, `turbomace version --json` can still report the build information.
- **Incorrect predictions.** Name the checkpoint and head, backend, precision, radial mode
  and requested outputs. Include the cell, periodicity and any charge, spin, field or
  dispersion settings needed to reproduce the discrepancy. Give expected and observed
  values with units, and say how you obtained the reference.
- **Slow or memory-intensive runs.** Include the atom count, batch size, device or CPU
  thread count, and whether the timing includes neighbour-list construction. For an engine
  regression, a pair of comparable benchmark reports is especially helpful.

## Setting up a development environment

From the repository root on Linux or Apple Silicon macOS, use Conda or Miniforge.
On macOS, install the Xcode Command Line Tools first.

```bash
make dev
conda activate "$PWD/.conda/dev"
make test
```

`make dev` creates the Python 3.12 environment, builds the editable native extension and
records its build provenance. Python edits take effect immediately. Run `make build`
after editing native code. For CUDA, Metal, experimental Linux HIP or a cluster toolchain,
follow the instructions for that backend. [Development builds](build_tools/README.md) ·
[Installation](https://turbomace.readthedocs.io/en/latest/getting-started/installation.html)

The [exporter](python/turbomace/export) converts a mace-torch model into a `.tmace`
program. The [native engine](cpp/src) executes that program and its backward passes.
The [Python package](python/turbomace) contains the user interfaces and simulation drivers.

## Running and adding tests

| Change or question | What to run |
| --- | --- |
| Routine CPU change | `make test` uses one OpenMP and BLAS thread. To see the slowest tests, run `python -m pytest -q -m "not cuda and not slow and not gaudi" --durations=20 tests/` with the same thread settings. |
| Model export or operator change | `python -m pytest -q tests/qualification/test_q1_parity.py -k test_cpu_against_mace` checks exact radial evaluation for every architecture variant and splines for variants with distinct radial paths. |
| One backend | On the matching device and build, run `python -m pytest -q -m cuda tests/` or `python -m pytest -q -m metal tests/`. For HIP qualification on MI210, follow the [HIP build and validation procedure](build_tools/README.md#archer2-mi210-validation). |
| Extended dynamics or foundation models | Run the relevant test with `-m slow -rs`. Skip messages identify missing checkpoints, such as `TM_OMAT_TMACE`, `TM_MACE_OFF_DIR`, `TM_MPA0_MODEL` or `TM_MACEFIELD_MH1`. |

On pull requests and pushes to `main`, CI runs CPU tests, polar and MACELES parity checks,
metatrain checkpoint export and benchmark smoke cases on Linux and macOS, and exercises
Metal host arrays, resident MPS tensors and TorchSim on macOS. The CUDA job compiles and imports the extension. Run CUDA kernel changes on an
NVIDIA GPU. The HIP workflow builds on pull requests and can run the MI210 suite on a
configured trusted-main runner. Shared runners check execution and accuracy. Use controlled
hardware for the 3% timing gate. [CI workflow](.github/workflows/ci.yml) ·
[HIP qualification workflow](.github/workflows/hip.yml)

The CPU suite is split by test file (`pytest --shard K/N`), balanced with the times in
[`tests/data/shard_seconds.json`](tests/data/shard_seconds.json). A new file needs no entry.
The coverage figure is the Python that CI can run. Code that needs a CUDA GPU or a Gaudi card
is left out in [`pyproject.toml`](pyproject.toml), with the reason next to each entry, and is
tested on machines with those devices. The Gaudi kernel generators do count: their kernels are
compiled for the CPU and compared with a reference.

Put each behaviour check with its owning feature. A new test joins the feature's existing
test file unless it needs fixtures of its own. Architecture parity belongs in the
qualification suite. Use the session-scoped `variant_cases` fixture for shared exports and
reference predictions, and a fresh engine per test so cached graphs and options are isolated.
Use `make_model` when a test changes weights or exercises an export failure. Put reusable
helpers in [tests/support](tests/support). [Shared fixtures](tests/conftest.py)

Cover the inputs that select different code paths. Check each fallback notice once and use
one minimal A/B case per environment switch. For switches read at process startup, run one
subprocess per setting and exercise the relevant models and precisions inside it. Toggle
switches read per load or per call inside that process instead of starting another one.
Parametrise over the CPU ISA modules only with `isa_params()` from
[tests/support/isa_helpers.py](tests/support/isa_helpers.py). It uses the loader's own CPU
checks, skips a module this machine does not load before any subprocess starts, and never
adds an `auto` case, which would repeat the newest module's case. Tests that compile native
code for each module use `isa_params(compiled=True)` and `build_native`. Reuse
reference calculations while preserving scan points, trajectory lengths and accuracy
criteria. Give statistical tests a clear margin across several seeds, and state the sample
size and the margin in the docstring. Mark a test `slow` if it takes more than about 30 s on
a workstation.

Raw benchmark results, one-off experiments and finished benchmark drivers go to the
TurboMACE data store. This repository keeps only the Markdown reports in `bench/baselines/`
that `README.md` or `docs/` link to.
[Repository contents test](tests/bench/test_repository_contents.py)

Lean proofs about the code are kept in [mace-lean](https://github.com/osoulas/mace-lean/tree/main/turbomace),
which is not public. The proofs that were in this repository can still be read [in its history](https://github.com/SMTG-Bham/TurboMACE/tree/1d37e3a67/proofs).

Keep same-environment determinism checks exact. Historical trajectory comparisons need
fixed atom identities and a measured allowance for platform roundoff. When a scientific
change deliberately moves a reference value, explain the expected difference and review
the fixture diff. Resolve platform roundoff in the replay comparison and keep the engine's
accuracy gates intact. [MD and relaxation fixture provenance](tests/fixtures/ensembles_golden/README.md)

## Engineering rules

### 1. Speed first, at every stage

Correctness against the accuracy targets comes first. Among implementations that meet them,
choose the fastest measured on each backend. Use contiguous layouts, reuse buffers, and
keep per-step work in the engine behind a single binding call. Keep hot loops free of
per-call allocations and host–device synchronisation. Use splines on the default inference
path and the reference executor for validation. Record a temporary performance compromise as
`TODO(perf)` with its expected cost.

**Every engine PR reports wall time, atom-steps/s and peak memory. A slowdown above 3%
needs a justification.** Profile before and after the change. Run `TM_PROFILE=1` separately
from the benchmark because profiling disables CUDA graph replay. When comparing two
implementations, put them behind a switch and measure both on the affected backend.

Use an otherwise idle machine. Keep the hardware, model, precision, outputs, batch size,
thread count and timing scope fixed. This example uses the CPU suite. Run the first
command on the baseline build, then rebuild the candidate in the same environment.

```bash
python -m bench.suite run --config bench/configs/cpu.json --output bench/results/baseline.json --require-all
# On the candidate build
python -m bench.suite run --config bench/configs/cpu.json --output bench/results/candidate.json --require-all
python -m bench.suite compare bench/results/baseline.json bench/results/candidate.json
```

Keep both reports and the environment snapshot (`make snapshot`). The comparator needs the
provenance of each installed extension. For a manual editable build, run
`python build_tools/record_build.py --build-dir <build-directory>` against its actual CMake
build directory. `make bench-smoke` checks the pipeline. Use the configuration that exercises
your change for the performance comparison, and resolve skipped cases or incompatible
build records before drawing conclusions. [Benchmark suite](bench/README.md) ·
[Measurement guide](https://turbomace.readthedocs.io/en/latest/performance.html)

<a id="clean-room-rules"></a>

### 2. Clean-room provenance

Implement from the MACE and e3nn papers, the relevant method papers and TurboMACE's design
notes. Use the public mace-torch and e3nn model APIs for export, and mace-torch as a
numerical oracle in tests. Keep test-only comparison packages out of runtime dependencies.

Treat symmetrix, torch-sim internals, cuEquivariance and openEquivariance strictly as
black boxes. Do not read or copy their implementations. Public benchmarks and torch-sim's
public `ModelInterface` and neighbour-list signatures are available for comparisons and
integration. Keep any external clones outside this repository. For MD and relaxation,
derive the algorithms from the papers and compare against ASE and torch-sim through their
public APIs. PhaseFinder's `fastrelax.py` uses torch-sim internals and is outside the
permitted sources.

| Feature | Permitted source and use |
| --- | --- |
| metatrain and metatomic models | Use their public APIs (BSD-3-Clause) to read MACE checkpoints and archives at export time, and their predictions to check the result. |
| Alchemical mixing | Implement the formulation of Nam, Peng and Gómez-Bombarelli (arXiv:2404.10746). Use `learningmatter-mit/alchemical-mlip` (MIT) as a black-box test oracle. |
| MACEField | Use the paper by Martin, Ganose, Kapil, Li and Butler and the public `mace-field-torch` API (MIT) for export and reference predictions. |
| Polar phonon correction | Implement the method of Gonze and Lee, *Phys. Rev. B* **55**, 10355 (1997). Compare against the installed phonopy package (BSD-3-Clause) with its Gonze method selected. |
| D3 damping and MACELES | Use simple-dftd3 for D3 variants and `les` with mace-torch's `MACELES` for latent Ewald predictions as black-box test oracles. |

Use these packages only through the public interfaces listed above. Do not inspect or copy
their implementations to design TurboMACE code. Use pinned reference outputs when the
optional oracle is unavailable.

For MACEField, release 1.1.0's `MACEField-MH-1` is an approved test fixture. The approved
inspection checkpoints are `MACEField-MH-0-omat-dielectric` (1.0.2) and the v1.0
`MACE-field-dielectric`, `-ferroelectrics` and `-mp-0b3-medium-mh` models. Keep these
assets outside the repository and verify their published SHA-256 hashes.
[Foundation-model test](tests/parity/test_macefield_mh1.py)

The native D3/D4 component was explicitly migrated from Vanderfast. That exception is
specific to dispersion. Preserve its source licence, upstream revision, file hashes and
the provenance of its scientific data. [Pinned source record](cpp/dispersion/UPSTREAM.json) ·
[Third-party notices](THIRD_PARTY_NOTICES.md)

### 3. Accuracy

For exact-radial fp64 calculations, the absolute targets against mace-torch are
**1e-10 eV/atom** for interaction energy, **1e-9 eV/Å** for forces and **1e-10 eV/Å³**
for stress. For splines, report the achieved errors against the default targets of
**1e-6 eV/atom** and **1e-5 eV/Å**. Check every operator's backward pass against fp64
central finite differences.

Use the same structure, checkpoint, head and physical settings for the reference and
candidate. The synthetic CPU parity test scales its limits by the larger of one and the
reference magnitude for each quantity. Trained models and lower precisions have their
own test limits. `spline_tol` controls interpolation of the radial tables. [Accuracy and
validation](https://turbomace.readthedocs.io/en/latest/accuracy.html) · [Architecture parity tests](tests/qualification/test_q1_parity.py)

## Documentation

Document a change to a public API, backend, option, environment variable or fallback in
the same PR. Put usage in the relevant guide and defaults in the configuration reference.
When device support changes, edit the [capability registry](python/turbomace/_capabilities.py)
and replace the marked tables in the capability matrix with the output of
`python -m turbomace._capabilities`. Update the README, FAQ, changelog and benchmark
instructions where the behaviour they describe changes. Give new public Python functions
NumPy-style docstrings with their inputs, units and return values, and include them in the API reference.
[User guide](https://turbomace.readthedocs.io/en/latest/guide/) · [Configuration](https://turbomace.readthedocs.io/en/latest/reference/configuration.html) ·
[Backend capabilities](https://turbomace.readthedocs.io/en/latest/reference/capabilities.html) · [Python API](https://turbomace.readthedocs.io/en/latest/reference/api.html)

Build the manual with Python 3.12. The build treats warnings as errors and checks the
reference against public Python objects and methods.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Pull requests

Start a topic branch from `main` and keep unrelated formatting out of the diff. Use a
short, imperative commit subject. When a commit addresses an issue, end its subject with
`#<issue number>`. Keep one commit per issue where practical. Omit AI co-author and
“generated with” lines from commits, pull requests and issues.

In the PR, explain the problem, the change and how you checked it. Identify the backends
and precisions you ran, any relevant skips, and any change in predicted values or public
behaviour. For an engine change, include the before-and-after measurements from section 1.

Keep open work in GitHub issues, not in files in the repository. A measurement left for later goes
on the issue it follows up, or on a new issue if that one is closed. There is no `TODO.md`.

## Licence

TurboMACE's implementation and the migrated Vanderfast source are MIT licensed. The
distribution also ships dispersion tables and parameters covered by LGPL-3.0-or-later and
Apache-2.0. Preserve the applicable notices when changing those files.
[Licence](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
