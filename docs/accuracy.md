# Accuracy and validation

HIP topology-upload candidate #218 preserves the existing graph-version contract and synchronous host return. Focused native stand-ins check fresh equal-value host pointers, live positions/shifts, changed versions/counts/features/outputs, failure cleanup and release/path invalidation. Four real MI210 fp64/fp32×exact/spline lifecycle cases and the strict124 oracle/bitwise/default comparison also pass. Existing oracle tolerances remain unchanged; the minimal reversed-order graph/ASE confirmation also passes.

Resident ROCm first-order autograd (#251) uses the existing hand-written force VJP. Qualification
compares weighted batched gradients exactly with negative native forces and with central differences
of independent public MACE float64 energies, across fp64/fp32 and exact/spline modes. This avoids
treating fp32 energy quantization as a derivative; existing force accuracy gates remain unchanged.
All four MI210 cases pass; see the [scoped report](../bench/baselines/hip-autograd-2026-11/REPORT.md).

HIP multi-GPU inference qualification (#246, MI210-qualified) compares ordered per-system and per-atom outputs against one GPU across fp64/fp32, exact/spline and embedding models. Repeat results must remain exact for the same partition; cross-partition comparisons use the existing host-batch limits. MD stochastic seeds are outside this inference-only scope.

Cold HIP spline tests dispatch both engines before computing a single-device reference. Dynamic LibSci batched table evaluation is serialized after a direct, private-buffer concurrent CBLAS reproduction faulted on ARCHER2 LibSci 25.09. Cold trained-model two-engine preparation passes with four effective GNU OpenMP threads per dispatch worker; this workaround changes no numerical tolerances.
MI210 validation scope and measured costs: [integrated qualification report](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


MI210 receiver-tiling qualification (#214/#228/#230) compares all model heads in fp64/fp32 exact/spline against the existing host path and oracle without relaxing tolerances, and checks eager/lazy fixed-shape keep/replay equality, skewed sender gathers, tail/empty tiles, species changes and optional outputs. Host fault injection checks partial exact-weight uploads and same-object retry; separate physical GPU recovery evidence covers one calibrated fp64/exact case. Radeon and the outstanding #202 accuracy findings remain unqualified.
HIP host-dispersion #215 passes MI210 comparisons against independent HIP MACE plus CPU D3/D4 correction and combined CPU references. Checks cover both precisions/radial modes, energy/forces/virial/stress/per-atom outputs, ATM, charges, periodicity and cache/geometry changes. Existing oracle tolerances and #202 findings remain unchanged; Radeon remains unqualified.

TurboMACE computes the same model as mace-torch. This page says how close the results are, what is checked,
what the settings that trade accuracy for speed do, and which inputs are rejected with an error rather than
answered with a number.

The experimental HIP engine passed 30 native acceptance tests on ARCHER2's MI210 (`gfx90a`, wave64)
on 11 November 2026. The run used ROCm 6.3.4 (HIP compile/runtime 60342134), Python 3.11.7,
PyTorch 2.9.1+rocm6.3 and mace-torch 0.3.16. It covers all 24 synthetic model variants and their heads
in fp64/fp32 with exact/spline radial evaluation, optional outputs and ASE, finite-difference
force/stress checks, deterministic repeats/workspace release and empty/invalid graphs. The existing
acceptance tolerances were unchanged. This run does not qualify trained foundation models on HIP,
Radeon/wave32 execution or performance.

The ROCm resident cluster (#207/#217/#234/#233) passes MI210 parity, features/outputs, prepared graph
invalidation, stream/event ordering, delayed geometry errors and failure/release/teardown checks.
Final integration adds four cross-feature cases and a strict 124-case default regression comparison.
Warmed cached untiled submission is asynchronous in the measured scope; topology setup may block.
These results do not qualify Radeon. Existing
#202 trained-model tolerances/findings remain unchanged.

HIP checkpoint controls (#213) pass 24 MI210 native tests, covering all synthetic variants/heads,
both precisions/radial modes, optional outputs, exact repeats and release/recompute. Four calibrated
pressure cases additionally pass typed off/forced-checkpoint OOM, same-allocation automatic success,
exact same-model recovery and automatic decision refresh without resetting the property. Eight profile
workers retain exact off/on output hashes. The
[checkpoint report](../bench/baselines/hip-checkpoint-2026-11/REPORT.md) separates these gates from
the unchanged default-off warm124 gate. A 512 MiB reserve bounds this qualification; the earlier
zero-free-memory HSA process abort is retained and is outside Python typed-OOM recovery.

Run `python scripts/hip/validate.py` to repeat the HIP acceptance suite. The script requires a working
HIP extension, device and `mace.modules` import, so missing prerequisites cannot produce a passing
result through skipped tests. Compiler and host-only checks remain separate from GPU correctness.

HIP Vibrations qualification uses a synthetic constrained-water model on MI210 in all four
precision/radial modes. Hessians, squared frequencies, modes, constraints, rebatching and restart
pass the existing finite-displacement tolerances. This does not establish convergence of trained-model
frequencies. Failed displacements remain isolated to their parent input; unexpected runtime errors propagate.

HIP Phonons qualification uses a synthetic periodic carbon cell on MI210 in all four precision/radial
modes. Force constants, band squared frequencies, DOS normalization, acoustic correction, rebatching,
restart and failed-input isolation pass the existing finite-displacement tolerances. The supercell
embedding restrictions remain unchanged; trained-model displacement convergence remains unqualified.

HIP host batching has separate checks for chunked versus unchunked outputs, structure/atom order,
graph-level features, optional outputs, empty batches and allocation-error recovery. After OOM,
interleaved species groups and variable atom counts exercise restoration of system/atom order,
including a previously completed prefix. Host stand-ins
test retry control flow; native tests in `tests/backends/hip/test_hip_inference.py` are required to
qualify actual GPU execution. Changing a batch may change floating-point summation order, so it uses
the existing path tolerances; identical repeated batches retain the exact-output check.
The [MI210 host-workflow archive](../bench/baselines/hip-host-workflows-2026-11/REPORT.md) records
native tests and four real memory-pressure cases, covering fp64/fp32 and exact/spline evaluation.
Each pressure case checks typed allocation failure, species-grouped retry, single-structure failure
and recovery on the same model after external pressure is released. This does not qualify Radeon
or alter the trained-model accuracy limits.

The [trained-model investigation](../archive/reports/hip-foundation-2026-11.md) records 60 geometry/mode
cases on the same MI210 environment. OFF23 small passes all 20 selected cases; MP-0 and OMAT medium
pass fp64/exact but each fail seven spline/fp32 cases under the unchanged absolute limits below.
Five representative failures reproduce the same recorded error maxima on the original main HIP build;
four also exceed limits on CPU. The report retains every failure and the exact scope. #202 remains open.
Run `scripts/hip/qualify_foundation.py` with a trusted checkpoint and its SHA256 to reproduce these checks;
missing hardware and exact-radial fallback cannot produce a passing qualification.

The GNU-host spline preparation checks compare all coefficient bytes and the
stored-error/interval-cap diagnostics at one and four OpenMP threads, for double
and float table storage. Moving preparation to the host C++ compiler preserves
the existing accuracy gates; these native checks do not replace HIP numerical
qualification after a compiler change.
The 12 standalone original/new serial/OpenMP fixture comparisons were byte-identical;
they do not establish identity across compilers for every model. A richer seeded residual
fixture compiled with AMD Clang 24 and GNU 11 differed in 17,847 of 7,576,576 fp64
coefficients (maximum absolute difference 1.83e-15), with identical grid metadata and
reported sampled error. Residual, NonLinear and OMAT host-table hashes remain invariant
across one, four and sixteen threads within each compiler. Cross-compiler coefficient
and output differences are recorded explicitly; the existing oracle limits are unchanged.

The integrated MI210 run additionally passes 54 native tests, 108 cold workers and 36 host-table
probes. All tested ARCHER table metadata/coefficient bytes match old/new and 1/4/16 threads, with
zero measured coefficient delta and bit-identical paired outputs/CPU exact outputs. This does not
replace the separate compiler-rounding limitation above. See the
[qualification report](../bench/baselines/hip-host-tables-2026-11/REPORT.md) for unchanged gates and scope.

## How close to mace-torch

mace-torch in float64 is the reference. Backend qualification covers supported precisions and radial modes,
with the HIP scope recorded above. The wider suite includes trained foundation models (MACE-MP-0 medium,
MACE-OMAT-0 medium, MACE-OFF23 small and medium) and synthetic models covering every supported
architecture (see {doc}`guide/export`). Energies,
forces, stresses and per-atom energies are compared on periodic cells, triclinic cells shorter than the cutoff,
and molecules.

Earlier trained-model measurements (absolute; E per atom), not worst-case guarantees; the newer ARCHER2 exceptions are recorded above:

| Setting | Energy (eV/atom) | Forces (eV/Å) | Stress (eV/Å³) | Source of the difference |
| --- | --- | --- | --- | --- |
| fp64, `radial="exact"` (CPU, CUDA) | ~1e-15 | ~1e-14 | ~1e-15 | summation order only |
| fp64, `radial="spline"` (default) | 1e-10 | 3e-7 | 2e-9 | spline interpolation of the radial functions (`spline_tol=1e-7`) |
| fp32 (CPU, CUDA, Metal) | 1e-7 | 3e-6 | 1e-8 | float32 rounding through the network |
| fp32 with `model.engine.tf32 = True` (CUDA) | 5e-4 | 3e-3 | 4e-5 | TF32 tensor cores round matrix inputs to 10 bits |

The regression tests use these absolute tolerances. The unresolved ARCHER2 cases above exceed them; the limits remain unchanged:

| Precision | Energy (eV/atom) | Forces (eV/Å) | Stress (eV/Å³) | Per-atom energy (eV) |
| --- | --- | --- | --- | --- |
| fp64 (default splines) | 5e-10 | 1e-6 | 1e-8 | 5e-9 |
| fp32 | 5e-7 | 1e-5 | 5e-8 | 1e-5 |
| fp32 + TF32 | 2e-3 | 1e-2 | 2e-4 | 1e-2 |

For the energy, force and dynamics checks above, fp64 with splines closely matches mace-torch; fp32 is
the usual choice for MD and relaxations on GPUs; TF32 is opt-in and suited to screening. These force
tolerances do not establish Hessian or phonon accuracy; finite differences need separate convergence checks.

## The settings that affect accuracy

| Setting | Default | Effect |
| --- | --- | --- |
| `precision` | `"fp64"` | `"fp32"` runs the network in float32. Positions, forces and energies are still assembled in float64 (except resident Metal tensors, which are float32). |
| `radial` | `"spline"` | Splined radial functions. `"exact"` evaluates the radial network directly: slower, matches mace-torch to rounding (CPU and CUDA). |
| `spline_tol` | `1e-7` | Target error of the radial tables, relative to each column's maximum. Smaller means larger tables. Force errors scale roughly with it (`1e-10` gives about 1e-10 eV/Å). |
| `model.engine.tf32` | `False` | CUDA fp32 only: TF32 tensor cores for dense layers. |

If the tables cannot meet `spline_tol` (for example because of float32 rounding), they are still used and a
`TurboMACEWarning` says so. See {doc}`reference/configuration`.

## Other paths give the same numbers

- **CUDA and CPU** agree to about 1e-11 relative in fp64.
- **Batches, tiles, several GPUs.** Batching structures together, receiver tiling of large systems,
  {doc}`guide/multi-gpu` and {doc}`guide/large-systems` change only the summation order: about 1e-15
  relative in fp64 and 1e-6 in fp32.
- **Very large cells.** Positions, the neighbour search and the edge vectors are float64 on CUDA in both precisions,
  so fp32 does not lose accuracy far from the origin: a rattled 135-atom SrTiO3 cell replicated up to 25.0M atoms
  (a 668 Å cube) reproduces the small cell's forces within 4.0e-6 eV/Å and per-atom energies within 3.7e-6 eV at
  every size from 1.1M atoms, the atoms farthest from the origin no worse than the nearest (fp64: 1.9e-12 eV/Å at
  10.7M atoms).
- **LAMMPS** (`pair_style turbomace`) matches the Python API to the same level on 1, 2 and 4 MPI ranks.
- **Determinism.** Repeating a call gives identical bits on the CPU and on CUDA, including tiled runs.
  CPU arena planning and first-writer gradient overwrite also retain exact path
  comparisons. Bit identity across different compilers, architectures or math
  libraries is not assumed. Historical MD/relaxation recordings use fixed atom
  identities and a documented `1e-12` absolute/relative allowance for floating
  fields; their counts, flags and same-environment repeated/chunked runs remain
  exact (`tests/fixtures/ensembles_golden/README.md`). This does not change the
  engine-to-oracle accuracy targets above.
- **Invariances.** Translation, rotation, permutation and splitting a batch agree to 1e-11; wrapped and
  unwrapped coordinates give the same result.
- **Derivatives.** Forces and stresses are checked against finite differences of the energy, and MD runs
  conserve energy in NVE.
- **Tensor-core linears in fp32 (CUDA, `TM_LIN_TC`).** On graphs above 1280 atoms the linear layers use
  3xTF32 tensor-core products (not the opt-in `tf32` above). In dynamics they cannot be told apart from the
  cuBLAS fp32 path (#122; MACE-OMAT-0 medium, A100, job 61440783, forced on small systems with `TM_LIN_TC=1`
  against `TM_LIN_TC=0`, fp64 as the reference):

  | Check | cuBLAS fp32 | Tensor cores | fp64 |
  | --- | --- | --- | --- |
  | O2 dimer pulled 0.9-3.0 Å in 0.002 Å steps: largest deviation from fp64 | 3.3e-6 eV | 6.0e-6 eV | — |
  | same scan: point-to-point jitter of that deviation (std) | 5.7e-7 eV | 5.6e-7 eV | — |
  | One O of SrTiO3 (135 atoms) moved ±0.3 Å: largest deviation from fp64 | 1.0e-4 eV | 1.8e-4 eV | — |
  | same scan: jitter (std) | 1.5e-5 eV | 9.0e-6 eV | — |
  | NVE 30 ps, SrTiO3 135 atoms, 300 K, 1 fs, three replicas: drift (meV/atom/ps) | ≤1e-5 | ≤2e-5 | ≤1e-5 |
  | same runs: fluctuation of the conserved energy (std, meV/atom) | 0.0021-0.0025 | 0.0021-0.0025 | 0.0019-0.0027 |
  | Relaxation of SrTiO3 (320 atoms, rattled 0.05 Å, five seeds) to fmax 1e-3 eV/Å: FIRE steps | 338/248/241/317/469 | same | same |
  | same, L-BFGS steps | 131/101/114/128/119 | 130/102/115/128/118 | 133/103/124/131/118 |

  The tensor-core runs used the default kernel choice and `TM_LIN_TC2=1`, which gave the same bits; `k_lin_tc` does
  the same arithmetic as `k_lin_tc2` bit for bit (`test_lin_tc2_bit_identical`). The scans' jitter is the float32
  rounding of the total energy, which is the same size on both paths.

## Known limits

- **Chebyshev radial basis.** mace-torch does not differentiate its Chebyshev basis, so its forces miss the
  radial term. TurboMACE's forces are the true derivative and therefore differ from mace-torch's for such
  models.
- **Splines are not twice continuously differentiable.** Energies and forces are smooth to the table
  tolerance, but second derivatives (phonons by finite differences, Hessians) should be checked against
  `radial="exact"` or a displacement sweep. The {doc}`vibration and phonon classes <guide/vibrations>`
  retain the loaded model's precision and radial settings. ASE analysis does not remove force errors;
  smaller displacements can amplify them. Converge supercell size and DOS sampling separately.
- **Models that are discontinuous at the cutoff.** Some architectures (non-linear and attention blocks) can
  already jump at the cutoff in mace-torch; TurboMACE reproduces the model, jumps included.
- **Coordinates far from the origin.** Translating a structure by 1e9 Å moves forces by about 1e-7 eV/Å.
  Keep coordinates wrapped in long runs.
- **Coverage.** Multihead models, charge/spin embeddings, the NonLinear block and attention models are
  validated on synthetic models; trained checkpoints of these kinds have not all been run. Metal is validated
  on synthetic models in fp32.

## Inputs that raise an error

TurboMACE refuses inputs it cannot evaluate meaningfully instead of returning a wrong number. These are the
errors you can meet:

| Condition | Error |
| --- | --- |
| Invalid `device`, `radial` or `precision`; `device="mps"` (use `"metal"`); fp64 or `radial="exact"` on Metal | `ValueError` |
| An element the model was not trained on, in a structure or in `elements=` | `ValueError` |
| Coincident atoms (also with a periodic image), non-finite positions or cell, a singular periodic cell | `RuntimeError` |
| A charge/spin feature the model needs that is missing from `atoms.info` and has no default; non-finite or out-of-range feature values | `ValueError` |
| `radial=` or `spline_tol=` given to an adapter with an already loaded model that uses different values | `ValueError` |
| Second derivatives (`create_graph=True`, Hessians) through the torch op | `RuntimeError` |
| Tensors with the wrong dtype (`compute_torch`) | `TypeError` |
| Tensors on the wrong device, or with the wrong shape or system count | `ValueError` |
| Spline tables over the memory budget on Metal | `RuntimeError` |
| Invalid `relax`/`md` settings (non-positive `fmax` or `timestep`, negative `steps`, an ensemble given as a string, ...) | `ValueError`, before the run starts |
| A `.tmace` file written by a newer TurboMACE | `ValueError` |

After a geometry error the model stays usable. A CUDA out-of-memory error is raised as
`torch.cuda.OutOfMemoryError` and also leaves the model usable; `compute`, `relax` and `md` catch it
themselves and retry with smaller batches.

The default CUDA tensor interface (`compute_torch`) is asynchronous and trusts the geometry it is given;
pass `check_geometry=True` for the checks above (see {doc}`guide/compute`). `compute`, `compute_graph`,
the CPU and Metal always check.

## Check your own model

{doc}`guide/export` shows a ten-line comparison of a `.tmace` file with mace-torch on your own structures.
For simulations that depend on fine energy differences, compare a few structures with `radial="exact"` and
fp64 against the setting you plan to use.

Runtime preparation (#208/#220/#209) remains incomplete in draft279. Private helpers now snapshot resolved HIPRTC/COMGR/runtime providers, loaded ELF/build files and explicit extra compiler inputs; host-only loader/resource tests pass. Bounded per-engine memory caching deduplicates identical preparations even without disk, and earlier generic HIP errors propagate before optional recovery. An experimental generated CAdd forward path is available only with TM_HIP_RTC_ADD=1 and an absolute TM_HIP_RTC_LIBRARY; TM_JIT=0 disables it. Optional TM_HIP_RTC_CACHE must be absolute. Resource and actual-engine GPU/timing qualification remain pending. Generic HIP defaults are unchanged; see [preparation contracts](guide/hip-runtime-preparation.md) and the WIP handoff in docs/development.
