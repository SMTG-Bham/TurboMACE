# Accuracy and validation

Records cited as `bench/baselines/<set>/` or `archive/...` are in
[TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store) at that path.

HIP topology-upload candidate #218 preserves the existing graph-version contract and synchronous host return. Focused native stand-ins check fresh equal-value host pointers, live positions/shifts, changed versions/counts/features/outputs, failure cleanup and release/path invalidation. Four real MI210 fp64/fp32×exact/spline lifecycle cases and the strict124 oracle/bitwise/default comparison also pass. Existing oracle tolerances remain unchanged; the minimal reversed-order graph/ASE confirmation also passes.

Resident ROCm first-order autograd (#251) uses the existing hand-written force VJP. Qualification
compares weighted batched gradients exactly with negative native forces and with central differences
of independent public MACE float64 energies, across fp64/fp32 and exact/spline modes. This avoids
treating fp32 energy quantization as a derivative; existing force accuracy gates remain unchanged.
All four MI210 cases pass; see the [scoped report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-autograd-2026-11/REPORT.md).

HIP multi-GPU inference qualification (#246, MI210-qualified) compares ordered per-system and per-atom outputs against one GPU across fp64/fp32, exact/spline and embedding models. Repeat results must remain exact for the same partition; cross-partition comparisons use the existing host-batch limits. MD stochastic seeds are outside this inference-only scope.

Cold HIP spline tests dispatch both engines before computing a single-device reference. Dynamic LibSci batched table evaluation is serialized after a direct, private-buffer concurrent CBLAS reproduction faulted on ARCHER2 LibSci 25.09. Cold trained-model two-engine preparation passes with four effective GNU OpenMP threads per dispatch worker; this workaround changes no numerical tolerances.
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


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
[checkpoint report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) separates these gates from
the unchanged default-off warm124 gate. A 512 MiB reserve bounds this qualification; the earlier
zero-free-memory HSA process abort is retained and is outside Python typed-OOM recovery.

Run `python scripts/hip/validate.py` to repeat the HIP acceptance suite. The script requires a working
HIP extension, device and `mace.modules` import, so missing prerequisites cannot produce a passing
result through skipped tests. Compiler and host-only checks remain separate from GPU correctness.

The four required inference cases exercise logical HIP device 0. For a target-specific run, use
`python scripts/hip/validate.py --expected-gfx gfx942`. The runner checks the base architecture before
starting pytest. A target such as `gfx90a:xnack-` also requires that feature setting and allows additional
reported features. The output `environment.json` records the expected target, the full identity of device 0
under `qualification_device`, and the complete list of visible devices under `devices`.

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
The [MI210 host-workflow archive](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md) records
native tests and four real memory-pressure cases, covering fp64/fp32 and exact/spline evaluation.
Each pressure case checks typed allocation failure, species-grouped retry, single-structure failure
and recovery on the same model after external pressure is released. This does not qualify Radeon
or alter the trained-model accuracy limits.

The [trained-model investigation](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/archive/reports/hip-foundation-2026-11.md) records 60 geometry/mode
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
[qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md) for unchanged gates and scope.

## How close to mace-torch

mace-torch in float64 is the reference. Backend qualification covers supported precisions and radial modes,
with the HIP scope recorded above. The wider suite includes trained foundation models (MACE-MP-0 medium,
MACE-OMAT-0 medium, MACE-OFF23 small and medium) and synthetic models covering every supported
architecture (see {doc}`guide/export`). Energies,
forces, stresses and per-atom energies are compared on periodic cells, triclinic cells shorter than the cutoff,
and molecules.

To scan a trained short-range checkpoint across its cutoff, set `TM_QUAL_CHECKPOINT` to its local mace-torch file
and run `python -m pytest tests/qualification/test_q1_parity.py -k foundation_model_bond_scan`.
For a multihead checkpoint, `TM_QUAL_HEAD` selects a head by name (default: the first head).
The dimer and crowded scans compare all forces and energies against mace-torch and check the directed edge count
at every radius. The report records the energy and moving-atom force changes across the cutoff and the residual
of integrated force work plus endpoint energy change, including the source model's own residual on that grid.
CPU and CUDA exercise exact and spline fp64, and Metal exercises spline fp32 when available.
Set `TM_QUAL_DIR` to a different directory for each run to retain its JSON and Markdown reports.

On 27 November 2026 the CPU fp64 runs on `1d010914` covered 67 separations each for a dimer and a
four-atom environment. The directed edge counts matched mace-torch at every separation. The table gives the
largest absolute differences over both scans. Checkpoint identifiers are SHA-256 prefixes.

| Trained checkpoint | Radial mode | Energy (eV/atom) | Force component (eV/Å) |
| --- | --- | ---: | ---: |
| MACE-MP-0 small (`2ddb079cee0e`) | exact | 6.00e-15 | 8.53e-14 |
| MACE-MP-0 small | spline | 1.02e-9 | 3.63e-7 |
| MACE-OFF23 small (`165cce4cfec5`) | exact | 2.27e-13 | 2.84e-14 |
| MACE-OFF23 small | spline | 2.03e-10 | 8.46e-7 |

On 1 December 2026 Metal (spline fp32, M1 Max, `main` at `9cb1fa2c`) passed the same scans and the 64-atom
foundation test for the four checkpoints below, against mace-torch fp64 (`test_q1_parity.py -k foundation`: 8 passed
and 4 CUDA rows skipped per checkpoint). The scan columns are the largest differences over both scans; the fp32
bounds hold with at least 3.5x margin. Records: `bench/baselines/metal-m1max-2026-12-01/scans-488` in the data store.

| Trained checkpoint | Scan energy (eV/atom) | Scan force component (eV/Å) | 64-atom cell: energy (eV/atom) / force (eV/Å) / stress (eV/Å³) |
| --- | ---: | ---: | --- |
| MACE-MP-0 small (`2ddb079cee0e`) | 1.62e-6 | 1.11e-5 | 2.7e-7 / 1.2e-6 / 2.3e-8 |
| MACE-MP-0 medium (`01bfe2210013`) | 1.24e-6 | 1.24e-5 | 5.8e-8 / 6.6e-7 / 2.7e-9 |
| MACE-OMAT-0 medium (`d4b14be9afa2`) | 6.72e-7 | 9.20e-6 | 1.2e-7 / 9.9e-7 / 7.7e-9 |
| MACE-MPA-0 medium (`75428afe3a1d`) | 1.37e-6 | 1.26e-5 | 1.3e-7 / 6.2e-7 / 2.2e-9 |

With the MH-1, OMOL-0 and OFF23 rows below (#486), every checkpoint scanned on the CPU and CUDA has its Metal rows.

The trained MACE-MP-0 small CPU spline test also evaluated 64 displaced Si atoms on the
mace-torch neighbour graph. The absolute energy difference was 2.49e-9 eV/atom and the largest
force-component difference was 4.47e-7 eV/Å. Reproduce it with the same checkpoint and
`tests/qualification/test_q1_parity.py::test_spline_on_a_foundation_model`.

On 28 November 2026 the CUDA rows ran on an A100-PCIE-40GB (ASU Phoenix, `ls_dev` at `18d8bd9f`, CUDA 12.6). The
scans were the same, and the directed edge counts from the CUDA neighbour search matched mace-torch at every
separation. In the same job, the CPU rows reproduced the table above: spline to the digits shown, exact within
summation order (up to 7.22e-15 eV/atom and 8.53e-14 eV/Å). The MACE-OFF23 small file used there has another
SHA-256 (`73fe8a8eeb30`) but gave the same spline and exact errors as `165cce4cfec5` within summation order.

| Trained checkpoint | Radial mode | Energy (eV/atom) | Force component (eV/Å) |
| --- | --- | ---: | ---: |
| MACE-MP-0 small (`2ddb079cee0e`) | CUDA exact | 7.55e-15 | 7.11e-14 |
| MACE-MP-0 small | CUDA spline | 1.02e-9 | 3.63e-7 |
| MACE-OFF23 small (`73fe8a8eeb30`) | CUDA exact | 2.27e-13 | 2.66e-14 |
| MACE-OFF23 small | CUDA spline | 2.02e-10 | 8.45e-7 |
| MACE-MP-0 medium (`01bfe2210013`) | CUDA exact | 3.66e-15 | 7.11e-14 |
| MACE-MP-0 medium | CUDA spline | 9.30e-10 | 3.65e-7 |
| MACE-MP-0 medium | CPU exact | 5.88e-15 | 9.24e-14 |
| MACE-MP-0 medium | CPU spline | 9.30e-10 | 3.65e-7 |
| MACE-OMAT-0 medium (`d4b14be9afa2`) | CUDA exact | 3.11e-15 | 5.46e-14 |
| MACE-OMAT-0 medium | CUDA spline | 4.75e-10 | 8.47e-7 |
| MACE-OMAT-0 medium | CPU exact | 3.55e-15 | 5.68e-14 |
| MACE-OMAT-0 medium | CPU spline | 4.75e-10 | 8.49e-7 |
| MACE-MPA-0 medium (`75428afe3a1d`) | CUDA exact | 3.77e-15 | 7.82e-14 |
| MACE-MPA-0 medium | CUDA spline | 8.55e-11 | 3.02e-7 |
| MACE-MPA-0 medium | CPU exact | 3.00e-15 | 6.39e-14 |
| MACE-MPA-0 medium | CPU spline | 8.55e-11 | 3.02e-7 |
| MACE-MH-1, each of its six heads (`a522eb7f59c7`) | CUDA exact | 9.09e-13 | 8.53e-14 |
| MACE-MH-1, each of its six heads | CUDA spline | 3.67e-10 | 6.76e-7 |
| MACE-MH-1, each of its six heads | CPU exact | 9.09e-13 | 8.53e-14 |
| MACE-MH-1, each of its six heads | CPU spline | 3.67e-10 | 6.77e-7 |

MACE-MH-1 (NonLinear interaction blocks) was run once per head with `TM_QUAL_HEAD`. The rows give the largest
differences over the six heads (`matpes_r2scan`, `mp_pbe_refit_add`, `spice_wB97M`, `oc20_usemppbe`, `omol`,
`omat_pbe`).

`test_cuda_on_a_foundation_model` evaluates the 64-atom cell of the CPU spline test on CUDA. Carbon replaces
silicon for MACE-OFF23, which has no silicon. The test compares fp64 spline with mace-torch at the CPU test's
tolerance, and with the CPU engine on the same double table. It also compares fp32 with mace-torch. Results on
the A100 for MP-0 small, OFF23 small, MP-0 medium, OMAT-0 medium, MPA-0 medium and each of MACE-MH-1's six
heads:

- fp64 spline against mace-torch: up to 2.49e-9 eV/atom and 7.85e-7 eV/Å.
- fp64 against the CPU engine: at most 6.3e-13 relative.
- fp32 against mace-torch: up to 2.79e-7 eV/atom (OFF23's carbon energies are about 1000 eV/atom), 1.94e-6 eV/Å
  and 7.93e-8 eV/Å³.

Three trained multihead and embedding checkpoints pass the foundation tests of this set (the 64-atom cell and both
cutoff scans) on the CPU, CUDA and Metal (#486): MACE-MH-1 (each of its six heads, `a522eb7f59c7`), MACE-OMOL-0
extra-large (`9b64b4fd5153`) and MACE-OFF23 small (`165cce4cfec5`). Both MH-1 and OMOL-0 are built from NonLinear
interaction blocks; OMOL-0 also has the charge and spin embedding. Beyond the cell, they were also compared with
mace-torch fp64 on a diamond cell, ethanol (for OMOL-0 also its doublet cation) and a 96-atom water box, each
engine on mace-torch's neighbour graph. The largest differences were:

- **fp64, CPU and CUDA:** 1.1e-9 eV/atom and 7.9e-7 eV/Å, the two engines agreeing to two digits.
- **fp32, CUDA:** 2.8e-7 eV/atom and 4.4e-6 eV/Å.
- **fp32, CPU:** 6.2e-7 eV/atom and 5.3e-6 eV/Å.
- **fp32, Metal:** 6.1e-7 eV/atom and 8.4e-6 eV/Å.

On molecules, Metal's fp32 forces for MH-1 and OMOL-0 are larger than the CPU's (2-8x) and CUDA's (up to
11x). That is still well
inside the fp32 limits below.

The CUDA results come from the `ls_dev` branch (`dfcb174d`), and two of the commits they need are not on `main` yet:

- the CUDA foundation test `test_cuda_on_a_foundation_model` (`9d68113a`);
- the four-channel fp64 receiver fallback for 1024-channel layers (`b907f171`). Without it, every OMOL-0 fp64 call on
  CUDA that computes forces fails with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`.

The records are `bench/baselines/checkpoints-cuda-a100-80gb-2026-11-30` (A100-SXM4-80GB) and
`bench/baselines/checkpoints-metal-2026-11-29` (M1 Max).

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

Polar models (MACE-POLAR, {doc}`guide/polar`) are compared the same way on MACE-POLAR-1-S (NaCl, a charged
doublet cation, water in a field) and on synthetic `PolarMACE` models covering charges and dipoles, scalar and
vector field features, one and two field steps and both self-interaction flags, on a crystal (k-space), an open
molecule (real space), a slab with the dipole correction and a cell too small for any k-vector, each with its
own charge, spin and field. With `radial="exact"` the CPU and CUDA engines agree with mace-torch to about
1e-12 eV/atom, 2e-10 eV/Å and 3e-12 eV/Å³ in fp64 (rounding level; synthetic models reach 1000 eV per structure)
and to about 1e-7 eV/atom and 2e-6 eV/Å on MACE-POLAR-1-S in fp32; forces and stress also match central finite
differences of the energy. Per-atom energies of polar models include the electrostatic terms, so they sum to the
total energy but differ from mace-torch's `node_energy`, which leaves those terms out. The atomic charges, atomic
dipoles and total dipoles match mace-torch's `charges`, `density_coefficients` and `dipole` to about 1e-13 of
their magnitudes in fp64 and 1.2e-5 in fp32 on the synthetic models (CPU and CUDA), and on MACE-POLAR-1-S to
1e-15 e and 1e-14 e Å in fp64, 4e-7 e and 1e-6 e Å in fp32. Metal (fp32, spline radial; its polar ops run on
the host in float64 like the other engines') agrees with the CPU fp32 engine on the same graph to the fp32
targets and on the synthetic models with mace-torch to about 9e-6 of the energy per atom, 3e-5 of the largest
force and 9e-6 of the charges (relative to the magnitudes), as the CPU fp32 engine does (3e-6, 2e-5 and 8e-6).
On MACE-POLAR-1-S (#478, M1 Max) Metal agrees with mace-torch fp64 to 3.4e-7 eV/atom, 6.6e-6 eV/Å, 6e-8 eV/Å³,
7e-7 e and 8e-6 e Å, as the CPU fp32 engine does on the same structures (3.4e-7 eV/atom, 6.6e-6 eV/Å, 4e-7 e and
5e-6 e Å); `test_mace_polar_1` checks it under the CPU fp32 limits.

The 13 November PR #193 integration check exposed CPU fp32 rounding amplified by charge normalization,
including a 2.0814e-5 eV/atom error against the 2e-5 limit and differences between single and batched evaluation.
CPU polar models now keep readout/field linear-map weights and accumulation, node-MLP hidden layers and adjoints, and
`uvu` tensor-product channel/path sums in float64. Feature buffers remain fp32. This clears the original
checks without changing their limits, including native-neighbour batches with reordered/repeated systems
and workspace release. The portable and AVX2 CPU builds pass with both MKL and OpenBLAS (one/four threads);
CUDA also passes the polar checks, including MACE-POLAR-1-S in both precisions. A shared-input tensor-product
regression checks both derivative contributions against the independent autograd reference.

The wider accumulation costs 15–48% in four local MACE-POLAR-1-S CPU fp32 exact-mode workloads;
fp64 timings are similar to the previous implementation. Message-passing backbone linears retain fp32
arithmetic. The [measurement report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/cpu-polar-2026-11/REPORT.md) gives the timing,
throughput and memory changes. This is a correctness tradeoff, not a passing 3% performance gate.

The polar oracle requires mace-torch 0.3.17 and graph_longrange 0.4.4. CPU CI runs the ordinary suite on its
existing 0.3.16 pin, then installs these dependencies, requires a working oracle and runs the polar tests
explicitly; missing oracle dependencies can no longer produce a passing polar qualification through skips.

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
- **The CPU engine on macOS.** On Linux the CPU engine gives a structure the same bits whatever else is in its
  batch. On macOS it gives them to rounding only: Accelerate, the BLAS of the macOS builds (and of PyTorch's macOS
  wheels, which the PIMD normal-mode products use), rounds a row of a matrix product differently with the number of
  rows in the call, and clang on arm64 contracts multiply-adds to FMA (#480). On an M1 Max a structure batched and
  alone differ by about 1e-15 relative in fp64 and 1e-7 in fp32. The tests of batch independence compare to those
  tolerances there (`tests/support/tolerances.py`).
- **CUDA counts-only graph transitions.** `test_counts_graph_offload_switches_geometry_on_same_graph`
  in `tests/backends/cuda/test_cuda_tiling.py` checks an fp32 synthetic model through geometry modes
  `1 -> 0 -> 1 -> 0` with one prepared graph version. After offload planning materialises edges, subsequent
  calls drop and restore them; energies, forces and virials must match stored-edge runs bit for bit in each
  matching geometry mode. This checks the graph lifecycle on small systems, not production-scale capacity.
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

## Native simulation drivers

`tests/md/test_md_npt.py` compares mean pressure with a 2 GPa target using MACE-OMAT-0
medium in fp64 on SrTiO₃ at 300 K. Four independently initialized 40-atom walkers ran
6,000 steps of 1 fs on an RTX 4080 SUPER. The table uses steps after 1,500 and gives the
standard error across the four trajectory means. For masked MTK only the z axis fluctuates.

| Barostat | Mean pressure (GPa) | Standard error (GPa) |
| --- | ---: | ---: |
| Isotropic MTK | 1.999 | 0.001 |
| Full-cell MTK | 1.999 | 0.002 |
| Masked MTK (z pressure) | 1.992 | 0.004 |
| Langevin piston with GJF | 1.962 | 0.059 |
| Melchionna | 2.079 | 0.018 |
| Berendsen | 2.018 | 0.005 |

The isotropic and anisotropic stochastic cell-rescaling tests also passed on the same GPU
with four 135-atom runs per method. The charged-potential tests compare Ewald and PME
with the rocksalt Madelung energy, and check forces and triclinic strain derivatives by
finite differences. The two-site swap test checks uphill acceptance against exp(−ΔE/kBT).

The original distributed ensemble and optimiser matrix passed with eight ranks on two
A100 GPUs. Later tests cover linear cell filters and contour checkpoints on two ranks.
[Distributed ensemble results](https://github.com/SMTG-Bham/TurboMACE/pull/50) ·
[Filter and contour results](https://github.com/SMTG-Bham/TurboMACE/pull/436)

On the RTX 4080 SUPER, two ranks sharing the GPU reproduced single-device constrained NVT,
NPT and fixed-atom relaxation. The test constructs only the bond-distance rows it uses.

## Path-integral MD

An eight-step fixed-cell MACE-OFF23 small run of periodic H₂O at 300 K compared P = 32 i-PI 3.3.1
frames with TurboMACE on identical coordinates. At steps 4 and 8, the pressure agreed within
0.0003 GPa after replacing i-PI’s instantaneous centroid kinetic energy by its thermal mean.
All six components of one hydrogen’s kinetic tensor agreed within 0.004 meV. Its TD isotope
log weight and direct substitution weight at a mass ratio of 1.1 agreed within 0.1%. With oxygen
fixed, all 32 oxygen beads remained stationary and the hydrogen tensor and isotope checks passed
again. This checks the estimators independently of equilibration. Reproduce with
`tests/pimd/test_pimd_ipi.py -k estimators_on_ipi_paths`, setting `TM_IPI` and `TM_PIMD_MODEL`.

Independent TurboMACE and i-PI 3.3.1 runs of one isolated MACE-OFF23 small water molecule
also compared the hydrogen kinetic tensor in the rotating H–O–H frame. Each run used four beads at
300 K for 1,200 steps of 0.4 fs, discarding the first 120 fs. In meV, the three diagonal means
were 42.97 ± 2.46, 21.47 ± 1.48 and 12.25 ± 0.75 in TurboMACE and
47.83 ± 2.57, 23.82 ± 1.48 and 12.77 ± 0.60 in i-PI. All six components agreed within 1.5
combined standard errors, accounting for autocorrelation separately in each run.
Reproduce with `tests/pimd/test_pimd_ipi.py -k water_tensor_in_independent` and the same environment variables.

With four water molecules and four beads (MACE-OFF23 small, CPU fp64, one thread), `bench.pimd` measured
4.81 ms/step without stress and 4.89 ms/step with `--log-stress`, best of three 32-step runs after four
warm-up steps. On an RTX 4080 SUPER, 16 waters and 16 beads took 1.24 ms/step without stress and
1.29 ms/step with stress in fp32. The PIMD guide gives the timing protocol.

For four periodic waters at 1 g/cm³ and 300 K, independent 32-bead trajectories gave a pressure
of −1.291 ± 0.154 GPa with TurboMACE and −1.037 ± 0.203 GPa with i-PI. The comparison integrates
out i-PI's centroid momentum. Each trajectory used 384 steps of 0.4 fs and discarded the first
51.2 fs. The means differ by one combined standard error. The small cell and short trajectories
limit conclusions about bulk water. Reproduce with
`tests/pimd/test_pimd_ipi.py -k periodic_water_pressure_in_independent`.

A separate trained-model checkpoint check used the Cu(100)/H example, MACE-MP-0 medium in CPU fp64,
a 2×2 four-layer slab (17 atoms, eight fixed), P = 2, 300 K and 40 steps of 0.25 fs. Restarting at
step 20 reproduced the uninterrupted final coordinates and logged kinetic energies bit for bit.
The fixed atoms’ bead spread was zero.

Independent constrained sampling also agrees with i-PI's `fixatoms` for two hydrogens
in a 2 eV/Å² harmonic trap, one fixed and one mobile. The four-bead runs at 300 K
retained 2.4 ps after 0.8 ps of equilibration. For the mobile atom, TurboMACE and i-PI
gave potential energies of 63.95 ± 2.46 and 65.48 ± 2.28 meV, and centroid-virial
kinetic energies of 66.93 ± 0.79 and 66.69 ± 0.92 meV. Each uncertainty accounts
for serial correlation. Reproduce with `TM_IPI` set and
`tests/pimd/test_pimd_ipi.py -k fixed_atoms_in_independent`.

The opt-in shared centroid neighbour search (`TM_PIMD_CENTROID=1`, #138) preserves the ordinary Verlet-skin
coverage by adding twice the maximum bead spread to the centroid search radius. Tests compare CPU/CUDA fp64
and fp32 energies, forces and strain derivatives with per-bead searches on mixed periodic/isolated walkers,
including microbatches and workspace release. Independent edge-set checks cover centroid motion and growing
bead spread while reusing lists; CUDA allocation retries and coincident-centroid fallback are also checked.
The physical force pairs agree; floating-point summation order can differ between strategies.

`turbomace.pimd` ({doc}`guide/pimd`) reuses the force evaluation above, one engine system per bead, so its forces
are as accurate as any other call. The tests check that batched, microbatched and per-bead evaluation agree to
1e-10, and that CUDA with and without receiver tiles agrees with the CPU engine. Its sampling is checked against
exact results and against i-PI:

| Check | Result |
| --- | --- |
| Harmonic trap, P = 1, 4, 16 (128 hydrogens at 300 K, `beta hbar omega = 2.5`) | Exact finite-P bead variance, potential, centroid-virial and primitive kinetic energies, total energy, centroid variance and radius of gyration within the 2-4% test tolerances |
| Deuterium by `masses={"H": 2.014}` | Exact finite-P kinetic energy of mass 2.014 within 2.5% |
| H and D in one walker (`kinetic_cv_atoms`), P = 8 | Each isotope's exact finite-P kinetic energy within 2.5% |
| Isotope FEP (`isotope_fep`), trap, 2 H -> D, P = 8, 8 replicas of 2 ps | Within 4 standard errors (0.1%) of the exact finite-P value and of TI; P = 1 classical exactly |
| Liquid-vapour D/H fractionation of water (`examples/pimd/water_fractionation.py`, MACE-OFF23 small, P = 32, 32 molecules, 298 K, FEP per site) | `1000 ln alpha` = 95 +- 10 against 76 from experiment (Horita and Wesolowski 1994): sign and magnitude; P and box-size convergence not checked |
| Isotope TI (`isotope_free_energy`), trap, 4 of 8 H -> D, P = 8, 3 points x 6 replicas, 8000 steps | F(m1) - F(m0) = -0.14344 +- 0.00009 eV (exact -0.14360; classical term -0.10737), quantum excess -0.03608 eV (exact -0.03623) |
| P = 1, no thermostat | ASE `VelocityVerlet` to 1e-10 Å |
| RPMD and TRPMD, harmonic trap, P = 8, 48 trajectories | Centroid `<x x(t)>` and `<v v(t)>` follow `cos(omega t)` within 4 standard errors at every lag (about 4% at `t = 0`); TRPMD centroids equal RPMD's |
| RPMD, quartic `x^4/4` (Craig and Manolopoulos 2004), beta = 1 (P = 8) and 8 (P = 32), 64 trajectories | `C_xx(0)` 0.608 +- 0.010 and 0.1057 +- 0.0020 (exact DVR 0.6160 and 0.1047); within 3% of `C(0)` up to `t = 1.5`; at beta = 1 the amplitude decays after `t ~ 4` (exact does not) |
| TRPMD power spectrum, harmonic trap, P = 8, 32 trajectories of 400 fs (`spectrum`, #141) | Line at the trap frequency (519 cm^-1) within half the 1/t_max resolution; area `kB T / m` within 10% |
| TRPMD against classical power spectrum of liquid water (`examples/pimd/water_spectra.py`, MACE-OFF23 small, P = 32, 32 molecules, 298 K, 8 x 2 ps) | O-H stretch red-shifted by 129 +- 15 cm^-1 (maximum, 3657 -> 3528) and 140 +- 6 cm^-1 (band mean); q-TIP4P/F gives about 50 cm^-1 (Rossi et al. 2014) |
| RPMD rate, symmetric Eckart barrier (H, V0 = 0.425 eV, a = 0.388 Å, crossover 283 K) | k_RPMD / k_exact = 0.97 at 600 K (P = 16) and 0.77 at 200 K (P = 48); exact / classical TST = 1.5 and 113; one bead gives classical TST |
| RPMD QTST, bound reactant, double well (H, V0 = 0.25 eV, 300 K) | One bead: classical TST; P = 32: centroid barrier 0.175 eV (classical 0.25), k_QTST 15.6 +- 0.8 times classical TST |
| RPMD QTST along a `DistanceCV`, harmonic traps (centroids exactly Gaussian at any P), P = 2, 300 K | O-H distance: mean force within 4.5 standard errors of `-kB T r / s^2 + 2 kB T / r` at 11 nodes (the Jacobian term over 10 standard errors at each), k_QTST equal to the exact value within 4 standard errors; bond-distance difference `r_OH - r_HN` with an off-axis H trap: `<Z^(-1/2)>` in the constrained runs equals `1/<Z^(1/2)>` of the exact density within 2% (it changes by 36% along `s`), and the profile to `s = 0.9` and k_QTST match a Monte Carlo reference (slow) |
| Constant `H_P` | Fluctuation of `H_P` scales with `dt^2` |
| Cayley free ring step (#139), harmonic trap, P = 32, 1 fs | Exact finite-P potential and `K_cv` within 2.5%; the step keeps each mode's energy to 1e-12 |
| Cayley vs exact free ring step, water (MACE-OFF23 small), P = 32, 300 K, PILE (tau 50 fs), 16 walkers x 2 ps, A100 | `K_cv` (eV): 0.3514 +- 0.0008 at 0.25 fs (exact step); exact / Cayley 0.3557 / 0.3537 at 0.5 fs, 0.3707 / 0.3661 at 0.75 fs, 0.3946 / 0.3814 at 1.0 fs; at 1.25 fs the exact step diverges, Cayley gives 0.4023 +- 0.0011 |
| The same at constant `H_P`, 8 walkers x 500 fs | Drift of `H_P` (eV/ps per molecule), exact / Cayley: -0.014 / +0.0004 at 0.25 fs, -0.14 / +0.05 at 0.5 fs, +6.8 / +3.6 at 0.75 fs; at 1.0 fs the exact step diverges, Cayley drifts +16 |
| BCOCB splitting with the Cayley step (#139), harmonic trap, P = 32, 2 fs | Exact finite-P potential and `K_cv` within 2.5%; NVE identical to OBABO to rounding; CUDA follows the CPU engine |
| Cayley + BCOCB vs exact + OBABO at 0.25 fs, water molecule (MACE-OFF23 small), P = 32, 300 K, PILE (tau 50 fs), 32 walkers x 2 ps, A100 | `K_cv` 0.3506 +- 0.0004 eV at the reference; BCOCB -0.1% (0.5 fs), +0.2% (0.75 fs), +0.7% (1.0 fs), +1.6% (1.25 fs); Cayley with OBABO +1.6%, +4.2%, +8.7%, +14.7%; the potential follows (BCOCB within errors to 0.75 fs) |
| RPMD with the Cayley step vs the exact step, same water, 32 trajectories of 250 fs at 0.25 and 0.5 fs | Centroid velocity and position autocorrelations within errors at every lag (largest deviation 0.4 standard errors) |
| i-PI 3.3.1, trap, P = 8 | K_cv 0.22572 +- 0.00024 eV (exact 0.22575; i-PI 0.22430 +- 0.00069), potential 0.2240 +- 0.0016 eV (i-PI 0.2246 +- 0.0065) |
| i-PI 3.3.1 served by four `turbomace-ipi` clients (#145), water, MACE-OFF23 small, P = 32, 300 K | K_cv 0.3519 +- 0.0007 eV (i-PI 0.3545 +- 0.0021; classical 3N kT/2 = 0.116), potential -2080.8375 +- 0.0012 eV (i-PI -2080.8327 +- 0.0036); i-PI's step-0 potential is the model energy to 1e-7 (the unit constants). At P = 16 through ASE's calculator: K_cv 0.3288 +- 0.0008 eV (i-PI 0.3281 +- 0.0022) |

Umbrella analysis (`turbomace.pimd.free_energy_profile`): on exact samples of 17 harmonic windows over a double well
(0.12 eV barrier), MBAR and WHAM recover the analytic profile to better than 0.01 eV, and the bootstrap errors cover
the deviations. MBAR's window free energies equal pymbar 4.0.3's to 1e-6. The statistical inefficiency of an AR(1)
series is within 10% of `(1 + phi)/(1 - phi)`.

### Liquid water

`examples/pimd/liquid_water.py` (#146) runs 32 water molecules at 1 g/cm^3 and 300 K (box 9.856 A, built and relaxed
for 2 ps by classical Langevin MD with the same model) with MACE-OFF23 small in fp64 (exported with
`turbomace-export`, mace-torch 0.3.16), PILE (centroid tau 100 fs), `init="classical"`, 8 walkers of 5 ps each,
the first ps discarded; errors are correlation-aware standard errors over the walkers. Main 71bf968 on an A100 80 GB
PCIe (ASU Phoenix), 16 November 2026 (#368); the raw results, with the RDFs, are in
`bench/baselines/pimd-a100-80gb-2026-11-16/`. Bead-steps/s is the whole run (8 walkers, P beads, steps over wall
time, including the model's warm-up and the frames), with the GPU 98-100% busy. The first run, on an A100 40 GB with
the code of 11 November (`bench/baselines/pimd-water-2026-11/`), gave the same kinetic energies and peaks within
0.2 meV and 0.05.

| Run | K_cv per H (D) atom (meV) | K_cv per O atom (meV) | g_OO first peak (A, height) | g_OH intermolecular (A, height) | g_HH (A, height) | bead-steps/s |
| --- | --- | --- | --- | --- | --- | --- |
| Classical (P = 1), 0.25 fs | 38.8 (`3 kB T / 2`) | 38.8 | 2.77, 2.76 | 1.88, 1.27 | 2.38, 1.42 | 4,596 |
| P = 32, 0.25 fs | 154.8 +- 0.1 | 54.7 +- 0.1 | 2.82, 2.61 | 1.86, 1.12 | 2.40, 1.31 | 9,893 |
| P = 64, 0.25 fs | 157.9 +- 0.1 | 55.2 +- 0.1 | 2.80, 2.66 | 1.86, 1.14 | 2.40, 1.32 | 10,200 |
| P = 32, 0.5 fs | 157.4 +- 0.1 | 55.1 +- 0.1 | 2.80, 2.66 | 1.84, 1.15 | 2.38, 1.32 | 9,789 |
| D2O, P = 32, 0.25 fs | 114.6 +- 0.1 | 58.8 +- 0.1 | 2.80, 2.67 | 1.86, 1.20 | 2.35, 1.35 | 9,787 |

- **Kinetic energies.** Deep inelastic neutron scattering gives 143 +- 3 meV per proton at 300 K and 1 bar (Pantalei
  et al., Phys. Rev. Lett. 100, 177801 (2008), Table I). PIMD with q-TIP4P/F gives 14.28 kJ/mol (148 meV) per H and
  5.04 kJ/mol (52 meV) per O at 270 K (Ramirez and Herrero, arXiv:1108.2145, Table 1). MACE-OFF23 small gives
  154.8 meV at P = 32 and 157.9 meV at P = 64; extrapolated as `1/P^2`, about 159 meV, 11% above experiment and 7%
  above q-TIP4P/F (at 270 K). The O value, 55 meV, is close to q-TIP4P/F's.
- **Convergence.** P = 32 is 2.0% below P = 64 for H (0.8% for O); 0.5 fs raises K_H by 1.7% against 0.25 fs; five
  ps per walker give 0.1 meV errors (the run length is not the limit).
- **Structure.** Quantum nuclei soften the liquid: the first O-O peak falls from 2.76 to 2.61-2.66 and moves out by
  0.03-0.05 A, and the H-bond (intermolecular O-H) peak falls from 1.27 to 1.12-1.15. The quantum RDFs are from the beads
  (each imaginary-time slice with itself); the 32-molecule box limits them to r < 4.9 A.
- **Isotope effect.** D2O is more structured than H2O (O-O peak 2.67 against 2.61, H-bond peak 1.20 against 1.12), D
  has 26% less kinetic energy than H, and O gains 4 meV in D2O (a heavier partner gives O a larger share of the
  stretch and bend zero-point motion).
- **Cost and i-PI.** P = 32 runs 9,893 bead-steps/s (0.95 M atom-steps/s, fp64), so K_H to 0.1 meV takes about 9
  GPU-minutes (8 walkers of 5 ps in 518 s). `python -m bench.pimd_ipi` (#368) runs i-PI 3.3.1 served by
  `turbomace-ipi` clients and `turbomace.pimd` in the same job on 32 waters (`--system box`: on a grid, not the
  relaxed box), P = 32, fp64. i-PI reaches 394 bead evaluations/s with one GPU client, 439 with four and 224 with four
  CPU clients (two threads each). `turbomace.pimd` reaches 6,364 with one walker and 8,563 with eight, about 20 times
  the best i-PI rate (`ipi-box.json` in the same set). The 11 November figures (92, 160 and 85 bead evaluations/s,
  "55 times") had no archived record and are replaced.

The i-PI comparison is `tests/pimd/test_pimd_ipi.py` (slow, `TM_IPI`). i-PI is a black box: its XML input, its
executable and ASE's socket client with an ASE calculator of the same potential (for water, `turbomace-ipi`). Averages are compared with
correlation-aware errors.

### Takahashi-Imada reweighting

`examples/pimd/water_ti.py` (#136) runs the liquid-water box above (32 molecules, MACE-OFF23 small fp64, 300 K, PILE,
0.25 fs, 8 walkers of 2 ps, the first 0.5 ps discarded) at P = 8, 16 and 64. It compares the Takahashi-Imada (TI)
estimators (`mean(..., reweight="ti")`) with the plain ones. Same machine and session as the table above; raw
results in `bench/baselines/pimd-a100-80gb-2026-11-16/water_ti.json`. Differences from plain P = 64 are in meV per
molecule (plain P = 64: potential -2,081,265.3 +- 1.1, centroid-virial kinetic 371.1 +- 0.1, total -2,080,894.2 +-
1.1):

| Estimator | P = 8, plain | P = 8, TI | P = 16, plain | P = 16, TI |
| --- | --- | --- | --- | --- |
| Potential | -67.6 +- 1.8 | +6.1 +- 1.4 | -23.4 +- 1.5 | +3.5 +- 1.3 |
| Kinetic (plain: centroid virial; TI: primitive) | -75.9 +- 0.2 | -15.5 +- 2.7 | -27.0 +- 0.1 | -4.2 +- 0.9 |
| Total | -143.4 +- 1.7 | -9.3 +- 2.8 | -50.4 +- 1.4 | -0.7 +- 1.4 |
| Effective sample fraction of the weights | | 0.001-0.011 | | 0.11-0.20 |

- **P = 16:** against the `1/P^2` extrapolation of plain P = 16 and 64 (potential -2,081,263.7, kinetic 372.9,
  total -2,080,890.8), plain P = 16 is 25, 29 and 54 meV per molecule off, and TI is:
  - +1.9 +- 1.3 for the potential, so it agrees;
  - -6.0 for the kinetic energy and -4.1 for the total. 4.4 meV of that is the primitive estimator's own timestep
    bias at 0.25 fs, which enters the TI primitive kinetic and total energies shown in the table. The plain primitive estimator falls below the
    centroid-virial one by 1.0, 4.4 and 18.6 meV at P = 8, 16 and 64.
  The fourth-order virial kinetic estimate reconstructed from these archived means is 371.28 meV per
  molecule at P = 16, compared with 371.08 for the plain P = 64 reference. The archive lacks the
  row-level covariance needed for an error bar on that difference. The P = 16 TI potential lies
  3.52 ± 1.25 meV per molecule above the P = 64 reference (one standard error).
  TI's total at P = 16 matches plain P = 64 within errors, but partly by coincidence: plain P = 64 is still 3.4 meV
  below the limit.
- **P = 8:** the weights collapse. A few frames carry each walker's average (effective sample fraction 0.001-0.011),
  so the TI numbers and their errors are not reliable, and `mean` warns (below 0.1).
- **System size:** the spread of `beta dV` grows with the number of molecules. Effective sample fraction (mean over 8
  walkers of 0.5 ps; with about 500 rows per walker, it cannot fall below 0.002):

  | Molecules | 1 | 8 | 32 | 64 |
  | --- | --- | --- | --- | --- |
  | P = 8 | 0.62 | 0.049 | 0.008 | 0.006 |
  | P = 16 | 0.94 | 0.61 | 0.13 | 0.062 |

  `dV` is 65-69 meV per molecule at P = 8 and 21-23 at P = 16; its standard deviation per molecule falls as
  `1/sqrt(molecules)`, while `beta` times its spread over the whole walker grows as `sqrt(molecules)`.
  For liquid water, TI reweighting pays at P = 16 up to a few tens of molecules per walker. At P = 8, or for larger
  boxes, more beads cost less than the lost samples, as Ceriotti et al. (Proc. R. Soc. A 468, 2 (2012)) found.

## Known limits

- **Chebyshev radial basis.** mace-torch does not differentiate its Chebyshev basis, so its forces miss the
  radial term. TurboMACE's forces are the true derivative and therefore differ from mace-torch's for such
  models.
- **Splines are not twice continuously differentiable.** Energies and forces are smooth to the table
  tolerance, but second derivatives (phonons by finite differences, Hessians) should be checked against
  `radial="exact"` or a displacement sweep. The {doc}`vibration and phonon classes <guide/vibrations>`
  retain the loaded model's precision and radial settings. ASE analysis does not remove force errors;
  smaller displacements can amplify them. Converge supercell size and DOS sampling separately.
- **Stress of cells with an open axis differs from mace-torch's** (#552). For a slab, wire or molecule in a box
  with a cell of positive volume, TurboMACE reports the virial over that cell's volume, which does not change
  under a rigid shift of the atoms. mace-torch divides by the volume its neighbour search extends along open
  axes, which follows the atoms, so the two differ by the ratio of the volumes. Energies, forces and virials
  (`dE/dstrain`) agree; `tests/interfaces/test_open_axis_stress.py` checks the stress against finite
  differences of the energy under strain.
- **Models that are discontinuous at the cutoff.** Some architectures (non-linear and attention blocks) can
  already jump at the cutoff in mace-torch; TurboMACE reproduces the model, jumps included.
- **Open-boundary polar models with l = 1 multipoles are not exactly rotationally invariant** (#386). For
  `pbc=False`, the real-space electrostatics treat each l = 1 multipole as point charges displaced by a small
  `delta` along fixed lab-frame axes (`rs_charges` in `cpp/src/polar_common.hpp`). The truncation error of
  that finite offset depends on the molecule's orientation. TurboMACE copies this formulation from
  graph_longrange, so it matches mace-torch and inherits the same error. Upstream (ACEsuit/mace#1719)
  measures 2.2 meV in energy and up to 2.5 meV/Å in forces for SO2 rotated by 157 degrees with MACE-POLAR-1-M,
  and 1.1 meV with -L. `tests/parity/test_polar_rotation.py` rotates SO2, water and an ethanol cation four
  ways with all three checkpoints (job 62225220, fp64, CPU and A100). The largest changes are 4.3 meV in energy
  and 12 meV/Å in forces with -M (ethanol cation), 3.2 meV and 9.3 meV/Å with -L, and 3e-8 eV and 1e-7 eV/Å
  with -S. All three have l = 1 multipoles, but -S's error is negligible. TurboMACE's errors equal mace-torch's
  to 3e-11 eV, and the test fails if mace-torch's errors change. A NaCl crystal rotated together with its cell is
  invariant to 1e-10 eV/Å, because the k-space path treats l = 1 analytically. TurboMACE will follow when
  upstream switches to an analytic l = 1 real-space evaluation.
- **Polar models trained with pair repulsion** (#384). Mace-torch through 0.3.17 omits ZBL from the
  `PolarMACE` energy (ACEsuit/mace#1776). TurboMACE matches that convention by default. For checkpoints
  trained with ACEsuit/mace#1799, use `export_model(..., polar_pair_repulsion=True)` to include scaled ZBL.
  The export warns in both cases ({doc}`guide/polar`). With two atoms inside the ZBL cutoff, the choice can
  shift the energy by several eV. The released MACE-POLAR-1-S, -M and -L checkpoints have no pair repulsion.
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
| Invalid `device`, `radial` or `precision`; `device="mps"` (use `"metal"`); fp64 on Metal | `ValueError` |
| An element the model was not trained on, in a structure or in `elements=` | `ValueError` |
| Coincident atoms (also with a periodic image), non-finite positions or cell, a singular periodic cell (a partially periodic cell may be singular along its non-periodic directions, #490, except for D4 and polar k-space sums) | `RuntimeError` |
| A charge/spin feature the model needs that is missing from `atoms.info` and has no default; non-finite or out-of-range feature values | `ValueError` |
| `radial=` or `spline_tol=` given to an adapter with an already loaded model that uses different values | `ValueError` |
| Second derivatives (`create_graph=True`, Hessians) through the torch op of a model that is not CPU float64 `radial="exact"` (use `turbomace.training`) | `RuntimeError` |
| Tensors with the wrong dtype (`compute_torch`) | `TypeError` |
| Tensors on the wrong device, or with the wrong shape or system count | `ValueError` |
| Invalid `relax`/`md` settings (non-positive `fmax` or `timestep`, negative `steps`, an ensemble given as a string, ...) | `ValueError`, before the run starts |
| A `.tmace` file written by a newer TurboMACE | `ValueError` |
| A polar model without `cells` and `pbc`, non-finite charge, spin or field; a periodic system under `pbc_handling="molecule_in_box"` | `ValueError` |
| A polar model with an external field under `domains=` | `NotImplementedError` |
| A polar model in `pair_style turbomace` with `turbomace/kk` or with per-atom virials; on the CPU or Metal engine on more than one rank; in a box not periodic in all three directions, or with an `efield`, on more than one rank | LAMMPS error |

After a geometry error the model stays usable. A CUDA out-of-memory error is raised as
`torch.cuda.OutOfMemoryError` and also leaves the model usable; `compute`, `relax` and `md` catch it
themselves and retry with smaller batches. The next call chooses its memory plan (receiver tiles, host
offload, checkpointing) from the memory free at that call, as a freshly loaded model does, so once the
memory is free again it gives a fresh model's results bit for bit and at its speed.

The same holds for other failures in the middle of a call (#490). A failed call is rolled back: the CUDA engine drops
its graph, graph version, prepared tables, captured CUDA graph and memory plan (the buffers it grew are kept), the CPU
engine its graph when a rebuild failed part way, so the next call rebuilds them as a freshly loaded model would. Not
the previous graph is restored, but a fresh one is built: the results then equal a fresh model's bit for bit. This
covers CUDA runtime errors other than out of memory (an invalid argument, a failed graph launch), cuBLAS errors, host
allocation failures (`MemoryError`) and rejected inputs; a failed NVRTC compile is not an error at all (the generic
kernels run instead). A failed `set_halo` (domain decomposition) leaves no halo: the next evaluation raises a
`RuntimeError` until `set_halo` succeeds or `clear_halo` is called.

Only a sticky CUDA error makes a CUDA model unusable: a kernel fault such as an illegal memory access, a failed
launch, a device-side assert or an uncorrectable ECC error. It loses the CUDA context of the whole process (every later
CUDA call fails, PyTorch's too), and only a new process recovers; reloading the model in the same process does not.
The error says so (`... start a new process ...`), and every later call of that model raises
`RuntimeError: CUDA engine is unusable: ...`. The engine also treats any CUDA error after which CUDA still fails once
the call is rolled back as sticky. The checks run only after a failure: a successful call does no extra work.

The default CUDA tensor interface (`compute_torch`) is asynchronous and trusts the geometry it is given;
pass `check_geometry=True` for the checks above (see {doc}`guide/compute`). `compute`, `compute_graph`,
the CPU and Metal always check.

## Check your own model

{doc}`guide/export` shows a ten-line comparison of a `.tmace` file with mace-torch on your own structures.
For simulations that depend on fine energy differences, compare a few structures with `radial="exact"` and
fp64 against the setting you plan to use.

Experimental HIP runtime compilation and graph replay (#208/#220/#209) have local compiler, ownership and failure-path tests only. GPU acceptance must verify actual optional dispatch, unchanged numerical limits, topology/output changes, stream lifetimes and recovery. Offline gfx90a/gfx1100 compilation does not establish MI210 or Radeon execution; see [runtime preparation](guide/hip-runtime-preparation.md).
