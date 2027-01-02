# Run on AMD GPUs with HIP

The experimental Linux HIP backend supports fp64 and fp32 MACE inference with spline or exact radial functions. Generic eager execution is the default. Explicit tiling and optional runtime specialisation or graph replay have separate controls and qualification scope. The tested hardware is the MI210 (gfx90a, wave64, ROCm 6.3.4). Trained-model exceptions and compiler-dependent errors are listed in [Accuracy and validation](../accuracy.md). Radeon and wave32 remain unqualified. The PyPI wheels do not include HIP. [Build from source](../getting-started/installation.md#build-from-source) to compile the extension.

## Check the installed wheel

The [Linux build procedure](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#build-and-check-a-linux-hip-wheel)
produces a wheel for the selected Python ABI, host libraries and GPU targets.
Check the accompanying `images.json` against the host's library versions and
the GPU's architecture before allocating a node. The build checks every
linked device image in both GPU libraries without executing any kernels.
The HIP runtime resolves the kernel image for the selected logical device
when constructing a model or a standalone GPU dispersion context. Check
that step before loading a large model.

```python
from turbomace._hip_backend import load_backend

hip = load_backend()
print(hip.build_info()["architectures"])
print(hip.device_info(0))
hip.check_device(0)
```

A missing image error gives the device architecture and the compiled targets.
Install a matching ROCm runtime and rebuild for the required target if needed.
The check queries a compiled kernel without launching it. Follow it with
the [numerical validation procedure](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#archer2-mi210-validation)
on the device you plan to use.

### Verify the target and engine lifetime

From a checkout matching the build, run the qualification on the intended
device. For an MI210 visible as logical device zero, use

```bash
python scripts/hip/validate.py --expected-gfx gfx90a --expected-wave-size 64 --output build/mi210
```

For an MI300X use `gfx942` and 64. For a wave32 Radeon build targeting
`gfx1100` use `gfx1100` and 32. Check the device name, reported architecture,
wave size, build, runtime, extension hash and test outcomes in
`environment.json`. The selected device must match both requested values.
The validator lists skipped cases and rejects unexplained skips. Check the
reasons against the hardware and optional features available in that run.

The `fp64_comparisons` section records the CPU and HIP values at the largest
absolute discrepancy in energy, force and stress for each synthetic model
and head. Both engines evaluate the same graph. The units are eV per
system, eV/Å and eV/Å³ respectively. Each `scaled` error divides that
absolute discrepancy by the larger of one and the largest absolute CPU
component. All three must be at most 1e-9. `radial_bytes` gives each
engine’s radial methods and storage. Grid sizes can differ even when
both engines use double coefficients. Compare the `cpu_reference`
module name and SHA-256 across runs. The validator checks that exact
and spline used the same CPU binary. `compile_features` is null with
older extensions that cannot report their vector features.

For [the MI210 stress regression](https://github.com/SMTG-Bham/TurboMACE/issues/456),
compare the `nonlinear` rows in `exact` and `spline`. Keep the whole
directory, including `pytest.xml`, when a test fails. A complete run
currently records 27 comparisons in each mode. Run the validator
without pytest-xdist so pytest writes its suite properties. The validator
rejects missing or duplicate comparisons. It recomputes the error from
each saved CPU and HIP value and checks the component indices and
scales. In each comparison both engines must report the same radial
output identifiers, with active tables only for the spline run.

In addition to the model comparisons, all four combinations of fp32, fp64,
exact and spline must pass the workspace tests. These alternate two engines
using block and wave senders. They exercise empty rows, degrees 31–33 and
63–65, a 129-neighbour row, a failed graph change, repeated workspace
release and a return to the initial native allocation count. The count
covers the tracked engine allocations in `memory_stats`, excluding external
libraries. Use device-specific race and leak checks separately.

### Require optional hardware tests

Use `--require` to name the features being qualified on this allocation.
Every named case must appear once and pass, even if pytest would allow
a skip. The required suites, outcomes and reasons for other skips are
in `environment.json`.

By default pytest runs the whole HIP directory. Requesting `neighbors`,
`dispersion` or `torchsim` also checks tests outside that directory.
Use `--only-required` to run just the named cases and the mandatory tests.
This retains the eight core checks, the nine checks on a dispersion build
and the four POLAR cases when `--polar-model` is set. Check the recorded
`command` and `required_cases` for the scope of a focused run.

| Suite | Cases | What the tests exercise |
| --- | ---: | --- |
| `inference` | 36 | Device discovery, retries, gradients, input checks, linear and sender kernels, reductions, vibrations and phonons |
| `tiling` | 26 | Checkpointing, tiled geometry and virials, reservation recovery, offload and stored inputs |
| `dispersion` | 38 | All D3 and D4 checks including the nine required by the build, partial periodicity and streams |
| `resident` | 20 | PyTorch runtime sharing, gradients, caller streams, synthetic POLAR, halos and PIMD restarts |
| `simulation` | 24 | MD integration, chunk replay, rollback, constraints and relaxation |
| `neighbors` | 15 | Cell lists, cutoff recovery, counts, regeneration and rebuild handoff on a caller stream |
| `device-graph` | 6 | Device sorting, host index checks, reuse after a change of edge order, prepared image widths |
| `graphs` | 8 | Experimental inference replay with staged and direct inputs |
| `hiprtc` | 29 | Generated operations and their generic fallbacks |
| `multi-gpu` | 1 | Host dispatch and recovery on logical devices zero and one |
| `torchsim` | 4 | Both precisions and changing cells in NPT and cell-filter FIRE |

Start with `--only-required` for a short accuracy run. Check for all eight
core cases even if pytest returns zero. On one AMD device with ROCm PyTorch,
the second command adds simulation, PIMD and neighbour tests. The third
needs TorchSim. Use `--require dispersion` only with the corresponding build.

```bash
python scripts/hip/validate.py --only-required --output build/amd-core
python scripts/hip/validate.py --only-required --require resident simulation neighbors --output build/amd-resident
python scripts/hip/validate.py --only-required --require torchsim --output build/amd-torchsim
```

For the experimental paths, enable each independently in a fresh process.
Leave `TM_GRAPH` unset. Choose the absolute path of the trusted compiler
library for the installed ROCm version. The validator checks its digest
again after the tests.

```bash
TM_HIP_EXPERIMENTAL_GRAPH=1 python scripts/hip/validate.py --only-required --require graphs --output build/amd-replay
TM_HIP_RTC_LIBRARY="$ROCM_PATH/lib/libhiprtc.so" python scripts/hip/validate.py --only-required --require hiprtc --output build/amd-rtc
```

Use `--require multi-gpu` only with two visible devices. The validator
checks the image on both devices. Architecture and wave-size arguments
apply to device zero. For trained POLAR comparisons, also supply
`--polar-model`. Allow separate time for long runs, allocation pressure
and timing measurements.

### Require allocation-specific checks

These suites are opt-in even for a broad run. Choose just the ones that
match the allocation. The validator checks the image on each required
logical device before starting pytest. The architecture and wave size
options still refer to device zero.

| Suite | Cases | Required allocation and inputs |
| --- | ---: | --- |
| `ipi` | 1 | One device, `TM_IPI` set to an executable and `TM_PIMD_MODEL` set to a trusted water program |
| `torchsim-water` | 2 | One device, ROCm PyTorch, TorchSim and a trusted `TM_TORCHSIM_QUAL_MODEL` |
| `domains` | 2 | Two devices on one host with ROCm PyTorch for domain inference, MD and relaxation |
| `domains-8` | 1 | Eight devices on one host with ROCm PyTorch for the three-dimensional decomposition |
| `lammps` | 6 | Two devices, `TM_LAMMPS_HIP_PLUGIN` and `TM_LAMMPS_HIP_RUN` |
| `kokkos` | 6 | Two devices, `TM_LAMMPS_KK_HIP_PLUGIN` and `TM_LAMMPS_KK_HIP_RUN` |

Use a separate process and output directory for each run. Start the domain
tests once from a single process. Pytest starts the workers. Request the
eight-device job separately after checking the two-device result.

```bash
python scripts/hip/validate.py --only-required --require ipi --output build/amd-ipi
python scripts/hip/validate.py --only-required --require torchsim-water --output build/amd-water
python scripts/hip/validate.py --only-required --require domains --output build/amd-pair
python scripts/hip/validate.py --only-required --require domains-8 --output build/amd-eight
```

The `allocation_inputs` entry in `environment.json` gives the SHA-256
digests of requested files and launcher templates. The validator checks
files again after the tests. Record executable versions, MPI bindings,
device visibility and the model identity separately. For TorchSim the
default changing-cell run uses six steps with a synthetic model and 200
with trained water. `TM_TORCHSIM_QUAL_STEPS` overrides both counts.

Follow the [LAMMPS setup](lammps.md#check-the-lammps-backends). The launcher
template must expand `{n}` and propagate `TM_LAMMPS_PROFILE` to every rank.
Run each Kokkos layout in a separate output directory.

```bash
python scripts/hip/validate.py --only-required --require lammps kokkos --output build/amd-plugins
```

Inspect the eight motion checks under `lammps` in the JSON. Each plugin
has one- and two-rank results in both precisions. Check all 12 rank
profiles for ownership, ghost rows, neighbour rebuilds, peak buffer
sizes and staged bytes. The two-rank runs must transfer data through
host buffers. The reported device ordinals are local to each process.
Confirm the physical placement independently if the launcher remaps them.
The other four tests check expected input errors.

### Check allocation failure on an exclusive device

Run this only in a separate job on an exclusive GPU. The worker deliberately
holds most free device memory to test typed allocation failures, smaller
batch retries and recovery of the original models. Start with the default
64 MiB minimum reserve or increase it. Do not reduce the reserve on MI210.

```bash
python scripts/hip/qualify_batching.py --device hip:0 --timeout-seconds 1800 --output build/hip-pressure
```

Choose a new output directory. Set the optional timeout below the job
time limit to allow the supervisor to collect the result. Inspect
`qualification.json` after the process exits. The last checkpoint in
`worker.json` can help localise a failure. A signal, timeout, unfinished
mode or uncertain release fails the run, even if the runtime stopped after
the last successful comparison. An HSA abort under extreme pressure counts
as a process failure. Only a typed out-of-memory error followed by the
required checks demonstrates recovery. Keep the logs and repeat on a clean
device with a larger reserve if necessary.

## Compute from ASE structures

```python
from ase.build import bulk
import turbomace as tm

model = tm.load("model.tmace", device="hip:0", precision="fp32")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
out = model.compute(atoms, node_energy=True)
print(out["energy"], out["forces"].shape)
```

By default, host calls build neighbour lists on CPU and finish device work before returning. Geometry and outputs are float64 at both feature precisions. `max_atoms` bounds batches of independent structures. A typed allocation failure can trigger a smaller batch. An individual structure must still fit.

The ASE calculator, host-driven ASE MD and optimisation, [Vibrations, phonons and thermochemistry](vibrations.md) and [Split independent structures across GPUs](multi-gpu.md) inference can use this route. D2, D3 and D4 use the host by default, with [optional GPU dispersion](#try-amd-dispersion). Native MD, relaxation and [path-integral MD](hip-runtime-preparation.md#check-batched-bead-forces) have opt-in paths on ROCm. Short-range [domain decomposition](#test-multiple-rocm-ranks) is experimental. The [experimental LAMMPS plugin](lammps.md#try-the-amd-hip-plugin) uses host-staged MPI. See [Capability matrix](../reference/capabilities.md) for model coverage.

## Check a trained short-range checkpoint

Run these commands from a checkout matching the installed build. Use an
offline MACE checkpoint you trust. Loading a pickle can execute code.
Verify its SHA256 independently and use a new output directory for each run.
The native HIP check requires a visible AMD GPU. For a matched cubic
control, disable B-splines, transformed-distance tables and fp64 coefficient
packing on CPU. Packing alone does not choose the interpolation method.

```bash
args=(--checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256"
      --diagnostics --extra-spline-tol 1e-8 --extra-spline-tol 1e-10
      --spline-mem-budget-mib 6144 --require-table cubic)
TM_BSPLINE=0 TM_XTABLE=0 TM_SPLINE_PACK=0 \
    python scripts/hip/qualify_foundation.py "${args[@]}" \
    --cpu-control --output build/foundation-cpu
python scripts/hip/qualify_foundation.py "${args[@]}" \
    --device hip:0 --output build/foundation-hip
```

The first command writes `cpu-control.json`. Only the second produces
a HIP `qualification.json`. Each command exits nonzero on failure.
Both compare with the public float64 MACE oracle. Inspect individual
cases, repeat calls, results after workspace release, and the force
and strain derivative sweep. Both use the strict HIP limits, including
5 × 10⁻¹⁰ eV/atom for fp64 spline energy and 5 × 10⁻⁸ eV/Å³ for fp32
stress. The wider OMAT and CPU exceptions in the
[trained-model parity tests](../accuracy.md#how-close-to-mace-torch)
do not apply to these controls.

The four standard modes always run at each head. Each extra tolerance
adds an fp64 spline run while preserving the default `1e-7` result.
The example allows 6 GiB per radial operator. Check the available host
and device memory before using this budget. A missing table or exact
fallback fails a spline run. Inspect `radial_methods`, `spline_bytes`,
`notices` and `stored_error_within_tol` separately. The sampled table
error can exceed its target even when every prediction passes.

`--require-table` checks the method the engine used. It does not configure
the engine. It applies to the default and extra spline modes. The generated
HIP engine builds cubic tables on the host. A HIP report must show `cubic`
even when the option is omitted. For a separate CPU control, the runner
also accepts `bspline` and `xtable`. The latter requires an eligible distance
transform. For example, use `--cpu-control` with `TM_BSPLINE=1` and
`--require-table bspline`. Neither backend uses the six-coefficient
`quintic` tables. See the [capability matrix](../reference/capabilities.md#model-options).
An unsupported request exits before checkpoint loading. Exact modes
always require zero table bytes. The runner matches every radial output
ID and the total bytes on the first prediction, both repeats, after
workspace release and at the end of each mode. Check `radial_output_ids`
and `radial_checks` along with the recorded methods. `oracle_runtime`
identifies the versions used on the host that computed the reference.

The [three-checkpoint CPU comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/foundation-controls-2026-12-30.md)
shows why the method matters. On OMAT-0 medium, three fp64 cubic energy
comparisons failed at `1e-7`. All five passed with B-splines at the same
tolerance and with cubic tables at `1e-8`. Keep both cubic results when
checking an AMD device.

Add `--isolated-elements` to both commands to check every element in
each head without neighbours. This adds one float64 MACE reference per
element. Each exact mode then evaluates the atoms as independent systems
in one batch and one at a time. Each layout must meet the original
absolute limits per system. Both must repeat exactly, including after
workspace release. See `isolated_elements` in each exact mode for the
individual energies, errors and repeat checks. Elements listed under
`coverage.isolated_only_elements` have no interacting or spline check.

These cases can identify discrepancies unrelated to neighbour order
or radial interpolation. On one EPYC 9V74 CPU with MACE-MP-0 medium,
30 of 89 isolated atoms exceeded the fp32 energy limit of 5 × 10⁻⁷ eV
in a native build. On portable base, 25 missed alone and 23 in the batch.
Vanadium and zirconium passed only in the batch. Record both layouts
on the GPU before attributing any difference to the backend.

With `--diagnostics`, compare program and geometry hashes, then match
`fixed_graphs` by group, edge order and graph hash across runs.
The fp32 exact controls evaluate each structure alone and the first
three together on the same host-built graphs, with the original order
and a seeded permutation. Each order must repeat exactly. Differences
between orders and the separate float32 MACE comparison are diagnostics.
The reports name the NumPy archives and give hashes of the files and
individual arrays. The output directory also contains exported models.
Check their licences before sharing any files.

### Move oracle preparation off the GPU node

Run the CPU command above with `--diagnostics` first. On the trusted host
record the SHA256 of the finished `cpu-control.json` as `CPU_REPORT_SHA256`.
Keep this value and the independently checked `CHECKPOINT_SHA256` separate
from the files you transfer. Copy the report directory with its `.tmace`
and `.npz` files to the allocation. Use a separate output directory.

```bash
python scripts/hip/qualify_foundation.py \
    --cpu-reference "$CONTROL_DIR/cpu-control.json" \
    --cpu-reference-sha256 "$CPU_REPORT_SHA256" \
    --checkpoint-sha256 "$CHECKPOINT_SHA256" \
    --device hip:0 --diagnostics --require-table cubic --extra-spline-tol 1e-8 \
    --extra-spline-tol 1e-10 --spline-mem-budget-mib 6144 \
    --output build/foundation-hip
```

The worker needs the normal HIP installation and ASE. It uses the exported
program and saved MACE predictions without loading the pickle or importing
mace-torch. Use the same `--profile` and `--isolated-elements` choice on both
hosts. The latter needs a CPU report with `isolated_oracle` arrays for each
head. Older reports without them still work for the standard geometries.
Keep the files private if the model licence requires it.

The reader checks the control and checkpoint digests, head and species lists,
geometry, program bytes and saved array manifests. It uses the recorded
coordinates to avoid small differences in the QR rotations between hosts.
Every engine comparison, repeat and derivative test runs again. A completed
CPU report can include failed accuracy checks. The new report retains its
status under `cpu_reference` and scores the new engine independently. Use
`--cpu-control` in place of `--device hip:0` to check the transfer on another
CPU host. Always start from the original direct control.

### Replay a saved graph on CPU

To separate a host precision issue from a device difference, replay the
**same** fp32 exact graphs with their original atom indices and periodic
shifts. Copy the diagnostic JSON, its `.npz` files and `head-N.tmace` exports
to a trusted host with a native CPU build. The replay checks the digests
and uses the saved float64 MACE outputs. It needs neither a GPU nor the
original pickle checkpoint.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python scripts/hip/replay_foundation.py build/foundation-hip/qualification.json \
    --output build/graph-replay.json
```

A CPU `cpu-control.json` works too. Use `--program-dir` when the matching
exports are kept separately. Start with a new output filename.
Each result contains three sets of absolute errors. Check `recorded_vs_oracle`
and `cpu_vs_oracle` against the original limits, then `cpu_vs_recorded` for
the direct difference. Stress is reported only for periodic structures.
The counts include each occurrence of a structure in both edge orders
and in any batch. They are diagnostic. Exit zero means that the evidence
was consistent and the replay completed. The original qualification status
is preserved in `source_status`.

The CPU module matters for these comparisons. In a one-thread control
on EPYC 9V74, the native and x86-64-v4 builds reproduced all 36 saved
graphs from MP-0 medium, OMAT-0 medium and OFF23 small exactly.
The portable base module changed MP-0's short triclinic stress error
from 4.08 × 10⁻⁸ to 6.65 × 10⁻⁸ eV/Å³ for the original edge order,
crossing the 5 × 10⁻⁸ limit. With the permuted edges both passed.
Keep the module digest and compiler features with the comparison.

Add `--weight-control` for two extra CPU models per head. Both run the
exact radial method with fp64 arithmetic. The first uses the exported
parameters. The second rounds each fp64 parameter tensor through fp32
except the final energy operation's tensors, including the atomic offsets.
The source program, operation attributes and saved arrays stay unchanged.
This comparison needs enough host memory for the two additional models.

Check `fp64_vs_oracle`, `rounded_vs_oracle` and `rounded_vs_fp64`.
The first two use the same absolute fp32 limits as the original graph
comparison. They measure how much of a discrepancy can arise from storing
the parameters alone in lower precision. The last compares the two fp64
calculations directly. This experiment omits fp32 intermediate values,
reductions and any difference in native fp32 planning or dispatch.

For example, on the native CPU build the rounded-parameter calculation
passed all 48 structure comparisons across 36 saved graphs. Its maximum
absolute stress error was 1.29 × 10⁻⁸ eV/Å³ on OMAT-0 medium. The ordinary
fp32 calculation missed the stress limit for rutile in both orders and
batch sizes. Keep the original fp32 results for device qualification.

## Check an experimental MACE-POLAR model

Set `TM_HIP_POLAR=1` before loading a [MACE-POLAR export](polar.md). The six polar
operations run on the GPU, including float64 electrostatics in both precisions.
These kernels have compiled for gfx90a and gfx1100 with ROCm 6.3.4. Numerical validation
on AMD hardware is pending (#555). The ordinary loader keeps its refusal without the switch.

The host-array and CPU tensor paths return charges, dipoles and spin-channel densities.
ROCm tensors use the caller stream for the output columns and the per-system dipole sum.
Use `cells`, `pbc`, `total_charges`, `total_spins` and `external_fields` with the same
conventions as on CPU. These small system inputs are staged on the host and may synchronise
the previous call. Evaluations run eagerly, even with experimental graph replay enabled.
MACELES and MACEField remain unsupported.

For a hardware check use a local, single-head MACE-POLAR-1-S export. Set the gfx name to the
architecture of logical device zero.

```bash
python scripts/hip/validate.py --expected-gfx gfx90a --polar-model polar-1-s.tmace --output build/hip-polar
```

Check the model digest against your trusted export. The runner checks the single-head
PolarMACE metadata and records the number of elements and interactions. These checks
cannot establish the origin of the weights.

The eight core cases and all four POLAR cases (synthetic and trained, fp64 and fp32
with exact radial evaluation) must pass. In `environment.json`, `polar_comparisons` gives
the signed CPU and HIP values at the largest absolute error for each of nine outputs,
including energy per atom, forces, stress and spin density. Each row also gives the
index, reference scale, scaled error and limit. The runner rechecks the values and
limits for five systems and their batch. Two bulk cells have 16 atoms each and
different total charges (+1 and +2). The other inputs are an open molecule, a slab
and a two-atom cell. Tests also cover energy-only calls and changes of field on a reused graph.
The two-stream test runs with ROCm PyTorch. Use `--require resident` to require it.

## Keep tensors on the device

Use a ROCm build of PyTorch that matches the native HIP runtime major and minor versions. PyTorch names a ROCm device `cuda:N` and TurboMACE names the same device `hip:N`.

```python
import torch
import turbomace as tm
from ase.build import bulk
from turbomace.neighbors import build_graph

torch.cuda.init()
model = tm.load("model.tmace", device="hip:0")
atoms = bulk("Cu", cubic=True)
g, _, _ = build_graph([atoms], model.r_max, model.species_of)
arrays = (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts)
inputs = [torch.as_tensor(x, device="cuda:0").contiguous() for x in arrays]
version = tm.next_graph_version()
out = model.compute_torch(*inputs, g.n_systems, version=version, check_geometry=True)
```

Geometry is float64 and indices are int32. Increment the version when species, system assignments, edges or image indices change. When using integer image shifts, supply current cells as well. `prepare_graph` can retain the topology across calls. Position derivatives use `torch_op.energy`. Resident calls with dispersion require the AMD kernels.

Calls enqueue on the current PyTorch stream. Order external producers and consumers with events or `wait_stream`. Warm, untiled calls with cached topology and `check_geometry=False` can enqueue asynchronously. Graph preparation, feature checks and geometry checks may synchronize. Use `model.engine.check_geometry()` to check the last call. Serialize calls sharing a model.

If a resident call raises a HIP synchronization error after submitting work,
keep the caller stream and all borrowed tensors alive. For a transient error,
wait for `model.engine.synchronize()` to succeed before releasing them or
reusing the workspace. A partially submitted call can leave work on a newer
stream than the last successfully recorded event. If halo setup fails during
cleanup, also call `clear_halo()` after synchronization before reinstalling it.
A lost device context requires a fresh process. Do not retry work on it.

## Try AMD dispersion

Build with `TURBOMACE_HIP=ON` and `TURBOMACE_DISPERSION=ON`. The second
option is on by default. To run an experimental D3(BJ) or D4 correction
on the selected AMD card, set `TM_HIP_DISPERSION=1` before loading the
model. This selects the device implementation for host arrays as well as
resident ROCm tensors. The host-array API returns synchronously.

```python
import os
import turbomace as tm

os.environ["TM_HIP_DISPERSION"] = "1"
correction = tm.Dispersion(model="d4", method="pbe", atm=True, skin=0.5)
model = tm.load("model.tmace", device="hip:0", dispersion=correction)
result = model.compute_torch(
    positions, species, system, sender, receiver, shifts, n_systems,
    version, cells=cells, pbc=pbc, total_charges=charges, node_energy=True,
)
print(model.dispersion_stats)
```

Use a model whose training targets exclude that correction. The correction
uses float64 at either feature precision. Give a total charge for each
system for D4. A charge set at configuration time rejects conflicting
values. D3 ignores the polar model's charge. The dispersion pair and ATM
terms use the requested periodic axes. For a periodic slab or wire the D4
charge model uses a fully periodic Ewald sum and needs a nonsingular cell.

Dispersion uses the same positions and cell as MACE. Its usually longer
cutoff needs its own neighbour list. Each system keeps a context with the
indices of its atoms in the batch, including interleaved systems. Supply a
fresh graph version after changing membership or species. Keep the version
for motion within the short-range skin. The dispersion list checks its own
skin on every call. The validity decision synchronizes and a rebuild reads
positions on the host. Cell metadata, periodic flags and charge updates
also use host data. D4 uses a device LU solve for small systems or when
cooperative launch is unavailable. The MINRES path checks convergence
and reports errors to the host. Physical outputs accumulate on the
calling stream. Never capture these calls inside an external graph.

For a standalone correction,
`correction.create_context(atoms.numbers, device="hip:0")` explicitly
selects AMD. Inspect `context.stats` for allocations, retained device
bytes, evaluations and rebuilds. The raw pointer interface requires
contiguous float64 device buffers and the caller's stream. Prefer
`compute_torch` for checked tensor shapes and lifetimes.

### Measure dispersion and the charge solver

Use a fresh process per configuration on an idle card. Keep the model,
precision, atom count, cutoffs and periodicity fixed across comparisons.

```bash
python -m pytest -m hip tests/dispersion/test_dispersion_cuda.py tests/backends/hip/test_hip_dispersion.py
for scope in short-range dispersion combined; do
  python -m bench.hip_dispersion --model model.tmace --kind d4 --scope "$scope" --output "$scope.json"
done
python -m bench.hip_dispersion --scope dispersion --kind d4 --profile --output stages.json
```

The benchmark repeats water cells with fixed geometry and reports synchronized
wall time, atom-steps/s, RSS, device memory by allocator and deviations from CPU.
The short-range graph is prebuilt. Use `--kind d3`, `--no-atm`, `--charge 0.5`
for D4, `--geometry slab` or `--geometry cluster` for other controls.
`--skin 0` forces a dispersion rebuild each time. Use `--path host` to
include host-array transfers. Compare with `--scope combined --path
host-correction` on the same GPU to time the default CPU correction.
Use `--path host --device cpu` for an independent CPU run. Vary `--reps` to cross from small LU to MINRES on devices with
cooperative launch.

The separate `--profile` run sets `TM_HIP_DISPERSION_PROFILE=1` at context
creation. Each sample reports device stage times in nanoseconds, including
`eeq_setup_ns`, `eeq_solve_ns` and `eeq_adjoint_ns` for D4, plus the EEQ
matrix size, solver choice and iteration counts. Profiling adds a stream
synchronization. Use ordinary runs for throughput. Engine and PyTorch
peaks, process RSS and retained dispersion bytes are separate quantities.
Use a device profiler for transient library allocations and transfer
traces. Validation on both AMD wave sizes remains open.

## Try the ROCm cell-list search

A compatible ROCm PyTorch installation and the optional HIP extension are
required. PyTorch uses the device name `cuda` for AMD tensors.
For ASE, pass `neighbor_backend="hip"` to the calculator. It searches on
the model's card and copies the list back for the existing host skin cache.
The skin, species, cell and periodicity checks still decide when to rebuild.

```python
from turbomace.ase import TurboMACECalculator
from turbomace.neighbors import hip_neighbor_list

atoms.calc = TurboMACECalculator(model, neighbor_backend="hip", skin=0.5)
mapping, edge_system, image = hip_neighbor_list(positions, cell, pbc, cutoff, system)
```

The tensor API runs on the current stream of the positions' device.
It builds a small table of cell frames and bin counts on the host.
ROCm PyTorch stably sorts atom indices within the bin grid. Device
kernels count and fill pairs in deterministic order, including for mixed
periodicity and triclinic cells. A host read checks errors and sizes the
outputs. The final fill runs asynchronously. Order any other stream after
the calling stream before reading the result.

`batched_neighbor_list(..., compact=True, cells=storage)` retains the
device table, offsets, order, image wraps and coordinates in the caller's
dictionary. To qualify the search,
run `python -m pytest -m hip tests/backends/hip/test_hip_neighbors.py` on
both wave sizes. The host simulation checks geometry and edge ordering
with a serial prefix sum. GPU ordering and performance remain unqualified.

Measure each mode in a fresh process on an idle card. Use identical
thread and affinity settings for the host baseline.

```bash
python -m bench.hip_neighbors --mode resident --output resident.json
for mode in rebuild reuse; do
  python -m bench.hip_neighbors --mode "$mode" --output "hip-$mode.json"
  python -m bench.hip_neighbors --mode "$mode" --backend native --output "host-$mode.json"
done
```

The resident case starts from GPU positions and returns GPU indices.
The two ASE cases move a pair of Si atoms in opposite directions with a
0.5 Å skin. The benchmark checks every rebuild decision and compares
both frames' directed in-cutoff edges and periodic images to native search
after measurement. It records cold, warm-up and synchronized sample times,
atoms per second, process peak RSS and PyTorch device allocator readings.
`peak_increase` is the allocator high-water mark above live allocations at
the start of the timed block, including returned tensors. Other allocators
and driver workspaces need a separate device profiler. RSS includes setup
and excludes the subsequent reference run.

### Regenerate graph tiles from receiver counts

HIP stores the edges by default. For an experimental resident graph,
enable regeneration before building it. Use int32 species and system
indices, float64 geometry and boolean periodicity on the same device.

```python
from turbomace.neighbors import batched_neighbor_list

model.engine.regen_edges = 1
model.engine.tile_rows = 64
model.engine.tile_geometry = 1
storage = {}
sender, receiver, _, shifts = batched_neighbor_list(
    positions, cell, pbc, model.r_max + 0.4, system.long(), len(cell),
    compact=True, cells=storage, with_system=False, counts_only=True,
)
if sender is None:
    model.prepare_graph_counts(species, system, storage, len(cell), version)
else:
    model.prepare_graph(species, system, sender, receiver, shifts, len(cell), version)
result = model.compute_torch(positions, species, system, None, None, None,
                             len(cell), version, cells=cell)
```

An empty graph returns stored arrays. To compare a nonempty stored graph
with the same regeneration policy, search with `counts_only=False`, prepare
the original arrays, then call `model.set_cell_list(storage)`. Use the
unmodified dictionary from the same search. After preparation the engine
owns the data. Use a fresh nonnegative version at every rebuild, including
after changing the policy. Keep motion within the skin between rebuilds.

The counts path visits incoming neighbours in the same operand order as
the fill kernel, including at rounding boundaries. Fully tiled plans
regenerate edges and image shifts from the saved search geometry. Other
plans materialize edges for the call. Atom, edge, system and bin-offset
array sizes must each be below 2,147,483,647. For simulation drivers use
`TM_MD_REGEN=0` to force stored edges, including across microbatches that
share a model. `TM_COUNTS_GRAPH=0` disables the counts path for the skin
graph and `TM_DD_COUNTS=0` disables it for domain graphs.

Compare fresh processes on each target, including near the memory limit.
Use `--tile-rows 0` to exercise untiled materialization on small systems.

```bash
python -m pytest -m hip tests/backends/hip/test_hip_counts.py tests/bench/test_hip_regen.py
for mode in stored attached counts; do
  python -m bench.hip_regen --model model.tmace --mode "$mode" --reps 4 --tile-rows 64 --output "$mode.json"
done
```

Use a short-range model that supports H, C and O. The report separates
construction, the first evaluation, repeated calls and a rebuild.
It checks the requested policy against the engine report, checks repeated
outputs for exact agreement and compares energy, forces, node energy and
stress with CPU inference. Engine, allocator and process peaks overlap.
Compare each separately. Capacity, memory savings and throughput still
need measurements on AMD cards.

## Check a domain halo on one AMD device

The experimental engine API exchanges a layer's input features and then
returns the gradients to the owners in peer order (#252). The callback
finishes one column chunk before returning. There is no overlap with the
local convolution. The short-range path handles the attention sender
features through the same ordered exchanges.

1. Call `engine.set_owned_rows(n_owned, n_total)` before `prepare_graph`.
   Put owned atoms first, followed by ghosts. Only owned rows receive edges.
2. Supply `engine.set_halo(send_off, send_idx, recv_off, recv_idx, sendbuf,
   recvbuf, capacity, callback, stream)` after preparation. Each offset list
   starts at zero and contains one endpoint per peer. Indices are addresses
   of contiguous device int32 rows in input order. An owned row may be sent
   once to each peer. Every ghost must appear exactly once in the receives.
3. Provide two disjoint device buffers in the engine feature precision and
   keep them alive through `clear_halo()`. Capacity counts elements per
   buffer. For `c` columns use `max(send_off[-1], recv_off[-1], 1) * c`.
   `engine.halo_width` gives the widest exchange. Pass the caller's current
   ROCm stream handle for setup, including when using a side stream.
4. Run `compute_torch` on the prepared graph. The synchronous callback
   receives `(direction, columns)`. Direction 0 moves features from owned
   rows to ghosts. Direction 1 reverses the transfer for gradients. The
   send buffer always holds outgoing data. Finish all receive writes before
   returning. The engine zeros ghost energies. Fold ghost forces back to
   their owners before comparing with the periodic graph.
5. In a `finally` block call `clear_halo()` and reset the prefix with
   `set_owned_rows(-1, -1)` before returning to ordinary inference.
   Rebuild a failed graph before reinstalling its exchange.

Run the following from the repository root with a model supporting H, C and O.

```bash
python -m bench.hip_halo --device 0 --model MODEL.tmace --columns 7 --output halo.json
python -m pytest -m hip tests/backends/hip/test_hip_halo.py
```

Repeat with `--tile-rows 32` and a different output file. The benchmark checks
repeated outputs and the periodic reference, records each exchange width,
and reports full evaluation time separately from setup. Inspect
`halo_buffer_bytes`, `halo_index_bytes`, `halo_cb_us` and
`halo_gap_fwd_us` / `halo_gap_bwd_us` alongside throughput and peak memory.
`--device cpu` exercises the host control. This local copy measures no
interconnect traffic. Numerical and timing qualification on AMD is pending.

## Test multiple ROCm ranks

For distribute-by-atoms evaluation (#260), build with the experimental halo
and cell-list bindings and install ROCm PyTorch with Gloo. Set
`TM_HIP_DOMAINS=1` on every rank. Give each process a different AMD device.
With multiple visible devices the local rank selects the device. With one
visible device the scheduler must assign a different card to each process.
For a short-range model without dispersion, each rank can run the following
code with the same periodic ASE structure `atoms`.

```python
import torch.distributed as dist
from turbomace import load
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm

rank, size, dev = init_from_slurm("gloo", device="hip")
model = load("model.tmace", device=dev.replace("cuda:", "hip:"))
grid = Grid(atoms.cell.array, size, model.r_max + 0.4)
local = DistributedAtoms.from_replicated(atoms, grid, rank, dev)
domains = DomainSystem(model, local, Comm(), skin=0.4, halo_buffer_mb=16)
try:
    result = domains.compute()
    # Forces follow local.ids. Energy and stress are global.
finally:
    domains.close()
    dist.destroy_process_group()
```

PyTorch spells the tensor device `cuda:N` on ROCm. Use the same model,
precision, halo budget, grid, force flags and stress flags on every rank.
Each split direction needs at least one halo width per domain. Gloo stages
rows synchronously through host memory. Communicators using NCCL or RCCL,
overlapped exchange and long-range sums are unsupported here. The two
buffers hold at least one column each. Every rank computes the same chunk
width from the maximum row count. The model can do ordinary inference after
a call. Close and rebuild the domain graph on all ranks before resuming.
Configuration, preparation and installation errors propagate before feature
exchange. A device failure during an exchange can still require relaunching
the process group.

Compare fixed-size runs using a model supporting H, C and O, for example

```bash
export TM_HIP_DOMAINS=1
torchrun --standalone --nproc-per-node=1 -m bench.hip_domains --model MODEL.tmace --grid 1 1 1 --reps 4 --output one.json
torchrun --standalone --nproc-per-node=2 -m bench.hip_domains --model MODEL.tmace --grid 2 1 1 --reps 4 --output slab.json
torchrun --standalone --nproc-per-node=8 -m bench.hip_domains --model MODEL.tmace --grid 2 2 2 --reps 4 --output cube.json
python -m pytest -m hip tests/domain_decomposition/test_hip_domains.py
```

Keep the whole benchmark structure small enough for the single-device
reference. Rank zero checks ordinary inference after timing. The benchmark
reports the slowest rank per sample including ghost updates and reductions,
per-rank time in the feature exchange, imbalance, peak host RSS, engine
accounting and PyTorch memory separately. Divide the single-rank time by the
multi-rank time for speedup. Repeat at both precisions, then compare with the
base revision on the same idle hardware. `--device cpu` runs the native CPU
control. AMD scaling, memory limits and numerical validation remain open.

## Run simulations across ROCm ranks

Use the same group, process-to-card mapping and short-range restrictions as
[domain evaluation](#test-multiple-rocm-ranks). On every rank enable both
`TM_HIP_DOMAINS=1` and `TM_HIP_SIMULATION=1`. Pass the model path or a loaded
model on the current card. The existing distributed drivers handle migration,
skin rebuilds, balancing and optimizer state. Only the optimizer and cell
combinations already supported by `domains=` are available. GPU validation
remains open (#265, #266).

For example, after calling `init_from_slurm("gloo", device="hip")` on each
rank, run the same periodic structure on all ranks as follows.

```python
from turbomace.md import MD, NVT, Langevin
from turbomace.relax import LBFGS, ExpCell, Relaxation

relax = Relaxation("model.tmace", device="hip", domains="auto",
                   optimizer=LBFGS(), cell=ExpCell(), skin=0.5)
minimum = relax.run(atoms, steps=100)
minimum.domain.close()
if minimum.converged:
    md = MD("model.tmace", device="hip", domains="auto", skin=0.5,
            ensemble=NVT(Langevin(friction=0.02)), noise="hash", seed=37)
    run = md.run(minimum.atoms, temperature=300., steps=1000,
                 checkpoint_dir="shared/md", checkpoint_interval=100)
    run.domain.close()
```

Use a shared checkpoint directory and the same ensemble, seed and timestep
when restarting. Set `steps` to the target step number. When the process count
changes the driver redistributes checkpoint shards, including per-atom bath
state, using global IDs. Counter-based noise follows the same IDs after
migration. For structures above the automatic gathering limit, request
`gather=True` only if each process can hold the full structure.

Compare complete workflows with the following checks.

```bash
export TM_HIP_DOMAINS=1 TM_HIP_SIMULATION=1
python -m pytest -m hip tests/domain_decomposition/test_hip_domain_runs.py
torchrun --standalone --nproc-per-node=2 -m bench.hip_domains --mode nve --model MODEL.tmace --grid 2 1 1 --reps 4 --steps 20 --output md.json
torchrun --standalone --nproc-per-node=2 -m bench.hip_domains --mode lbfgs-cell --model MODEL.tmace --grid 2 1 1 --reps 4 --steps 4 --output relax.json
```

Keep `--reps` fixed while varying `--grid` and the number of ranks for strong
scaling. Add `--weak` to repeat the base cell by the grid dimensions for
constant atoms per rank. Compare `--balance 1.1` with the unbalanced control.
The benchmark also supports `langevin`, `fire` and `lbfgs`. It times complete
runs including construction, rebuilds and result gathering. Exchange and
reduction times include waits and overlap the build and evaluation timers.
The feature exchange is part of communication. Do not sum those timers.
Check per-rank samples, final imbalance and memory counters alongside
endpoints, forces and the MD log differences against one device.

## Try MD and relaxation on ROCm

Install a compatible ROCm PyTorch and rebuild the HIP extension with caller
streams, prepared graphs and device neighbour search. Set
`TM_HIP_SIMULATION=1` to use one AMD card with a single-head short-range
model without dispersion. AMD validation is pending (#256, #257).

```python
import os

from ase.io import read
from turbomace import load
from turbomace.md import MD, Bussi, NVT
from turbomace.relax import FIRE, NoCell, Relaxation

os.environ["TM_HIP_SIMULATION"] = "1"
model = load("model.tmace", device="hip:0")
atoms = read("structure.xyz")
md = MD(model, ensemble=NVT(Bussi()), timestep=0.5, seed=53, noise="hash")
trajectory = md.run(atoms, steps=100, temperature=300)
opt = Relaxation(model, optimizer=FIRE(), cell=NoCell(), batching="batched")
relaxed = opt.run(trajectory.atoms, steps=50, fmax=0.05)
```

The drivers use ROCm tensors for integration and optimisation. NVIDIA-specific
kernels stay disabled. Step graphs require a separate opt-in. The driver waits for
caller-stream work before releasing the workspace after an allocation error.
For a first check, run
`python -m pytest -m hip tests/backends/hip/test_hip_drivers.py`.
Use `python -m bench.hip_simulation --help` to time full runs and compare the
returned energies, forces and available stresses with CPU fp64 evaluations.

### Measure neighbour rebuild overlap

The benchmark has an experimental second list for resident MD and
relaxation (#268). It leaves the production drivers unchanged. Compare
three modes with the same model, device, skin, cells, CPU affinity and
sample counts on an idle card.

* `sync` builds a list on demand and times the force calls.
* `serial` builds one spare on the caller stream after a warm force call.
* `overlap` starts the same search on a second stream. A readiness event
  orders it after the current positions and cell. The integrator waits
  for the search to finish before it can write either array again.

All three modes use eager execution with one status check per MD step.
They disable integrator and engine graph replay and keep ordinary edge
lists. The spare owns its search workspace and a new list version. It
never prepares the engine's graph until the driver requests a rebuild.
A change of batch or topology discards it. The full strain-aware skin
bound, including any change in the cell, must still pass strictly at
handover. Otherwise the driver builds a fresh list at the current
geometry. Failure to allocate the spare disables prefetch for the rest
of that run. Other runtime failures propagate. The trial skips empty
batches and large searches that could release engine buffers.

```bash
python -m pytest -m hip -rs tests/bench/test_hip_rebuild.py
for mode in sync serial overlap
do
    python -m bench.hip_simulation --device 0 --model MODEL.tmace \
        --system MgO --atoms 64 --batch 2 --policy npt --skin .055 \
        --steps 32 --samples 5 --rebuild-mode "$mode" --output "rebuild-$mode.json"
done
```

Use `--prefetch-after N` on both prefetch runs to start the search on
the Nth warm evaluation of each graph. Starting too early can make
the spare stale by the time it is needed. Starting too late can miss
the rebuild. Inspect `rebuilds_including_cold` for the number built,
adopted, rejected and unused. Add `--require-prefetch` to those two
commands to fail if any run never uses a spare or hits an allocation
failure. Repeat for fixed-cell MD and for `cell_fire` or `cell_lbfgs`.

Check the final-frame CPU errors and the per-run state hashes. Serial
and overlap must produce the same final state for the same inputs and
admission decisions. The on-demand run can visit different list orders.
Compare the full-run median, atom-steps/s, peak device and PyTorch
memory, retained spare bytes and peak RSS. Treat `stream_ms.concurrent_window`
as the intersection of the search and evaluation event intervals. It
can include idle time. Confirm actual kernel overlap with a device
profile. Use the on-demand run for the end-to-end comparison and the
serial trial to isolate the scheduling effect. Report regressions above
3% and keep this experiment out of production pending AMD measurements.

### Compare eager and captured integration

The default on ROCm is one host synchronisation per MD step. Use
`TM_MD_SYNC=8` for bounded speculative chunks. Add `TM_HIP_MD_GRAPH=1`
to capture eligible integrator halves in ROCm PyTorch. The force call runs
between the halves, so rebuilding the neighbour graph does not capture new
edges into the integrator. The snapshot ring uses the same memory limit
even when the first step runs eagerly. Capture failure restores the state
and generator and warns before continuing eagerly.

Constraints, PLUMED, native biases and components without graph support
stay off the captured path. Set `TM_MD_GRAPH=0` to keep eager chunks or
`TM_MD_SYNC=1` to disable speculation. Graph replay is experimental (#262).

```bash
TM_MD_SYNC=8 TM_HIP_MD_GRAPH=1 python -m bench.hip_simulation --model MODEL.tmace --policy nvt --steps 100 --require-graph --output replay.json
```

For controls, omit `--require-graph` and repeat with `TM_HIP_MD_GRAPH=0`
and both sync settings. Use a different output file for each case. Inspect
`graph_setup_seconds`, `graph_captures`, `graph_steps`, `graph_undone_steps`,
`graph_chunks` and `host_syncs` alongside full-run timing and memory.
`--require-graph` fails if any run skipped replay or fell back.

### Test fused integrator halves

With a new HIP extension, set `TM_HIP_MD_FUSED=1` to try native integration
on the captured path (#263). The default stays on ROCm tensor operations.
For velocity Verlet the first kernel saves a snapshot, advances velocities
and positions, and checks the skin and previous evaluation. The second
applies the final half kick. Langevin integration can use pre-drawn noise
with `noise="torch"`, constant temperature and heat tracking off. Hashed
noise, mixed centre-of-mass masks and unsupported stages retain the
corresponding tensor half. Constraints still run eagerly.

The same opt-in enables compatible centre-of-mass reductions and the
single-system periodic NVE controls, including speed checks and ordinary
scalar logs up to 32,768 atoms. Stress logging and temperature schedules
keep the ordinary controls. Set `TM_MD_FUSED=0` to disable the HIP kernels.

```bash
TM_MD_SYNC=8 TM_HIP_MD_GRAPH=1 TM_HIP_MD_FUSED=1 python -m bench.hip_simulation \
  --model MODEL.tmace --policy nvt_langevin --fix-com --noise torch \
  --steps 100 --require-fused --output fused.json
```

Repeat with `TM_HIP_MD_FUSED=0`, `--require-graph` in place of
`--require-fused`, and a fresh output path. Compare wall time, atom-steps/s,
synchronisations, launches and peak memory on the same idle AMD card.
`--require-fused` requires replay in every run and checks `fused_pre_steps`
and `fused_post_steps` against the respective replay counts. A rejected
skin check can skip the second half. Run
`python -m pytest -m hip tests/backends/hip/test_hip_md_graph.py` to check
seeded trajectories and logs against tensor controls. Device accuracy,
determinism and performance still require AMD measurements.

## Run a torch-sim state on ROCm

Set `TM_HIP_TORCHSIM=1` before loading the experimental adapter. Install
a compatible ROCm PyTorch first, followed by the `torchsim` extra.
Use a single-head short-range program without dispersion. Model device
`hip:0` maps to the ROCm PyTorch device `cuda:0`.

```python
import torch
import torch_sim as ts
from turbomace.torchsim import TorchSimModel

adapter = TorchSimModel("model.tmace", device="hip:0", skin=0.5)
state = ts.io.atoms_to_state(structures, device=adapter.device, dtype=torch.float64)
result = adapter(state)
```

Positions, cells, atomic numbers and system indices must be on the model's
card. Rebuilds use the built-in HIP search and retain compact integer
images on that card. A cached forward checks one skin predicate on the
host, reuses the graph under safe strain and reads current feature values.
Topology setup can move metadata and feature validation reads scalars.
Outputs include energy, optional forces, stress and per-atom energy.
Use a single ordered caller stream. Custom lists, per-atom stress,
multi-head selection and polar models are outside this path.

For hardware qualification run
`python -m pytest -m hip tests/backends/hip/test_hip_torchsim.py tests/qualification/test_torchsim_skin.py`.
This includes changing charge, cell and species, strided cell views,
autobatched NPT and cell-filter FIRE. Set `TM_TORCHSIM_QUAL_MODEL` to
a trusted water program for the longer trajectory. Compare
`python -m bench.hip --scopes torchsim --batch 8 --output cached.json`
with the same command using `--no-cache --output rebuilt.json`.
The timed workload repeats a fixed state and excludes integration.

## Build graph indices on the device

HIP normally sorts neighbour lists on the host. To try device sorting, set
`TM_HIP_DEVICE_GRAPH_EDGES` to a positive minimum edge count before starting
Python. A value of `1` selects every eligible nonempty list. Zero or an unset
variable retains the host builder. The threshold is experimental and has no
measured default. This applies to explicit edge arrays, including inputs to
`prepare_graph`. It leaves neighbour search and command graph replay unchanged.

The builder checks the indices before sorting. It stably groups atoms by
species, then edges by internal receiver. It builds the sender transpose and
per-system edge lists on demand. Empty graphs, domain layouts, spatial
ordering and unsupported index widths keep their existing paths. Invalid
indices go through host validation to report the offending input.

For qualification, use ROCm PyTorch on each target wave size. Use separate
processes for the usual scratch buffers and for temporary storage with
exclusive scans.

```bash
TM_HIP_DEVICE_GRAPH_EDGES=1 TM_HIP_DEVICE_GRAPH_CHECK=1 \
  python scripts/hip/validate.py --require device-graph --only-required --output build/amd-sort
TM_HIP_DEVICE_GRAPH_EDGES=1 TM_HIP_DEVICE_GRAPH_CHECK=1 TM_GRAPH_SCRATCH=0 TM_SORTED_OFFSETS=0 \
  python scripts/hip/validate.py --require device-graph --only-required --output build/amd-scan
```

The checker materializes the lazy lists, waits for completion and compares
the device permutations, receiver and sender offsets, edge IDs and per-system
lists against a fresh host build before publishing the graph version. This
adds copies and synchronization. Leave the checker off for timing.

Check `device_graph_settings` and the six `device_graph` rows in
`environment.json`. The four ordinary cases each build twice and reuse
the unchanged version. The two prepared cases each build eight times
across image magnitudes 1, 127, 128 and 1. All 24 builds must be verified.
Reject a host fallback, a rejected graph or a missing workspace measurement.
The ordinary cases must show positive scan workspace on the second run.

`model.engine.memory_report()` gives cumulative counts in
`hip_device_graph_builds`, `hip_host_graph_builds`, `hip_device_graph_verified`
and `hip_device_graph_rejected`. The last counts failed device index checks.
`hip_sort_workspace_max_bytes` and `hip_scan_workspace_max_bytes` are the
largest individual workspace requests seen, including transient storage.
They can overlap `graph_scratch`, which reports retained capacity.
Use the native allocation peak for measuring combined storage.

## Reuse caller buffers during graph replay

To measure the copies avoided, run `python -m bench.hip --scopes resident`
with `--replay staged` and `--replay direct`, each with its own `--output`
file. Compare the pair using `python -m bench.suite compare staged.json
direct.json --compare-hip-replay`. This requires identical binaries on
one device and successful replay of every timed call. It rejects a changed
staging byte count or a failed bitwise repeat. Keep HIP event profiles
separate from these runs.

To test experimental graph replay, set `TM_HIP_EXPERIMENTAL_GRAPH=1` before
starting Python. Setting `TM_GRAPH=0` disables it. The default replay path
copies inputs to persistent staging buffers and copies results back.
For an untiled resident calculation, opt into direct access with
`model.engine.static_io = True`. Reuse the input and output tensors at
the same addresses. For example, after the first call above, run

```python
model.engine.static_io = True
buffers = (out["energy"], out["forces"], out["dE_dstrain"])
for _ in range(4):
    model.compute_torch(*inputs, g.n_systems, version=version, out=buffers)
model.engine.check_geometry()
print(model.engine.memory_report())
```

A new key warms up eagerly before capture. Changing a captured position,
shift, cell or output address, the topology version or the requested
observables prevents a stale replay. A different stream also invalidates
the previous capture. Keep buffers alive until the caller stream has
finished. Direct access retains the completion wait on that stream.

Host-array calls and per-atom energies still use staging. Feature inputs,
polar evaluations, tiling and sender chunks run eagerly. Check
`experimental_graph_direct_replays` for actual replays. The cumulative
`experimental_graph_staging_bytes` and
`experimental_graph_staging_bytes_avoided` counters cover the input and
output copies at this boundary, including warm-up calls. They exclude
internal kernels and geometry checks. AMD hardware validation is pending.

## Compare symmetric contractions

The [HIPRTC guide](hip-runtime-preparation.md#compile-symmetric-contractions-on-demand)
covers opt-in generation, shared coefficient loads and the
`bench.hip --symcon` checks. The default uses the generic walk.

## Compare convolution kernels

The [convolution guide](hip-runtime-preparation.md#compile-convolution-kernels-on-demand)
covers the optional HIPRTC forward and receiver kernels, per-edge input
gradients, memory limits and timed dispatch checks.

## Check for GPU activity before timing

On Linux, use `python -m bench.hip --require-idle-samples` with your
benchmark options to require zero activity in four amdgpu samples before
and four after each worker. Check the selected device's PCI address and
allocation independently. The samples cannot detect all competing work.
Combine this with `--require-controlled` for CPU affinity and load.
See the [sampling procedure](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#check-gpu-activity-around-hip-timings)
for the exact checks, failure conditions and separate event profiles.

## Compare convolution senders

Before loading, set `TM_HIP_SENDER=wave` to give one workgroup of 32 or 64 lanes
a slab of a sender's channels. Each slab follows the original edge order.
The default `block` uses a workgroup per sender. Check
`model.engine.memory_report()["hip_sender_width"]` for the physical width
(zero for `block`). Both schedules use deterministic gathers. The wave
schedule needs accuracy and performance checks on both AMD families (#211).

Set `model.engine.sender_chunk_rows` to a positive number to split the untiled
backward pass into groups of that many receivers (#221). The default of zero
uses one pass. With fewer rows than atoms, both senders use the extra lists in
ascending receiver order. Grouping changes rounding. Reuse a nonnegative graph
version only while the topology is unchanged. Receiver tiling takes precedence.
Selecting chunks disables experimental graph replay. The memory report records
`sender_chunks`, `sender_chunk_builds` and `sender_chunk_bytes` (included in
`tile_lists`). The extra memory can outweigh any speedup.

## Fit a graph into memory

HIP defaults to untiled execution with checkpointing off. With the arena planner enabled, set a positive `model.engine.tile_rows` to limit receiver rows per tile. `keep_tiles=-1` lets available memory decide whether to retain backward values. `lazy_tile_lists=1` builds lists as needed. By default geometry and exact radial buffers remain graph-sized.

For eligible layers, `tile_geometry = 1` recomputes edge vectors, distances
and spherical harmonics per receiver tile. Mode `0` keeps them for the whole
graph, while `-1` follows the memory estimate or uses tiles with lazy lists.
The exact radial MLP still materialises graph-sized weights and uses full
geometry, even when harmonics are tiled. Check `engine.geometry_tiled` and the
`harmonics_tiled` and `radial_exact_planned` fields of `memory_report()`.

For exact evaluation, `radial_graph_weights` and
`radial_graph_derivatives` give the retained capacities in bytes. They
already count towards `op_workspaces`. Both `radial_view_weights` and
`radial_view_derivatives` remain zero on HIP. The `radial_exact_held`
total includes all four and the shared `radial_exact_scratch`. Keep these
overlapping counters separate when interpreting peaks.

Estimate the two graph-sized buffers before allocating a device. The CPU
command builds the same bulk graphs as `bench.hip`. It counts two scalars
per directed edge per output column across the radial operators. The
estimate excludes activations, scratch, skin edges, allocator rounding and
other model or graph buffers.

```bash
python -m bench.hip_radial --estimate model.tmace --repeats 1 2 4 8 --output sizes.json
```

With tiled geometry, `node_virial = 0` replaces the 72-byte per-atom virial
with tile and system sums for batches of up to 64 systems. The summation
order changes. Mode `-1` does this only with lazy lists. The default `1`
and batches above 64 systems use per-atom storage. `tile_virial_per_system`
reports the last choice and `tile_virial_bytes` the allocated capacity,
already included in `node_forces`. These modes await AMD hardware checks
(#231 and #232).

The `tiling` checks record both choices for 1, 64 and 65 systems in each
precision. Compare `capacity_saved` with the first per-atom call. It can
be negative after switching back because the engine may retain the system
accumulator. `stress_scaled` is the largest absolute stress difference
divided elementwise by one plus the absolute reference stress.

For experimental automatic sizing, leave `tile_rows = 0` and set
`auto_tile = True`. Set `reserve_external` in bytes for **future**
allocations beside the engine. Device free memory already reflects existing
external and library allocations. The estimate credits reusable engine buffers,
subtracts the reservation, and leaves a 15% margin. If no size fits, the call
raises `OutOfMemoryError`. Exact radial weights still have to fit.

The chooser checks free memory each call. Any decrease in the available
budget or an accumulated increase of at least 64 MiB triggers a fresh
estimate. `regrow_tiles = True` allows a second choice after a successful
tiled call, using the lower of current and previously measured free memory.
`tile_budget_free` and `tile_budget_available` report the most recent snapshot
and adjusted bytes. The choice is a planning estimate. It cannot guarantee
that another process will leave the memory free (#244).

With receiver tiling, `host_offload = 1` requests mapped pinned host memory
for eligible convolution inputs. The backward pass caches sender rows on
device and can prefetch them while the previous tile runs. Mode `-1`
requests offload only under device pressure. The default is `0`. Set
`TM_H_PREFETCH=0` before loading to compare serial transfers.

HIP asks the runtime for one contiguous device mapping. The host budget
reserves the larger of 4 GiB and 10% of available RAM, accounting for
Linux cgroup limits. With unknown headroom or failed mapping, fixed tiles
fall back to device storage if it fits. An automatic plan that needs the
host allocation raises `OutOfMemoryError`. Check `host_offload_active`,
`host_offload_refusals` (cumulative), `host_offload_cache` (device bytes)
and `host_offload_pinned` (host bytes). `release_workspace()` also returns
the mapped buffer. Transfer overlap and capacity still need AMD tests (#229).

For tiled layers that would replay a convolution, set `keep_tiles = 0`
and `tile_host_keep = 1` to save eligible intermediate values on the host.
A pair of device slots lets one tile copy while the other computes. Set
`TM_TILE_HOST_FRAC=0.5` before loading to request half the bytes, rounded
down to whole tiles. Mode `-1` selects a share from host and device budgets.
`TM_TILE_HOST_MB` sets an explicit automatic host budget in MiB. The default
mode `0` disables this path. Input offload takes priority when active.

Large buffers register in 128 MiB chunks on a worker. Each transfer waits
for its slice. A failed registration leaves the remaining pages available
for synchronous transfers. If the initial allocation fails, the layer
replays. `memory_report()` shows host bytes allocated (`tile_host_keep_capacity`),
registered (`tile_host_keep_pinned`) and transferred synchronously after a
registration failure (`tile_host_keep_pageable_transfers`, both directions
in the last call). `tile_host_keep_tiles` counts copied tiles across layers.
Tiled schedules bypass experimental graph replay. AMD validation is
pending (#242).

On a replaying layer, `keep_narrow` retains values up to a column count
and `recompute_inputs` rebuilds eligible graph-sized inputs before the
backward pass. Both are experimental on AMD and off by default (#243 and #245).
To compare with full replay, fix `tile_rows` and `keep_tiles = 0`, then try
`keep_narrow = 64` and `recompute_inputs = True` independently. In
`memory_report()`, `tile_kept_value_bytes` counts logical retained data,
`tile_replay_ops` counts operations per tile summed over layers, and
`tile_input_replay_ops` counts graph-sized reconstructions.

On an AMD device, collect both sweeps in the `tiling` field of
`environment.json` with the validation script.

```bash
python scripts/hip/validate.py --only-required --require tiling --output build/hip-tiling
```

The six replay cases span two precisions and three models. Each checks two
graphs with different edge counts and seven policies, including full retention
and narrow retention with input reconstruction. The embedding case also
changes features and switches input layouts. Compare `replay_ops_saved_per_tile`
and `node_arena_delta_bytes` with the first full replay on **the same graph**.
The latter uses live bytes. The `node_values` and `tile_arena` capacities can
remain high after an earlier plan. The logical kept values already occupy
part of the node allocation. These counters alone cannot establish peak
device memory or speed. The run requires all twelve measurement groups,
including the six virial cases, and rejects missing or skipped cases.

For timing, use a short-range H, C and O program, ROCm PyTorch and an
exclusive device. Start small enough to hold every layer.

```bash
turbomace bench hip-tiles --model model.tmace --precision fp64 --reps 4 --tile-rows 64 --columns 16 --samples 7 --output tiles.json
```

Each of six fresh processes prepares the same stored graph with a 0.4 Å
skin. The baseline replays intermediates and stores per-atom virials. The
other runs try per-system sums, narrow retention, graph input reconstruction,
both retention and reconstruction, and full retention. Each compares its
first output with CPU inference and verifies every repeated and rebuilt
result. Across policies only the per-system virial may differ within the
fp64 or fp32 tolerance of 1e-11 or 1e-6 respectively. The timed samples include synchronization and exclude
output copies and graph construction. The `radial` field records notices,
sampled table errors and tolerances for both engines. A rounding warning
remains visible even when all physical outputs pass. An exact fallback or a
change of table layout during this spline comparison invalidates the run.

`vs_replay` gives the ratio of median call times, the change in peak
TurboMACE-owned device bytes on repeated calls and the replay work saved
per MiB of logical values retained. The operation count sums slots per tile
across layers. It gives no weight to their relative cost. Zero
`graph_input_ops` or zero `logical_kept_bytes` can indicate an ineligible
policy for this model. Check the raw counters before interpreting a ratio.
Use the separate Torch and engine peaks to diagnose pressure. Keep the raw
samples and repeat the study before changing defaults.

Use `model.engine.auto_checkpoint = -1` to allow interaction-layer recomputation when the untiled estimate exceeds available memory. `release_workspace()` refreshes the estimate. Recovery requires a typed allocation failure. Extreme ROCm exhaustion can abort the process. See [Options and environment variables](../reference/configuration.md) for controls and [Test experimental HIP execution modes](hip-runtime-preparation.md) for experimental execution modes.
