# Resident ROCm first-order autograd (#251)

The existing `torch_op.energy` VJP passes resident ROCm qualification on MI210
(`gfx90a`, wave64, ROCm 6.3.4). It already delegates forward to `compute_torch`;
no native kernel, backward formula or accuracy tolerance changed. The Python
boundary now preserves the original version type for strict resident validation
and rejects differentiable Cartesian shifts rather than silently dropping their gradient.

The candidate is squash base `83ad849b5ebe9faef66c6b4ce9200ff4d5c048d8` plus this
Python change. It reuses qualified HIP `b3af1cc6…b238` and CPU core `c235bfec…dddf`.
Source proofs before and after timing match all 1,097 snapshot files; the
controller exits zero. The same native/core/runtime/model and graph serve each
before/after comparison. Raw files and exact identities are indexed in [evidence.json](evidence.json).

## Correctness and lifetime

Four actual GPU cases pass in 6.86 seconds, with no skips: fp64/fp32 features ×
exact/spline radial evaluation, float64 resident geometry, 22 atoms in three
systems. Incoming energy weights are `[2, -0.5, 1.25]`. The VJP equals weighted
negative native forces bit for bit, and agrees with central differences of
independent public MACE float64 energies at three coordinates across the systems.
The existing force gates remain 1e-9 for fp64 exact, 6e-7 for fp64 spline and
5e-6 for fp32, scaled by the specified energy weights/reference magnitude.
The independent MACE finite difference is separately checked against MACE forces.
This avoids using quantized fp32 energy differences as a force oracle.

Forward runs on one caller stream. A different stream perturbs one atom by
0.05 Å, evaluates again and releases native workspace before the original
backward. The new forces must differ; the original saved-force VJP remains exact.
Normal Torch stream dependencies are explicit. All compared outputs must be finite.

Twenty focused host contracts pass across the original selection and one added
weight-gradient test. They include float32/float64 position dtype handling,
nonlinear losses, gradcheck, higher-derivative rejection, unsupported shift/cell/
charge gradients and strict version forwarding. Exported engine weights are fixed,
not trainable Tensor inputs; asking for an engine-only weight gradient raises
Torch's unused-input error. Ordinary energy-loss coefficients remain Torch inputs.

This qualifies first-order position VJPs, not Hessians, model training, cell/charge
derivatives, resident dispersion, trained foundation-model accuracy or Radeon/wave32.
Existing #202 findings and all other backend scope limits remain unchanged.

## Measured wrapper cost

Exclusive allocation 15891539, device UUID `0x6f2327d18f86aa35`, 12 November 2026
14:45:32–14:46:19 UTC. One OpenMP/BLAS thread; native profiling unset. Each path
has five warmups and seven rotating-order blocks of five calls: 35 measured calls
per path. The reference wrapper is the exact base-83 file. Direct forward requests
energy and forces; wrapper timings include forward, weighted loss and backward.

| Feature/radial | Direct E/F ms | Base wrapper ms | Candidate ms | Change | Candidate atom-steps/s | Native peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32/exact | 6.520 | 6.736 | 6.719 | -0.256% | 3274.5 | 4199724 |
| fp32/spline | 6.584 | 6.811 | 6.800 | -0.162% | 3235.2 | 5314340 |
| fp64/exact | 6.820 | 7.031 | 7.039 | +0.123% | 3125.3 | 8235744 |
| fp64/spline | 6.943 | 7.149 | 7.164 | +0.199% | 3071.1 | 10464932 |

All four before/after wrapper comparisons pass the unchanged 3% cutoff. Native
capacity and Torch allocated peaks match between the old and new wrappers. Torch
allocated peak is 56,320 bytes for either wrapper versus 51,712 for direct E/F;
this includes saved outputs and backward intermediates. Native requested capacity
excludes Torch, runtime/driver, BLAS, external buffers, pinned memory and padding.
Whole-process RSS peaks range 2,081,016–2,089,008 KiB, including imports and oracle
setup; these are not incremental host-memory costs or whole-device VRAM peaks.

One separate fp64/exact profile records 30 forward/backward calls. Inside the
annotated range it records 30 `hipMemGetInfo` queries and no traced copy,
allocation or synchronization API. Its explicit completion boundary is outside
that range. Profile times are not used in the wall comparison. Measurements use
warmed immutable topology version 501; first/new/default-negative topology may block.
No general workflow speedup or new default-engine benchmark result is claimed.

## Evidence and reproduction

Full raw evidence stays in the two ignored local archives in [evidence.json](evidence.json),
including original/candidate wrapper source, the four GPU results, timing driver,
four timing reports, profile and source/runtime proofs. No raw logs, traces, native
binaries or model weights are committed. Copy the archives before reproducing elsewhere.

Restore each archive into its own ignored directory and verify the embedded inventory:

```bash
ARCHIVE=/mnt/d/TurboMACE/wt/amd-engine-plan/build/amd-next-set/evidence-r2/raw.tar.xz
printf '%s  %s\n' c0c0569a9395349cdc99790738ad5a22c8f33542644ed8ee0e2cf75529ddaf57 "$ARCHIVE" | sha256sum -c -
mkdir -p build/autograd-evidence-r2
tar -xJf "$ARCHIVE" -C build/autograd-evidence-r2
python - <<'PY'
import hashlib,json,pathlib
root=pathlib.Path('build/autograd-evidence-r2')
index=(root/'inventory.json').read_bytes()
assert hashlib.sha256(index).hexdigest()=='04641430d2ade6dcc4e3dbd005806c494672d1502ea988d83f18f1898e9e026a'
for name,row in json.loads(index)['files'].items():
    data=(root/name).read_bytes()
    assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']
PY
```

On a matching ROCm system with the exact retained native/core snapshot:

```bash
python -m pytest -q tests/backends/hip/test_hip_autograd.py
python build/autograd/bench_autograd.py --precision fp64 --radial exact \
  --native-sha256 b3af1cc6469ddc60b31a3d0bfa595140c9a5e2b47ebab9ba96a8c5e583ccb238 \
  --output build/new-autograd-fp64-exact.json --profile
```

The benchmark helper and exact baseline wrapper are archive-only under
`deploy/251/build/autograd/` in R1; restore them beneath the candidate's
`build/autograd/`. Repeat the benchmark command for the other three feature/radial
modes without profiling. Preserved R2 `bench251-worker.sh` records the actual
isolated launcher, source guards and four commands. Missing hardware is not a
passing GPU qualification.
