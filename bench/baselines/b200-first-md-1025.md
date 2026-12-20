# First native MD trajectory in fresh processes on B200 (#1025, from #896)

This covers two #1025 entries:
- "Measure the remaining MPA-0 first-trajectory costs in fp32 and mixed on B200 and check cold compilation
  separately…"
- "Measure first native MD runs in fresh processes separately from later model instances. Investigate lazy library
  costs and shared filesystem stalls…"

The previous study is [b200-overlap-896](b200-overlap-896.md).

**Results.**
- **The 50 ms target.** With populated caches the first 500-step MPA-0 trajectory costs 49 ms (fp32) and 51 ms
  (mixed) more than a warm one. #896 measured 52.95 and 54.55 ms. MP-0 costs 36–37 ms.
- **Most of it is per model, not per process.** A second model instance loaded later in the same process still
  pays 37–39 ms (MPA-0) or 23 ms (MP-0). Only 12–14 ms is a one-off process cost (lazy libraries, module loads).
- **No filesystem stalls.** A kernel cache on Baskerville's GPFS and the same cache on local NVMe give the same
  load, first-trajectory and extra times, to the millisecond.
- **Cold compilation is separate and large.**
  - With an empty TurboMACE kernel cache, the first trajectory pays 0.37–2.0 s.
  - With the CUDA driver's JIT cache also disabled, it pays 3.2 s (MPA-0 fp32), 3.7 s (MPA-0 mixed) and about
    1.0 s (MP-0).
  - The second instance in the process pays only its normal 23–40 ms, so compiled modules are reused within the
    process.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software:** engine main `d18b9766`, CUDA 13.3, Python 3.12.
- **Process:** each is a new Python process (`python -m bench.first_md`). It times the imports (median
  1.08 s) and CUDA context creation (median 241 ms). Then it handles two model instances in turn,
  each loaded from the same file.
- **Per instance:** the load, then five 500-step NVE trajectories of 512 Si atoms. Each starts from the same state:
  300 K velocities from seed 1405, 1 fs steps, centre-of-mass projection off, logging at both ends, final outputs
  retrieved.
- **Extra:** the first trajectory less the median of the other four. Each column is its own median.
- **Cache modes:**
  - *warm, GPFS:* the populated default kernel cache under the home directory;
  - *warm, local NVMe:* a copy of it on the job's `/tmp`;
  - *empty:* a new kernel cache directory per process, with `CUDA_CACHE_PATH` left warm;
  - *empty, `CUDA_CACHE_DISABLE=1`:* fully cold.
- **Order:** modes alternate in reverse order between rounds.
- **Repeats:** six processes per warm mode and two per cold mode.
- **Data:** [b200-first-md-1025.json](b200-first-md-1025.json).

## Results

| Model | Precision | Kernel cache | Processes | Load ms | First ms | Warm ms | Extra ms | Second instance: load, extra ms | Process wall s | Max RSS MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 | fp32 | warm, GPFS | 6 | 114 | 215 | 167 | 49 | 93, 37 | 4.05 | 1133 |
| MPA-0 | fp32 | warm, local NVMe | 6 | 114 | 215 | 167 | 49 | 94, 37 | 4.06 | 1132 |
| MPA-0 | fp32 | empty (driver JIT cache warm) | 2 | 116 | 537 | 167 | 370 | 94, 37 | 4.39 | 1223 |
| MPA-0 | fp32 | empty, `CUDA_CACHE_DISABLE=1` | 2 | 116 | 3400 | 167 | 3233 | 94, 38 | 7.29 | 1309 |
| MPA-0 | mixed | warm, GPFS | 6 | 114 | 211 | 161 | 51 | 94, 39 | 4.00 | 1134 |
| MPA-0 | mixed | warm, local NVMe | 6 | 113 | 211 | 161 | 51 | 94, 39 | 4.01 | 1133 |
| MPA-0 | mixed | empty (driver JIT cache warm) | 2 | 114 | 2182 | 161 | 2021 | 94, 40 | 6.00 | 1300 |
| MPA-0 | mixed | empty, `CUDA_CACHE_DISABLE=1` | 2 | 115 | 3885 | 161 | 3724 | 92, 39 | 7.68 | 1311 |
| MP-0 | fp32 | warm, GPFS | 6 | 69 | 122 | 85 | 37 | 54, 23 | 3.14 | 1027 |
| MP-0 | fp32 | warm, local NVMe | 6 | 69 | 121 | 85 | 36 | 54, 23 | 3.11 | 1026 |
| MP-0 | fp32 | empty (driver JIT cache warm) | 2 | 68 | 502 | 85 | 416 | 54, 23 | 3.49 | 1155 |
| MP-0 | fp32 | empty, `CUDA_CACHE_DISABLE=1` | 2 | 71 | 1054 | 85 | 969 | 56, 23 | 4.08 | 1170 |
| MP-0 | mixed | warm, GPFS | 6 | 68 | 124 | 87 | 37 | 54, 23 | 3.15 | 1027 |
| MP-0 | mixed | warm, local NVMe | 6 | 68 | 124 | 87 | 37 | 54, 23 | 3.13 | 1028 |
| MP-0 | mixed | empty (driver JIT cache warm) | 2 | 69 | 692 | 88 | 605 | 55, 23 | 3.70 | 1153 |
| MP-0 | mixed | empty, `CUDA_CACHE_DISABLE=1` | 2 | 68 | 1099 | 87 | 1012 | 55, 23 | 4.16 | 1170 |

## Reading the table

- **Per instance against per process.**
  - The first instance's extra (49–51 ms MPA-0, 36–37 ms MP-0) splits into a part every new model pays (the second
    instance's 37–39 / 23 ms) and a one-off process part of 12–14 ms.
  - The per-instance part grows with the model (MPA-0 > MP-0), so it is presumably model setup on the first
    trajectory (tables, buffers, graph capture) rather than library loading.
  - Reaching a uniform 50 ms or less for MPA-0 is therefore an instance-setup question.
- **Filesystem.** The warm GPFS and local NVMe rows agree to within 1 ms in every column, including model loading.
  The [tune-cache study](b200-tune-cache-1023.md) found the same for the calibration cache. No stall was visible on
  this filesystem.
- **Cold compilation.**
  - The empty-cache rows bound what a first run on a new machine or a new build pays.
  - The large gap between "empty" and "empty, driver cache disabled" shows that the driver's PTX-to-SASS JIT is the
    larger part on a clean machine.
  - Keeping `CUDA_CACHE_PATH` on persistent storage matters as much as the TurboMACE kernel cache. Where it points
    at job-local storage (as on Baskerville, `$TMPDIR/nv`), every new job pays the driver JIT once.
- **Memory.** Maximum RSS is about 1.1 GB warm. Cold processes peak higher, from compilation.

## Reproduction

```sh
python -m bench.first_md --model mpa0_medium.tmace mp0_medium.tmace --precision fp32 mixed \
    --modes warm local cold --repeats 6 --cold-repeats 2 --output first_md.json
python -m bench.first_md --model mpa0_medium.tmace mp0_medium.tmace --precision fp32 mixed \
    --modes coldest --repeats 0 --cold-repeats 2 --output first_md_coldest.json
```
