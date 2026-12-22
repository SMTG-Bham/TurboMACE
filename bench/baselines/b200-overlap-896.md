# Overlapping the first CUDA module load on B200 (#896)

For a 500-step silicon NVE trajectory, the median extra time on the
first integration fell from **108.17 to 48.71 ms**. With loading included,
the median time to the first result fell from 390.04 to 331.87 ms.
14 of 24 candidate processes reached 50 ms of extra time. The MPA-0
fp32 and mixed medians remained above that target.

## Fresh processes

| Metric | 500 steps, previous | 500 steps, candidate | 16 steps, previous | 16 steps, candidate |
|---|---:|---:|---:|---:|
| Model loading (ms) | 108.97 | 112.77 | 96.03 | 94.60 |
| First trajectory (ms) | 272.94 | 218.53 | 116.91 | 57.78 |
| Warm trajectory (ms) | 160.78 | 160.54 | 8.61 | 8.52 |
| Extra time (ms) | 108.17 | 48.71 | 108.60 | 47.68 |
| Load plus first trajectory (ms) | 390.04 | 331.87 | 201.83 | 155.48 |
| Warm atom-steps/s | 1,593,086 | 1,595,366 | 951,638 | 962,143 |
| Maximum RSS (bytes) | 1,000,583,168 | 1,044,783,104 | 998,846,464 | 1,042,968,576 |
| Maximum PyTorch allocation (bytes) | 1,540,096 | 1,540,096 | 919,552 | 919,552 |

The [individual processes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-runs.csv) used one model
each with populated on-disk caches. Report the first integration minus
the median of four subsequent integrations in that process. Take each
column's median independently except the two memory maxima. The 500-step
RSS increase of 44.2 MB (4.42%) accompanies concurrent CUDA code and host
weight loading. The trade-off saves 58.18 ms (14.9%) including loading.
Set `TM_CUDA_PRELOAD=0` before loading to avoid this concurrency.
PyTorch's counter excludes native CUDA allocations.

| Model and precision | Extra ms, previous → candidate | Load plus first ms, previous → candidate |
|---|---:|---:|
| MP-0 fp32 | 110.06 → 48.21 | 328.10 → 266.56 |
| MP-0 mixed | 108.91 → 48.71 | 331.39 → 271.67 |
| MP-0 fp64 | 86.65 → 45.30 | 391.75 → 352.63 |
| MPA-0 fp32 | 107.30 → 52.95 | 384.76 → 324.51 |
| MPA-0 mixed | 109.92 → 54.55 | 396.65 → 333.22 |
| MPA-0 fp64 | 79.38 → 46.31 | 449.03 → 413.56 |

On the first node (jobs 1015848 and 1015849), the 500-step median
extra time was 108.04 → 47.50 ms. On a second node with reversed order
(jobs 1015870 and 1015871), it was 108.34 → 49.43 ms. Shared nodes
can stall. The 621 ms extra time on one MP-0 fp32 candidate process
and the slow warm replay on one fp64 process are included. Short runs
used jobs 1015863 and 1015864.

Baskerville B200, Python 3.12.16, CUDA 13.3 and PyTorch 2.15.0+cu132.
The baseline was 70713d24. Both builds used the [native driver
protocol](b200-reduce-896.md) with the same inputs, seed 1405, 512 Si
atoms, 300 K and 1 fs per step. Each GPU ran both arms in balanced
order within each precision. Imports and CUDA context setup preceded
the timer. Results measure native TurboMACE, including final outputs.

## Mechanism

In job 1015800, an Nsight Systems trace of mixed MPA-0 attributed
24.01 ms to loading the node kernels and 5.43 ms to their first launch.
Additional CUDA code loads preceded the first graph and packed shifts.
The Python file loader now asks the driver for kernel attributes in a
worker while the host reads and lowers a model. This hint requires no
dummy data or kernel launches. The worker checks the requested CUDA
device and targets only SM100. Both the file read and the worker
finish before `load` returns. Passing an in-memory program bypasses
preloading. No kernels are reused across devices by TurboMACE.

An early trial loading only the node module was inconclusive. Its two
runs stalled for 151 and 782 ms in job 1015819. A subsequent profile
(job 1015832) confirmed that querying node, graph, engine, convolution
and radial modules removed the large first-use load from integration.
The production change also avoids duplicate JIT source generation
during graph-only preparation on SM100 and accumulates each hidden
projection row contiguously before transposing it.

In [separate 16-step controls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-controls.csv) on mixed
MPA-0, turning on module loading in the same build reduced overhead
from 101.06 to 55.76 ms for a fresh process. A second model in those
processes took 32.79 and 32.36 ms respectively. An empty TurboMACE
kernel cache produced 1,658 ms and 283 ms extra time for the previous
and candidate builds respectively. The latter ran second on a shared
node with a shared NVIDIA driver cache. Those single observations do
not establish a compiler speedup or a 50 ms target for an empty cache.

## Checks

All [six performance comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-suite.csv) passed
on the same GPU per test, with a worst warm slowdown of 0.049%.
The CPU-only build and tests covering loader fallback, native reading,
HIP host routing and optional runtimes passed 83 tests with four skips.
This did not exercise AMD GPUs. Strict Sphinx still reported the four
pre-existing missing PIMD and relaxation API references.


Job 1015852 passed 66 tests including the optional NVRTC path, JIT
cache, basis, NVE and loader checks. All [36 deterministic runs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-parity.csv)
matched 70713d24 exactly for final positions, velocities, energy, forces,
stress, logs, rebuilds, chunk counts and host synchronisations.
All [300 oracle comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-accuracy.csv) passed on the
same fixtures and tolerances as the [earlier study](b200-nve-896.md).
Maximum absolute errors against saved fp64 mace-torch references were
1.99e-7 eV/atom, 7.70e-6 eV/Å and 5.28e-8 eV/Å³.

Two concurrent B200 loaders in job 1015891 started each caller on
the other device and selected distinct explicit device indices. Results
matched across devices for mixed MPA-0 and fp64 and fp32 MP-0.

## Single-model MD follow-up

In job 1015861 an import profile of the first 16-step MPA-0 mixed run
attributed 6.99 ms to importing the committee module and dependencies.
The MD driver now returns early from the committee check for the exact
TurboMACE type. Subclasses, composite potentials and adapters still go
through the original type check. No potential or integrator changed.

Jobs 1015893 and 1015896 compared 58fa4862 (`candidate`) with this
Python-only change (`guard30`) on the same GPU within each job. The
[24 fresh processes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-overlap-896-guard.csv) used the 500-step
protocol above. The checkout disabled writing bytecode and had no
cached committee bytecode. An installed wheel with cached bytecode
can see a smaller benefit.

| Median unless specified | Previous | Single-model guard |
|---|---:|---:|
| Incremental startup (ms) | 48.65 | 41.51 |
| Load plus first trajectory (ms) | 332.00 | 324.76 |
| Warm trajectory (ms) | 160.50 | 160.63 |
| Warm atom-steps/s | 1,595,853 | 1,594,560 |
| Maximum RSS (bytes) | 1,044,410,368 | 1,044,017,152 |
| Maximum PyTorch allocation (bytes) | 1,540,096 | 1,540,096 |
| Processes below 50 ms | 8/12 | 11/12 |

One MPA-0 mixed run still took 53.86 ms extra, including a slower
first integration. The committee and MD tests passed 67 cases with
one skip. A separate test checks that the single-model path still
works with the committee module unavailable.
