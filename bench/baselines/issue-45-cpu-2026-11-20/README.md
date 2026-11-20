# Issue 45 CPU driver timings

Single-threaded Intel Core i7-14700KF on Linux, pinned to logical CPU 2. The comparison
used the Python drivers from `929aba08` and `7cfe4c73` with the same compiled CPU
extension, single-threaded BLAS and the same fp32 two-interaction MACE fixture. The
cell is periodic, with six neighbours per atom. Both methods ran at fixed cell.
The comparison measures the existing single-model driver after the addition of composition.

| Atoms | Driver | Before (ms/step) | After (ms/step) | Wall-time change | After (atom-steps/s) | After peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | Nosé–Hoover chain MD | 3.46 | 3.44 | -0.59% | 290,983 | 230.4 |
| 1,000 | Gradient descent | 2.88 | 2.87 | -0.32% | 348,257 | 231.3 |
| 100,000 | Nosé–Hoover chain MD | 346.63 | 342.09 | -1.31% | 292,321 | 491.1 |
| 100,000 | Gradient descent | 337.09 | 335.52 | -0.47% | 298,042 | 500.9 |

Each entry is the median of five complete runs after one warm-up, including neighbour
construction and driver setup. Runs used 12 steps at 1,000 atoms and three at 100,000.
The process had a 4 GiB virtual-memory limit. The first baseline process also created
the shared model before timing, so its peak RSS includes model export. Raw times and
process peaks are in [measurements.json](measurements.json).

Run [measure.py](measure.py) in each checkout with the same native build. Use the same
model file for both runs. Set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` to export the seeded
synthetic fixture on the first run with the repository's e3nn version.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
taskset -c 2 python measure.py 1000 /tmp/issue45-tiny.tmace
taskset -c 2 python measure.py 100000 /tmp/issue45-tiny.tmace
```
