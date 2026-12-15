# PLUMED per step across walkers and beads, 15 December 2026 (#851)

`python -m bench.plumed_walkers --device cpu --output bench/baselines/plumed-walkers-2026-12-15.json`, defaults:
1, 8, 32 and 64 walkers, 1, 8 and 32 beads, 200 measured steps after 20 warm-ups, the median of three repeats.

**Setup:**
- **Hardware:** Baskerville NCR `ncr-gpu03`, Xeon Platinum 8568Y+, one thread (`OMP_NUM_THREADS=1`, `PLUMED_NUM_THREADS=1`), shared node.
- **Software:** PLUMED kernel 2.10.2, binding 2.10.0, torch 2.9.1+cu130, Python 3.12.16.
- **Code:** the tree of all open PLUMED PRs merged (#866–#875), which is what has passthrough inputs.
- **What one step does:** centroids, every walker's PLUMED evaluation and `update`, and the force back on the device. The model is not run.
- **System:** one water molecule per walker, with a restraint on the O-H distance.

## CPU, 8 beads (µs per batch step)

| Walkers | device | managed | passthrough | print | metad |
|---:|---:|---:|---:|---:|---:|
| 1 | 55 | 40 | 40 | 42 | 42 |
| 8 | 55 | 176 | 177 | 189 | 187 |
| 32 | 59 | 630 | 629 | 677 | 670 |
| 64 | 63 | 1281 | 1281 | 1383 | 1380 |

**Results:**
- **Beads don't matter:** 1 and 32 beads are within 1.3% of 8, since PLUMED sees the centroids only.
- **PLUMED costs about 20 µs per walker** on this CPU and grows linearly. At 64 walkers that is 1.28 ms per step.
- **The device restraint stays flat** at 53–64 µs. That is torch's per-call overhead on the CPU, so it is the slower one for a single walker.
- **Variants:**
  - passthrough costs the same as managed;
  - a PRINT at every step adds about 7%;
  - a direct METAD (PACE=10, up to 22 hills) adds about 7%.
- **Setup** at 64 walkers (ms; device, managed, passthrough, print, metad): 0.1 | 33.3 | 33.2 | 38.5 | 45.6. It is linear in walkers: one PLUMED context each.
- **Against the issue's i7-14700KF figures:** 18, 85, 311 and 636 µs at 1, 8, 32 and 64 walkers, with 4 beads and no PRINT. This Xeon is about 2× slower per walker.

The JSON holds every row: devices, bead counts, ranges and setup times.
