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

## CUDA, 8 beads (µs per batch step)

`python -m bench.plumed_walkers --device cuda cpu --output bench/baselines/plumed-walkers-2026-12-15-b200.json`, the
same defaults, on main 239c6cc2 (all of #860–#875 merged).

**Setup:** Baskerville NCR `ncr-gpu09`, one NVIDIA B200 (driver 610.57.04) and 16 cores of a Xeon Platinum 8568Y+,
nothing else running in the job; one thread (`OMP_NUM_THREADS=1`, `PLUMED_NUM_THREADS=1`). PLUMED kernel 2.10.2,
binding 2.9.2, torch 2.9.1+cu130, Python 3.12.16. The CPU rows of the same run are next to the CUDA ones.

| Walkers | device (CUDA) | managed (CUDA) | managed (CPU) | CUDA − CPU | passthrough | print | metad |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 168 | 132 | 39 | 93 | 132 | 136 | 135 |
| 8 | 169 | 266 | 170 | 96 | 267 | 280 | 277 |
| 32 | 170 | 720 | 611 | 108 | 720 | 770 | 768 |
| 64 | 170 | 1380 | 1244 | 136 | 1386 | 1489 | 1480 |

(passthrough, print and metad are the CUDA columns.)

**Results:**
- **PLUMED costs the same per walker on both devices:** about 19.8 µs per walker on CUDA (1 to 64 walkers) and
  19.1 µs on the CPU. CUDA adds a step cost of about 93 µs at one walker, growing to 136 µs at 64. That is the
  centroids copied to the host, the forces copied back, and the synchronisation between them.
- **The device restraint is flat at 168–170 µs on CUDA**, against 54–63 µs on the CPU (launch overhead). With one
  walker PLUMED is faster than the device restraint on both devices. From 8 walkers the device restraint is faster:
  1.6× at 8 and 8.1× at 64 on CUDA.
- **Beads still don't matter:** on CUDA, 1 and 32 beads are within 1.4% of 8 in every row.
- **Variants on CUDA** match the CPU: passthrough is the same as managed, and a PRINT at every step or a direct METAD
  adds about 7%.
- **Setup** at 64 walkers (ms; device, managed, passthrough, print, metad) is the same on both devices: CUDA 0.1 |
  32.5 | 32.3 | 38.1 | 46.1, CPU 0.1 | 32.3 | 32.2 | 37.8 | 45.0.
- **The CPU rows repeat the first table within 3–4%** (39, 170, 611 and 1244 µs against 40, 176, 630 and 1281), on a
  different node of the same type.
