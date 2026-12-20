# Storing six-pair grid hints on a network filesystem (#1024, from #929)

The #1024 entry is: "Measure the cost of storing six-pair grid hints on slow network filesystems and compare
against the saved search time (#929)." See [cuda-six-pair-929](cuda-six-pair-929.md) for the hints themselves.

**Results.**
- **Filesystem cost is small.** On Baskerville's GPFS, storing a 3,160-byte `.grid` hint takes 0.23 ms against
  0.03 ms on the job's local NVMe. A first write costs 0.35–0.50 ms more on GPFS than on local disk.
- **A hit saves 17–22 ms** of the first evaluation on either filesystem.
- **The write cost is the key, not the disk.** A first write adds 4.6–5.2 ms to a run without the cache. Most of
  that is the SHA-256 key over the model weights (about 4.5 ms), which a hit also pays.
- **Break-even.** A filesystem would need to take about 17 ms per store, about 75× this GPFS, before a single
  later hit failed to repay the write.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software and model:** engine main `d18b9766`, CUDA 13.3, MPA-0 medium fp64.
- **Inputs:** the #929 inputs from `bench.compare_native._reference_atoms`:
  - BaTiO₃ 20,480 atoms;
  - the Si 4,096 geometry with atomic numbers 13, 28 and 29 in turn.
  Both have uniform displacements up to 0.003 Å per coordinate (NumPy seed 159), and both build six Agnesi pair
  tables.
- **Driver:** `python -m bench.grid_hint_store` primes each kernel-cache directory with the compiled kernels. It
  checks under `TM_DEBUG` that the first preparation searches and the second reports `validated cached grid`.
- **Arms:** six rounds of fresh processes, one model each:
  - `off`: `TM_TABLE_CACHE=0`;
  - `write`: the `.grid` file deleted, so the run searches, misses and stores;
  - `hit`: the file the write arm left.
  The arm order rotates and the two directories alternate between rounds.
- **Timing:** the first `compute` with energy, forces and stress, plus device synchronisation. Imports and the
  model load are excluded.
- **Directories:**
  - GPFS: a directory under `/bask`, the same filesystem as the default `~/.cache/turbomace/kernels`;
  - local: the job's NVMe `/tmp`.
- **Store and lookup columns:** 400 repetitions of the system calls `cache::store` and `cache::load` make,
  with the real file size. The store is a unique temporary file, write, close and rename. The lookup is open, read
  and close.

## First evaluation (median of 6 processes, ms)

| Input | Cache directory | Off | Write | Hit | Write − off | Saved by a hit | Store µs (p95) | Lookup µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BaTiO₃ 20,480 | GPFS (/bask) | 100.06 | 105.27 | 83.34 | +5.21 | 16.73 | 228 (276) | 15.1 |
| BaTiO₃ 20,480 | local NVMe (/tmp) | 99.59 | 104.30 | 82.90 | +4.71 | 16.69 | 34 (40) | 4.3 |
| Al/Ni/Cu 4,096 | GPFS (/bask) | 87.36 | 92.29 | 65.58 | +4.92 | 21.79 | 227 (268) | 15.0 |
| Al/Ni/Cu 4,096 | local NVMe (/tmp) | 87.26 | 91.82 | 65.44 | +4.57 | 21.82 | 34 (40) | 4.3 |

Every run of an input gave the same energy, and the spline error was unchanged by the hint. Per-run data:
[b200-grid-hint-store-1024.csv](b200-grid-hint-store-1024.csv).

## Where the write cost goes

`TM_PROFILE` splits the device builder's phases. This was one process per arm, on local NVMe.

| Input | Search phase: off → write → hit (ms) | Fill (ms) |
|---|---|---:|
| BaTiO₃ 20,480 | 30.0 → 34.7 → 10.8 | 6.5–8.8 |
| Al/Ni/Cu 4,096 | 35.8 → 41.1 → 12.6 | 7.7–7.8 |

- **The extra ~5 ms in the write arm is mostly the key.** `tb_grid_key` hashes the radial weights and the table
  settings. A miss adds only the failed lookup (about 15 µs on GPFS) and the store.
- **A hit pays the same key** plus a validation of every retained segment, and skips the adaptive search.
- **The filesystem share is a tenth of the key.** The store's 0.2 ms on GPFS is under 5% of the write cost and
  about 1% of the saving per hit.

## What would change the answer

- **A slower filesystem.** A store above about 17 ms would lose on a one-off load with one later hit. That is
  roughly the size of the saving. Plain NFS or an object-store FUSE mount with high metadata latency could reach it.
  This one doesn't. `TM_KERNEL_CACHE=/local/dir` or `TM_TABLE_CACHE=0` avoid it.
- **One-off loads.** A job that never reloads the model pays only the key, about 5% of the first call, and never
  benefits. The cost is the same on any filesystem.
- **Many element sets.** Each set stores its own 3 kB hint, so the directory grows slowly. Lookups stay at 15 µs.

## Reproduction

```sh
python -m bench.grid_hint_store $TM_REPEATED_MPA0 --dirs gpfs=/bask/.../new-dir local=$TMPDIR/new-dir \
    --rounds 6 --micro 400 --output grid-hints.json
```

Each `--dirs` path must be new or made by an earlier run of the script; it refuses to wipe any other directory.
