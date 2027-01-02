# MP-0 medium CUDA fp32 exact radial projection

18 December 2026. Both loaders already remove eight angular paths whose
linear weights become zero in float32. The candidate also shortens the
second radial group's final matrix from 64 × 1,280 to 64 × 256. The first
512 outputs and all retained offsets stay in place. For each directed
edge, 1,024 fewer weights and distance derivatives save 8,192 bytes of
logical fp32 storage. The on-disk program retains every column.

## Reproduction

Control `591589e21dd77ee73fb713ea6f29f2b484c231b7`. The candidate uses
the same revision with these two Python files identified by Git blob.

| File under python/turbomace | Candidate blob |
|---|---|
| model.py | `19e10899ac23ebc26ab07ef051ba13e7027f3e12` |
| _zero_projection.py | `0cc7485b5e403dc0d7d1708fe5d3ee846ba1c804` |

Both loaders used the same native extension on each device. The full
MP-0 medium export had SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.

| GPU | Run | Native extension SHA-256 |
|---|---|---|
| RTX 3060 | WSL2 | `3c2f082054939efeb39f52b04dda699909bea2128a03e4739b13b81d247d9aa3` |
| A100 SXM4 80GB | BlueBEAR 65090851 | `2aa3efcdedff85862bb987739370914c2fe6bfb5da2ba6e2227ddb00a8756058` |
| B200 | Baskerville 1022698 | `e277550ae5b2b63f2a1e4950420d947d3fefb2fdce3739019275ac19d2660c9f` |

Use the [same configuration](../configs/cuda_zero_projection_exact.json)
for each loader. Set `tag` to `baseline` or `candidate` for the run.

```sh
python -m bench.suite run --config bench/configs/cuda_zero_projection_exact.json \
    --model mp0_medium.tmace --require-all --output "$tag.json"
python -m bench.suite compare baseline.json candidate.json
TM_REPEATED_MP0=mp0_medium.tmace python -m pytest -q tests/backends/cuda/test_zero_projection.py
git show 1d37e3a67:proofs/RadialPrefix.lean | lean --stdin
```

## Cached graph results

One graph, energy, forces and stress. Each row compares synchronized
median wall time over nine samples of 35 calls after 100 warm-ups.
The control ran first. No other GPU compute process was listed at launch.
The desktop also drives a display. All 12 comparisons passed the 3% gate.

| GPU | Atoms | ms before → after | Time saved | Atom-steps/s before → after | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 64 | 0.9518 → 0.8262 | 13.2% | 67,244 → 77,462 | 4472 → 4334 | 1896 → 1868 |
| RTX 3060 | 216 | 2.5885 → 2.2295 | 13.9% | 83,445 → 96,884 | 4343 → 4337 | 2000 → 1932 |
| RTX 3060 | 512 | 5.8657 → 5.0678 | 13.6% | 87,287 → 101,029 | 4346 → 4337 | 2214 → 2030 |
| RTX 3060 | 1000 | 11.4478 → 9.7147 | 15.1% | 87,353 → 102,937 | 4341 → 4344 | 2586 → 2230 |
| A100 | 64 | 0.4044 → 0.3295 | 18.5% | 158,240 → 194,220 | 1085 → 968 | 500 → 472 |
| A100 | 216 | 0.7949 → 0.6290 | 20.9% | 271,735 → 343,403 | 964 → 966 | 604 → 536 |
| A100 | 512 | 1.4016 → 1.0639 | 24.1% | 365,302 → 481,249 | 967 → 967 | 818 → 634 |
| A100 | 1000 | 2.5872 → 1.9365 | 25.1% | 386,523 → 516,388 | 973 → 965 | 1190 → 834 |
| B200 | 64 | 0.1957 → 0.1731 | 11.6% | 326,984 → 369,738 | 1202 → 1086 | 762 → 734 |
| B200 | 216 | 0.4008 → 0.3110 | 22.4% | 538,912 → 694,466 | 1086 → 1085 | 866 → 798 |
| B200 | 512 | 0.6944 → 0.5442 | 21.6% | 737,353 → 940,832 | 1086 → 1084 | 1080 → 896 |
| B200 | 1000 | 1.2390 → 0.9491 | 23.4% | 807,091 → 1,053,639 | 1091 → 1088 | 1452 → 1096 |

Peak RSS covers the worker through timing, before CPU validation.
Device usage is a device-wide snapshot after timing, including native
allocations. The suite cannot measure native GPU peak memory. PyTorch
allocation peaks were unchanged at 100,352, 331,264, 773,632 and
1,507,840 bytes in ascending size order.

In separate `TM_PROFILE=1` runs on 1,000 atoms and 44,536 edges, median
forward radial time over the last 30 of 41 calls fell from 8.777 to
7.143 ms on RTX 3060, 1.879 to 1.165 ms on A100 and 0.812 to 0.519 ms
on B200. Separate CUDA event runs with five groups of 30 calls also
showed lower median time at every size.

## Accuracy and scope

Across all candidate cases, maximum absolute differences from TurboMACE
CPU exact were 1.29e-7 eV/atom, 3.57e-6 eV/Å for force components and
7.94e-9 eV/Å³ for stress components, rounded up. The suite limits were
2e-5, 2e-4 and 2e-5 respectively. This checks backend parity.
The focused tests compare the new loader directly with the previous
projection pruning on full, Si and Si/O exports. The B200 passed all
36 tests in job 1022700. The RTX 3060 passed 28 with eight SM100 skips.

The [proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialPrefix.lean) covers independent column
evaluation and instruction reads, assuming a fixed dot product order.
CUDA reductions may still round differently. Spline grid construction
uses all columns, so this change leaves spline inference alone. The
screened MPA-0, OMAT-0 and r2SCAN programs retained live angular paths.
