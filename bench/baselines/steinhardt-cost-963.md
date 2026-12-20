# Steinhardt Q6 cost alongside a resident MACE call (#963)

The Steinhardt CV sums over every ordered pair of its sites, so its cost and memory grow as N². On one B200 with
every atom a site, a CUDA graph replay of the local Q6 value and gradients took 0.92 ms at 108 atoms and 14.1 ms
(fp32) or 19.2 ms (fp64) at 2,048. The resident MP-0 medium force and virial call on the same cell took 0.10–0.50 ms.
On 8 CPU threads the CV costs 1.1–4.3× the model up to 864 atoms.

| Atoms | Directed pairs | CPU fp32 / fp64 CV, ms | CPU model, ms | B200 fp32 / fp64 replay, ms | B200 eager fp32, ms | B200 model, ms | B200 peak fp32 / fp64, MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 108 | 11,556 | 7.3 / 9.0 | 6.5 | 0.92 / 0.96 | 4.03 | 0.104 | 15 / 13 |
| 256 | 65,280 | 25.5 / 42.1 | 15.4 | 0.94 / 1.02 | 4.08 | 0.139 | 39 / 77 |
| 500 | 249,500 | 72.7 / 101.4 | 29.0 | 1.34 / 1.60 | 4.16 | 0.178 | 150 / 295 |
| 864 | 745,632 | 210.8 / 294.1 | 49.0 | 2.57 / 3.35 | 4.66 | 0.262 | 446 / 876 |
| 1,372 | 1,881,012 | — | — | 6.02 / 8.29 | 6.86 | 0.399 | 1,120 / 2,176 |
| 2,048 | 4,192,256 | — | — | 14.12 / 19.25 | 14.53 | 0.501 | 2,469 / 4,805 |

Local and global modes cost the same to within 7% on CPU (global mostly the slower) and 1.3% on the B200. The table shows the local mode; the log
lines below include both.

## What it shows

- **B200.**
  - Graph replay sits at a floor of about 0.9 ms up to 256 atoms, and grows as N² from 864 atoms.
  - Eager calls are launch-bound at about 4 ms up to 500 atoms.
  - Peak memory is about 600 bytes per directed pair in fp32 and 1.2 kB in fp64: 2.4 GiB and 4.7 GiB at
    2,048 atoms.
  - Against the model, the CV costs 9× at 108 atoms, 7.5× at 500 and 28× at 2,048 (fp32 replay).
- **CPU.** The CV costs 1.1× the model at 108 atoms and 2.5× at 500 in fp32, and 4.3× at 864 atoms. fp64 adds
  23–65%. Peak RSS is not reported: `ru_maxrss` only rises within the process, so the deltas are not meaningful.
- **When to use it.** A Q6 CV over all atoms is affordable next to MACE up to a few hundred atoms on CPU. On a B200
  it dominates the step at every size. For larger systems, restrict the sites (a nucleus region) or use a
  neighbour-list version. The latter is not implemented.

## Protocol

- **Hardware and software:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200 and 8 pinned Xeon 8568Y+ threads,
  with torch 2.9.1+cu130 for CUDA and torch 2.8.0+cpu for CPU. The engine is main `d18b9766` plus this branch.
- **Structures:** fcc Cu, a = 3.61 Å, n × n × n conventional cells, rattled by 0.1 Å (seed 963).
- **CV:** `cv.Steinhardt(range(N), 3.0, l=6, mode=..., cutoff=3.4)`. Every atom is a site. r0 is 3.0 Å, between
  the first (2.55 Å) and second (3.61 Å) shells, and the cut is at 3.4 Å.
- **Timing:** each value includes the Cartesian gradient and the strain derivative. Times are medians of 30 calls
  after 5 warm-ups, synchronised before and after each call.
- **Model:** MP-0 medium fp32, `compute_graph` on a resident device graph, with forces and virial.
- **Peak memory:** CUDA peak is `max_memory_allocated` above the allocation before binding.

```sh
python -m bench.collective_variables --model mp-0-medium.tmace --device cuda --steinhardt 108 256 500 864 1372 2048
OMP_NUM_THREADS=8 python -m bench.collective_variables --model mp-0-medium.tmace --device cpu --steinhardt 108 256 500 864
```

**Not covered:** A100, which this cluster doesn't have.

## Raw output

```text
B200 steinhardt atoms 108 pairs 11556 float32 local Q6 0.5430 eager ms 4.030 replay ms 0.919 peak MiB 15.0 model ms 0.104
B200 steinhardt atoms 108 pairs 11556 float32 global Q6 0.5371 eager ms 4.037 replay ms 0.922 peak MiB 6.9 model ms 0.104
B200 steinhardt atoms 108 pairs 11556 float64 local Q6 0.5430 eager ms 4.031 replay ms 0.957 peak MiB 13.4 model ms 0.104
B200 steinhardt atoms 108 pairs 11556 float64 global Q6 0.5371 eager ms 4.025 replay ms 0.961 peak MiB 13.4 model ms 0.104
B200 steinhardt atoms 256 pairs 65280 float32 local Q6 0.5454 eager ms 4.077 replay ms 0.945 peak MiB 39.1 model ms 0.139
B200 steinhardt atoms 256 pairs 65280 float32 global Q6 0.5397 eager ms 4.066 replay ms 0.953 peak MiB 39.1 model ms 0.139
B200 steinhardt atoms 256 pairs 65280 float64 local Q6 0.5454 eager ms 4.022 replay ms 1.021 peak MiB 76.6 model ms 0.139
B200 steinhardt atoms 256 pairs 65280 float64 global Q6 0.5397 eager ms 4.038 replay ms 1.034 peak MiB 76.6 model ms 0.139
B200 steinhardt atoms 500 pairs 249500 float32 local Q6 0.5443 eager ms 4.157 replay ms 1.342 peak MiB 149.5 model ms 0.178
B200 steinhardt atoms 500 pairs 249500 float32 global Q6 0.5386 eager ms 4.169 replay ms 1.349 peak MiB 149.5 model ms 0.178
B200 steinhardt atoms 500 pairs 249500 float64 local Q6 0.5443 eager ms 4.050 replay ms 1.602 peak MiB 294.7 model ms 0.178
B200 steinhardt atoms 500 pairs 249500 float64 global Q6 0.5386 eager ms 4.054 replay ms 1.61 peak MiB 294.7 model ms 0.178
B200 steinhardt atoms 864 pairs 745632 float32 local Q6 0.5428 eager ms 4.660 replay ms 2.573 peak MiB 446.1 model ms 0.262
B200 steinhardt atoms 864 pairs 745632 float32 global Q6 0.5369 eager ms 4.651 replay ms 2.572 peak MiB 446.1 model ms 0.262
B200 steinhardt atoms 864 pairs 745632 float64 local Q6 0.5428 eager ms 4.959 replay ms 3.353 peak MiB 876.3 model ms 0.262
B200 steinhardt atoms 864 pairs 745632 float64 global Q6 0.5369 eager ms 4.954 replay ms 3.36 peak MiB 876.3 model ms 0.262
B200 steinhardt atoms 1372 pairs 1881012 float32 local Q6 0.5430 eager ms 6.857 replay ms 6.016 peak MiB 1120.4 model ms 0.399
B200 steinhardt atoms 1372 pairs 1881012 float32 global Q6 0.5368 eager ms 6.832 replay ms 6.007 peak MiB 1120.4 model ms 0.399
B200 steinhardt atoms 1372 pairs 1881012 float64 local Q6 0.5430 eager ms 8.693 replay ms 8.294 peak MiB 2175.9 model ms 0.399
B200 steinhardt atoms 1372 pairs 1881012 float64 global Q6 0.5368 eager ms 8.676 replay ms 8.287 peak MiB 2175.9 model ms 0.399
B200 steinhardt atoms 2048 pairs 4192256 float32 local Q6 0.5433 eager ms 14.531 replay ms 14.115 peak MiB 2468.6 model ms 0.501
B200 steinhardt atoms 2048 pairs 4192256 float32 global Q6 0.5374 eager ms 14.487 replay ms 14.066 peak MiB 2468.6 model ms 0.501
B200 steinhardt atoms 2048 pairs 4192256 float64 local Q6 0.5433 eager ms 19.644 replay ms 19.249 peak MiB 4804.6 model ms 0.501
B200 steinhardt atoms 2048 pairs 4192256 float64 global Q6 0.5374 eager ms 19.608 replay ms 19.216 peak MiB 4804.6 model ms 0.501
CPU  steinhardt atoms 108 pairs 11556 float32 local Q6 0.5430 eager ms 7.348 replay ms None peak MiB 0.0 model ms 6.534
CPU  steinhardt atoms 108 pairs 11556 float32 global Q6 0.5371 eager ms 7.342 replay ms None peak MiB 0.0 model ms 6.534
CPU  steinhardt atoms 108 pairs 11556 float64 local Q6 0.5430 eager ms 9.014 replay ms None peak MiB 0.0 model ms 6.534
CPU  steinhardt atoms 108 pairs 11556 float64 global Q6 0.5371 eager ms 9.044 replay ms None peak MiB 0.0 model ms 6.534
CPU  steinhardt atoms 256 pairs 65280 float32 local Q6 0.5454 eager ms 25.512 replay ms None peak MiB 0.0 model ms 15.400
CPU  steinhardt atoms 256 pairs 65280 float32 global Q6 0.5397 eager ms 26.126 replay ms None peak MiB 0.0 model ms 15.400
CPU  steinhardt atoms 256 pairs 65280 float64 local Q6 0.5454 eager ms 42.123 replay ms None peak MiB 0.0 model ms 15.400
CPU  steinhardt atoms 256 pairs 65280 float64 global Q6 0.5397 eager ms 42.190 replay ms None peak MiB 0.0 model ms 15.400
CPU  steinhardt atoms 500 pairs 249500 float32 local Q6 0.5443 eager ms 72.700 replay ms None peak MiB 43.7 model ms 29.046
CPU  steinhardt atoms 500 pairs 249500 float32 global Q6 0.5386 eager ms 76.401 replay ms None peak MiB 31.5 model ms 29.046
CPU  steinhardt atoms 500 pairs 249500 float64 local Q6 0.5443 eager ms 101.433 replay ms None peak MiB 179.2 model ms 29.046
CPU  steinhardt atoms 500 pairs 249500 float64 global Q6 0.5386 eager ms 105.785 replay ms None peak MiB 61.0 model ms 29.046
CPU  steinhardt atoms 864 pairs 745632 float32 local Q6 0.5428 eager ms 210.836 replay ms None peak MiB 172.9 model ms 49.007
CPU  steinhardt atoms 864 pairs 745632 float32 global Q6 0.5369 eager ms 220.978 replay ms None peak MiB 2.9 model ms 49.007
CPU  steinhardt atoms 864 pairs 745632 float64 local Q6 0.5428 eager ms 294.056 replay ms None peak MiB 606.1 model ms 49.007
CPU  steinhardt atoms 864 pairs 745632 float64 global Q6 0.5369 eager ms 314.802 replay ms None peak MiB 0.0 model ms 49.007
```
