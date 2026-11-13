# Same-hardware competitor matrix (phase 0), November 2026

TurboMACE on `main` (after #71-#88) against the competitors, all on A100-SXM4-80GB BlueBEAR nodes, black box
only (installed packages, no competitor source read). Records, tables and job scripts are in this directory
(`tables.md`, `L1.txt`, `S1.txt`, `manifest.json`, `jobs/`, JSONL per row). The harness is `bench/plan/compete_drv.py`
and `compete_report.py`.

Scope: `graph` is the engine or model on a prepared graph; `e2e` is `compute()` with the GPU neighbour list and
host copies. Symmetrix has no graph entry point, so its ASE scope is compared with TurboMACE `e2e`.

## What was reused

A 6-7 Nov campaign had already installed the competitors and measured them on the same node type with the 6 Nov
TurboMACE build. Those competitor records are kept. A control re-run (X1, job 61290448) at 1080 atoms fp32
reproduced them within 7%:

| package | 6-7 Nov | X1 control |
|---|---|---|
| Symmetrix 0.1.2 (capacity profile) | 1.19e5 | 1.28e5 |
| mace-torch + cuEquivariance 0.13 | 1.47e4 | 1.55e4 |
| mace-torch + OpenEquivariance 0.8 | 1.92e4 | 1.85e4 |

TurboMACE X1 was 3.46e5 against 3.48e5 in its own T1 row. Competitor job IDs (6-7 Nov): 61139618 (T1/T2/B1),
61139619 (C1/C2), 61176574 (C1T), 61181295 (S1), 61178004, 61179277, 61179717, 61179718 (L1). TurboMACE jobs
(this run): 61290448 (T1, T2 graph, B1, X1), 61307968 (T2 e2e), 61293895 (S1), 61293896 (D1, D4), 61293897 (L1),
61298172, 61298173, 61298695, 61299707, 61293898 (mace-million and Symmetrix capacity probes in LAMMPS),
61293899 (C1/C2), 61290391 (plugin build).

## Competitors

| competitor | status |
|---|---|
| mace-torch + cuEquivariance 0.13 | installed (torch 2.15 + CUDA 13.2) |
| mace-torch + OpenEquivariance 0.8 | installed |
| Symmetrix-XL 0.1.2 | installed (ASE and LAMMPS) |
| torch-sim 0.6.2 | installed |
| LAMMPS ML-IAP + cuEquivariance 0.9.1 | installed |
| mace-million (d07cbda) | installed with its patched LAMMPS |
| ALCHEMI | not run (needs an NGC NIM container, account and key); published number only (3.3e5, H100) |

Fidelity: every TurboMACE row up to 3000 atoms passes the gate against mace-torch fp64. **Symmetrix fails the fp64
gate on every fp64 row** (force error 4e-5 eV/A, the same as its fp32). In LAMMPS the step-0 energy agrees across
TurboMACE, Symmetrix and mace-million to 0.06 eV of 3.2e5 eV. Rows above 3000 atoms have no reference.

## 1. Throughput, OMAT-0 medium on SrTiO3, fp32, atom-steps/s (T1, job 61290448)

| atoms | tm graph | tm e2e | best graph competitor | sx (ASE) | graph ratio | e2e ratio |
|---|---|---|---|---|---|---|
| 40 | 6.8e4 | 2.7e4 | 769 (oeq) | 1.1e4 | 88x | 2.5x |
| 135 | 1.6e5 | 4.5e4 | 2.4e3 (oeq) | 3.2e4 | 66x | **1.38x** |
| 320 | 2.5e5 | 9.2e4 | 6.2e3 (oeq) | 6.2e4 | 40x | 1.50x |
| 1080 | 3.5e5 | 2.0e5 | 1.9e4 (oeq) | 1.3e5 | 18x | 1.53x |
| 5000 | 4.9e5 | 3.9e5 | 6.1e4 (cueq) | 1.8e5 | 8.1x | 2.2x |
| 40,000 | 5.2e5 | 4.8e5 | 9.2e4 (cueq) | 2.1e5 | 5.7x | 2.3x |
| 196,520 | 5.2e5 | 4.9e5 | oom | 2.1e5 | | 2.3x |
| 975,560 | 5.1e5 | 4.9e5 | oom | 2.0e5 | | 2.4x |

fp64 (Symmetrix's fp64 rows fail the gate):

| atoms | tm graph / e2e | competitor |
|---|---|---|
| 40 | 5.7e4 / 2.2e4 | sx 8.3e3 |
| 1080 | 2.0e5 / 1.5e5 | sx 7.8e4 |
| 5000 | 2.4e5 / 2.1e5 | cueq 5.8e4 (graph ratio 4.2x); sx 8.9e4 (e2e 2.4x) |
| 40,000 | 2.5e5 / 2.4e5 | sx 9.4e4 (2.6x) |
| 975,560 | 2.35e5 / 2.30e5 | sx failed |

The lowest fp64 e2e ratio is 1.76x, at 320 atoms.

MPA-0 water (T2), fp32: tm 4.5e5 graph and 4.3e5 e2e at 192k-648k atoms. Symmetrix reaches 1.9e5, so e2e is
2.0-2.3x ahead (1.6x at 648 atoms). mace-torch ASE with cueq or oeq reaches at most 2.3e4 and runs out of memory at
192k atoms.

Against TurboMACE of 6 Nov: graph rows +26-31% at 5000 atoms and above, +34% at 1080, 2.1x at 40 atoms; fp64
+23-30%. The 5e5 target is met on a prepared graph from 5000 atoms (4.9e5) and in e2e from 200k atoms (4.9e5).

## 2. Capacity (C1/C2, job 61293899; competitors from 6-7 Nov)

Method: the largest system that completes 3 jittered E+F+S calls, bisected to 3% for TurboMACE. The tiled arena is
sized to the memory available, so peak over atoms is not a clean slope; capacity over 80 GB is the clean number.

| package | fp32 | fp64 |
|---|---|---|
| **tm tiled** | **25,294,320** (2.8e5 at-st/s, 90 s per call; 3.3 kB/atom) | **13,045,140** (1.25e5; 6.4 kB/atom) |
| tm tiled, MPA-0 water | 25,707,132 (memory limit 26.4M; int32 edge-index limit 27.9M) | |
| tm untiled (checkpointing allowed) | 1,595,280 (52 kB/atom) | 847,000 (98 kB/atom) |
| Symmetrix 0.1.2 ASE, capacity profile | 1,044,300 (62 kB/atom) | 730,080 (114 kB/atom) |
| Symmetrix tiled mode | **not reproduced** | |
| mace-million (LAMMPS) | 4.4M ok (chunk 1024, 81 GB, 7.2e4); 5.3M fails | not run |
| mace-torch + cuEquivariance | 60,835 | 29,160 |
| mace-torch + OpenEquivariance | 34,295 | 16,875 |
| ML-IAP + cuEquivariance | out of memory at 13,720 atoms | |

- Symmetrix tiled mode aborts at 2M atoms in ASE (illegal memory access). In LAMMPS with `mpi_message_passing` +
  `allow_fixed_workspace` it hits an illegal memory access at 1.7M, 3.6M and 6.7M atoms and an allocation error at
  10M; with `no_domain_decomposition` it raises "Single-layer tiled geometry has invalid edge bounds" at 1.7M.
  Details in `L1.txt`.
- mace-million: with chunk 4096, 3.6M is ok and 6.7M is out of memory; with chunk 16384, 1.7M is ok and 3.6M is out
  of memory. Its footprint here is about 15-18 kB/atom.
- Tiled TurboMACE holds 24x more atoms than Symmetrix untiled (18x in fp64), 4.8-5.7x more than mace-million and
  400x more than cuEquivariance. Untiled, the lead over Symmetrix is only 1.5x fp32 and 1.16x fp64.
- Symmetrix's published 11.2M atoms and mace-million's published 28.6M (4.57 kB/atom, H200) were not reproduced
  here. These are limits of these installs and settings, not verified limits of the packages.
- Speed at 0.5 and 0.95 of tiled capacity (W1/W2 close-out, main 9d66811, `compute()` with a new list every call,
  jobs 61258082, 61258823, 61259292; see CHANGELOG): fp32 12.86M atoms 3.11e5 and 24.42M 2.78e5 atom-steps/s; fp64
  6.53M 1.79e5 and 12.39M 1.41e5.
- Capacity over 100 MD steps (#123, job 61564574, A100 80 GB, `MD(..., NVT(Langevin(0.01))).run`, fp32, 19.72M
  atoms (SrTiO3 158^3, rattled 0.03 A), main 899eebf + #275): 100 steps in 7,156 s, 2.76e5 atom-steps/s (the same as
  `compute()` at 24.42M), 17 rebuilds, 70 host syncs. The size is at the edge: the driver recovered from 8
  out-of-memory steps by releasing the engine workspace and retrying. A second `MD.run` in the same process fails
  at its first step (two out-of-memory retries): after the first run 56.6 GiB of engine arena and 12.9 GiB of
  torch cache stay allocated (4.8 GiB free). One run per process sustains the size; fp64 was not repeated.

### Bytes per atom: slope and fixed part (#123, from the records above, no new runs)

Least-squares fit of `peak_mem_mb` (CUDA context and caching allocator included) against atoms, ASE/e2e scope,
batch 1, over the runs from 1,080 to 196,520 atoms (fewer for the mace-torch stacks, which stop earlier); the
largest residual is in brackets. The source field is in MiB; the table uses decimal kB, MB and GB after
conversion to bytes.

| package | fp32 | fp64 |
|---|---|---|
| TurboMACE (default) | 221 kB/atom + 1.0 GB (17 MB) | 332 kB/atom + 2.6 GB (2.7 GB: not linear) |
| Symmetrix 0.1.2, capacity profile | 62 kB/atom + 1.0 GB (69 MB) | 155 kB/atom + 1.3 GB (134 MB) |
| Symmetrix 0.1.2, throughput profile | 62 kB/atom + 1.0 GB (74 MB) | 155 kB/atom + 1.3 GB (139 MB) |
| mace-torch + cuEquivariance (to 60,835 / 29,160) | 1,365 kB/atom + 0.6 GB (313 MB) | 2,729 kB/atom + 0.8 GB (143 MB) |
| mace-torch + OpenEquivariance (to 34,295 / 16,875) | 2,507 kB/atom + 2.0 GB (5.2 GB: not linear) | 4,949 kB/atom + 2.8 GB (4.9 GB: not linear) |

- TurboMACE's slope is what its automatic choices take while the device has room, not its minimum: the per-edge
  dE/dH rows (`TM_CONV_GHBUF`, 2 KiB per edge in fp32, about 150 kB/atom on SrTiO3) are used whenever they fit. At
  40,000 atoms fp32 the bare engine peaks at 9.3 GB with them and 3.6 GB without (#121). Above about 200k atoms its
  peak is not linear in N by design: the plan fills the device, then checkpoints and tiles (untiled capacity 52
  kB/atom, tiled 3.3 kB/atom).

## 3. Batching (B1, D1, D4)

B1, fp32, atom-steps/s (job 61290448; competitor columns from 61139618):

| atoms x batch | tm | mt-cueq13 | mt-oeq | sx serial | tm / best graph competitor |
|---|---|---|---|---|---|
| 60 x 1 | 9.6e4 | 962 | 1.1e3 | 1.45e4 | 89x |
| 60 x 8 | 2.9e5 | 6.6e3 | 8.9e3 | 1.7e4 | 32x |
| 60 x 64 | 4.8e5 | 5.0e4 | 2.2e4 | 1.3e4 | 9.7x |
| 60 x 256 | 5.2e5 | 9.2e4 | 2.2e4 | | 5.7x |
| 60 x 1024 | 5.3e5 | 9.4e4 | oom | | 5.6x |
| 180 x 64 | 5.2e5 | 8.8e4 | 2.2e4 | 4.2e4 | 5.9x |
| 180 x 256 | 5.2e5 | 9.3e4 | oom | | 5.6x |
| 180 x 1024 | 5.2e5 | oom | oom | | |

- fp64: tm 2.4e5-2.5e5 from 64 x 60 atoms; cueq reaches 6.2e4-6.3e4 (the smallest batched lead, 4.0x) and runs out of
  memory at 1024 x 60 and 256 x 180.
- torch-sim + mace-torch (plan row P2, 7 Nov) saturates at 9.6e3, so tm is 50x ahead at 60 x 64; it runs out of
  memory at 256 x 60 and 64 x 180.
- tm saturation is 1.21-1.27x the 6 Nov value at every batch of 64 or more.
- D1 MD, fp32 (job 61293896): 1080 atoms `turbomace.md` 3.33e5 (53 ns/day at 2 fs); torch-sim driving TurboMACE
  2.18e5 (1.53x less); torch-sim + mace-torch 8.9e3 (37x less). 98,415 atoms: 4.82e5 against 4.51e5 and out of
  memory.
- torch-sim + mace-torch converted to cuEquivariance 0.13 (`ts-mt-cueq13`, #123, job 61689729; torch 2.15, CUDA 13.2):
  1080 atoms 1.45e4 (NVE) and 1.47e4 (NVT Langevin), 1.7x torch-sim + mace-torch and 23x less than `turbomace.md`;
  fidelity gate passed. 98,415 atoms: out of memory (a 34.7 GiB allocation on the 80 GB A100).
- D4, 500 structures of 2-120 atoms, L-BFGS + cell, fmax 0.05:

| case | wall time |
|---|---|
| `turbomace.relax`, refill | 5.4 s (92 structures per second; 8.6 s on 6 Nov) |
| `turbomace.relax`, serial | 87.5 s |
| `turbomace.relax`, static 32 | 17.0 s |
| torch-sim driving TurboMACE | 16.3 s |
| torch-sim + mace-torch | failed this run (`NeighborOverflowError`) |
| torch-sim + mace-torch, plan run of 7 Nov | 162 s |
| torch-sim + mace-torch on cuEquivariance (#123, job 61692927) | 135 s (3.7 structures per second, 112 evaluations per structure) |

  So tm is about 30x faster than torch-sim + mace-torch, and 25x faster than it on cuEquivariance. The torch-sim +
  mace-torch row was not retried. The cuEquivariance row first failed the same way (`NeighborOverflowError`, 194 >
  192 neighbours, job 61689729) and passed on the second run, after vesin 0.6.2 was added to its environment to
  match the torch-sim environment. The torch-sim environment has vesin and still failed once, so whether vesin is
  the fix is not established: the overflow may depend on how torch-sim batches the structures.

## 4. First call (S1, job 61293895 for tm; 61181295 for Symmetrix)

Load plus first E+F+S call, fp32, fresh process. Cold means an empty kernel/JIT cache.

| atoms | tm cold | tm warm | sx cold | sx warm |
|---|---|---|---|---|
| 40 | 4.9 s | 0.82 s | 6.2 s | 3.3 s |
| 40,000 | **4.2 s** | 1.0 s | **3.2 s** | 2.8 s |
| 975,560 | 6.0 s | 2.9 s | 7.0 s | 6.9 s |

fp64 tm cold is 4.6-5.4 s. cuEquivariance needs 11 s to set up and 16 s for the first call (53 s at 40,000 atoms);
OpenEquivariance 7.5 s + 1.7 s. Triton and torch-extension caches were warm in the project directory.

## 5. LAMMPS, one GPU (L1; jobs 61293897 tm and sx, 61293898/61298173/61299707 mace-million, 61298172/61298695 Symmetrix)

| atoms | tm | Symmetrix | mace-million | ML-IAP + cueq |
|---|---|---|---|---|
| 1080 | | | | 1.0e3 |
| 5000 | | | | 3.2e3 |
| 40,000 | **4.71e5** (13 GB) | 2.23e5 (3.5 GB) | 1.02e5 (34 GB) | oom |
| 975,560 | **4.82e5** (65 GB) | 2.15e5 (60.5 GB) | 1.15e5 (48 GB) | oom |
| 10,001,880 | **3.17e5** (75 GB) | fails (Kokkos allocation) | oom | oom |

tm is 2.1-2.2x Symmetrix and 4.2-4.6x mace-million where those run. The ML-IAP row is the official converter and
`pair_style mliap unified`; it is far slower than the same model in mace-torch's own graph scope (1.5e4 at 1080
atoms), so it is probably misconfigured or bound by its Python bridge. It was not tuned.

## 6. Published numbers against what was measured

| claim | measured on A100-80 |
|---|---|
| Symmetrix 1.6e5 (A100); 2.1e5 near its limit | 2.0-2.2e5, flat from 40,000 atoms |
| Symmetrix 11.2M atoms | 1.04M untiled; tiled mode aborts |
| mace-million 2.0-2.3e5 (H200, MPA-0 water); 28.6M atoms | 1.0-1.15e5 (OMAT-0 SrTiO3 model); 4.4-5.3M atoms |
| cuEquivariance batched 9e4 | 9.2e4-9.4e4; OpenEquivariance 2.2e4 |
| ALCHEMI 3.3e5 (H100) | not measured |
| TurboMACE at plan start 4.1e5, 16.2M atoms | 5.1-5.2e5 graph, 4.9e5 e2e, 25.3M atoms |

## 7. Where TurboMACE loses or is close, ranked by gap

TurboMACE leads every competitor in every cell that the competitor ran, except item 1.

1. **Cold first call at 40,000 atoms: 4.2 s against Symmetrix 3.2 s (loss, -31%).** Warm, tm is 2.8x faster. Cold
   at 40 and 975,560 atoms it is 21% and 14% ahead. About 4 s of every cold process is NVRTC compilation. Work:
   precompiled cubins, or fewer and smaller NVRTC kernels.
2. **`compute()` / ASE scope at 135-1080 atoms: lead only 1.38-1.53x over Symmetrix** (1.76x in fp64 at 320 atoms).
   The engine is 3.6x faster than e2e at 135 atoms (0.84 ms against 3.0 ms); the remaining ~2.2 ms is the GPU
   neighbour list, host transfers and the Python layer. `turbomace.md` avoids it (3.2 ms per step at 1080 atoms,
   within 5% of the engine). Work: the native host-array entry point and a cheaper small-N list (W4).
3. **Untiled capacity: 1.16x (fp64) and 1.5x (fp32) over Symmetrix's capacity profile.** Tiling takes over
   automatically, but tiled speed is 2.8e5 at 25.3M atoms and 1.25e5 in fp64 at 13.0M, against 5.1e5 untiled: a 45%
   loss near the limit (W2).
4. **LAMMPS memory: 65.1 GB against Symmetrix 60.5 GB at 975k atoms (8% more), and 13 GB against 3.5 GB at 40,000
   atoms.** No effect on capacity, but it matters on shared GPUs.
5. **Gap to the 5e5 target at huge N (no competitor runs there):** LAMMPS 10M 3.2e5, tiled 25M 2.8e5.
6. **64-bit edge indices:** MPA-0 water stops at 27.9M atoms for 2.28e9 edges against the int32 limit, 1.5M atoms
   above the memory limit (26.4M).
7. Everywhere else the margin is 4x or more: fp64 batched 4.0x, fp64 5000 atoms 4.2x, fp32 batch 1024 5.6x, e2e
   2.2-2.6x from 5000 atoms.

## Not measured, not verified

- **Not run:** ALCHEMI (published numbers only); multi-GPU (`domains=` and LAMMPS on 2-8 GPUs); MP-0a on a
  polycrystal; mace-million on MPA-0 water and in fp64; fp64 capacity over 100 MD steps (fp32 above);
  a per-atom force fidelity gate in LAMMPS.
- **Not verified:** Symmetrix's tiled-mode failure may come from our install or flags; the ML-IAP configuration;
  competitor rows are one run each (the X1 control agrees within 7%); torch-sim + mace-torch D4 failed once and was
  not retried; the cueq/oeq stack ran on torch 2.15 with CUDA 13.2 and TurboMACE on torch 2.7.1 with CUDA 12.6;
  `peak_mem_mb` includes the CUDA context and the caching allocator; TurboMACE first-call numbers in T1 had warm
  kernel caches (S1 has the cold ones); no unit tests were run (only bench code and docs changed).
