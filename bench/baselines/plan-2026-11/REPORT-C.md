# Benchmark plan, agent C: CPU rows (Ice Lake 8360Y, 16 cores 52-67 of the reservation, no GPU)

> Paths below are as run. In the November 2026 cleanup the one-off drivers, summarisers and `ref/` arrays moved to [`archive/bench-plan-2026-11/`](../../../archive/bench-plan-2026-11/) and `logs/` to [`archive/logs/`](../../../archive/logs/); `common.py`, `drv.py`, `kernels.py` and `records.py` stay in `bench/plan/`, and `envs/*.sh` is now `scripts/cluster/envs/`.

Records: `bench/baselines/plan-2026-11/<row>-<package>.jsonl` (common record). Drivers: `bench/plan/cpu_case.py`, `cpu_nl.py`, `run_*.sh`. Summary dump: `logs/summary.txt`.
Model/system: MACE-OMAT-0 medium, SrTiO3 supercells (5n^3 style; 200 and 4000 atoms used instead of 216 and 4096), rattled 0.05 A, energy+forces+stress.
Every case is a fresh process pinned with taskset to the first N cores of my slice; affinity count and engine thread count recorded (16 for the 16-thread runs; CPU-time/wall confirms 16). No OMP_PROC_BIND/PLACES set.
Only 16 cores were available, so there are no 32/64-thread points.

## Important caveats
- **Scope is `ase` for all packages** (ASE calculator call including neighbour list, jittered positions each call, stress each call). Graph-only scope was NOT run, so these numbers are not comparable with the earlier "graph-only, tm faster than sx 1.11-2.5x" claim in CLAUDE.md.
- tm uses its default settings (spline tol 1e-7, native neighbour list). sx = Symmetrix-XL 0.1.1, Kokkos-OpenMP CPU backend (`SYMMETRIX_BACKEND=cpu`), `streamed_edges=direct`, JIT host artifact cached, profiles capacity/speed; both ran on CPU. Profiles make no measurable difference on CPU (within 1-5%).
- mt = mace-torch/e3nn CPU. 3-4 samples only above 1000 atoms (calls of 6-60 s), the rest 10-12.
- Fidelity gate (vs mt fp64 same structure): fp64 E<1e-6 eV/atom, F<1e-4 eV/A, S<1e-6; fp32 10x looser. All tm and sx rows pass except: sx fp64 at 5 atoms (marginal), and mt fp32 at >=1000 atoms (E error grows with N: 1.7e-5 eV/atom at 1000, 1.5e-4 at 10000; fp32 accumulation, not a bug in the timing). sx fp64 force error is about 5e-5 eV/A (tm: 1e-7).
- No rows for sx0 (original symmetrix) or tm graph scope; MPA-0 and OFF23 not run in P1/S1/K9/F4.

## Does P1 resolve the early 135-atom tm vs sx finding?
No: it is confirmed, in `ase` scope. sx beats tm at every size on 16 threads except fp64 >=2000 atoms, where they are close:

| atoms | tm fp64 | sx-cap fp64 | mt fp64 | tm fp32 | sx-cap fp32 | mt fp32 |
|---|---|---|---|---|---|---|
| 40 | 1171 | 4066 | 156 | 1860 | 5652 | 234 |
| 135 | 3086 | 5869 | 153 | 5419 | 9730 | 232 |
| 200 | 4496 | 6543 | 154 | 8255 | 11441 | 227 |
| 1000 | 6762 | 7367 | 156 | 10967 | 14180 | 238 |
| 4000 | 7302 | 8640 | 162 | 13770 | 15045 | 244 |
| 10000 | 7597 | 8564 | 162 | 14120 | 17674 | 244 |

(atom-steps/s, median, 16 threads, ase scope; sx-thr within 1-8% of sx-cap; ms/call and min/max in the jsonl.) tm is 6.5x (fp64) to 58x (fp32) faster than mt, sx 40-55x faster than mt. At small N tm has a large fixed cost (5 atoms: tm 12 ms, sx 5 ms); this may be python/ASE overhead and the 1-thread-pool latency, not the engine: a graph-scope run is needed to separate engine from wrapper. mt completes 10000 atoms (110 GB RSS fp64); tm needs 3.8 GB, sx 1.8 GB.

## S1: strong scaling, fp64 (atom-steps/s; speed-up and efficiency vs 1 thread)
| atoms | package | 1 | 2 | 4 | 8 | 16 | speed-up@16 | eff@16 |
|---|---|---|---|---|---|---|---|---|
| 200 | tm | 557 | 1107 | 2013 | 2702 | 4446 | 8.0 | 50% |
| 200 | sx-thr | 664 | 1095 | 2035 | 3536 | 6438 | 9.7 | 61% |
| 200 | mt | 37 | 58 | 91 | 125 | 152 | 4.1 | 26% |
| 1000 | tm | 539 | 1096 | 2114 | 3933 | 6554 | 12.2 | 76% |
| 1000 | sx-thr | 664 | 1325 | 2488 | 3778 | 7362 | 11.1 | 69% |
| 1000 | mt | 36 | 60 | 95 | 128 | 157 | 4.4 | 27% |
| 4000 | tm | 524 | 1095 | 2136 | 3927 | 7331 | 14.0 | 87% |
| 4000 | sx-thr | 660 | 1347 | 2503 | 3958 | 8522 | 12.9 | 81% |
| 4000 | mt | 36 | 61 | 97 | 134 | 162 | 4.5 | 28% |

Single-thread sx is 1.2x faster than tm; at 8 threads they match; sx wins at 16. The 8 and 16-thread points are on one socket's cores only (no NUMA test).

## K9: ISA levels (tm, 16 threads, ase scope, atom-steps/s)
| case | base | v3 | v4 | auto |
|---|---|---|---|---|
| fp64 200 | 3363 | 4482 | 4473 | 4487 |
| fp32 200 | 5832 | 7728 | 8226 | 7728 |
| fp64 1000 | 5498 | 7138 | 6257 | 7126 |
| fp32 1000 | 9648 | 10915 | 11164 | 10988 |
auto = v3 on this CPU. base is 1.1-1.35x slower than v3; v4 is within noise of v3 (+6% fp32 at 200, -12% fp64 at 1000; single measurement each, F4 shows fp64 modes differ by 8%).

## U1: setup (seconds; one fresh process each; peak RSS in jsonl)
| package | model | load/export | first call | to first call | RSS fp64 MB |
|---|---|---|---|---|---|
| tm from .tmace | OMAT-0 | 0.1 (+1.9 import) | 8.1 (table build) | 10.3 | 2385 |
| tm export from .model | OMAT-0 | 27.5 export | 6.4 | 35.6 | 2825 |
| mt | OMAT-0 | 0.1 (+4.7 import) | 1.1 | 6.1 | 2491 |
| sx (cached JIT) | OMAT-0 | 16.4 load (JIT artifact) | 0.9 | 17.5 | 1280 |
| tm from .tmace | OFF23 medium | 0.1 | 1.3 | 4.2 | 732 |
| tm export | OFF23 medium | 5.5 | 1.0 | 8.9 | 1202 |
| mt | OFF23 medium | 0.1 | 1.3 | 6.3 | 2754 |
| sx-cap cold JIT | OFF23 medium | 29.8 extract + 145.6 load | 0.6 | 179.7 | 802 |
| sx warm | OFF23 medium | 1.2 | 0.5 | 4.2 | 804 |
Caveat: the OMAT-0 sx "cold" runs were not cold: a shell variable bug (`$m_$pr_$p`) made the cold-cache directory name collide, and the JIT artifact for OMAT-0 was already in the shared `~/.cache` (load 16 s in both). The OFF23 sx-cap rows are genuinely cold (about 150-160 s compile; sx-thr reused sx-cap's artifact, hence 1 s). Single run per cell, no repeats.

## F3: ablations (tm, 1000 atoms, 16 threads, OMAT-0; ms/call, default = mean of two runs 140.5 fp64 / 90.8 fp32)
fp64: TM_PLAN=0 160.6 (+14%), TM_CONV_CHUNK=16 159.4 (+13%), TM_NL_FUSE=0 151.9 (+8%), TM_OVERWRITE=0 142.3, TM_SYMCON_DFS=0 142.3, TM_NODE_DIV=0 141.8, TM_CONV_FUSE=0 141.4, TM_ATT_PAIR=0 140.7 (all within ~1%, no effect measurable on OMAT-0; ATT_PAIR/NODE_DIV not applicable to OMAT-0 which has no attention/density block).
fp32: all switches 88.8-92.1 ms (-2% to +1.5%): no measurable effect on CPU fp32 at this size.
**MPA-0: FAILED for all 20 cases**: `FileNotFoundError` for `/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/dens/mpa0.tmace` (no such file; I did not regenerate it). Needs a rerun with a valid MPA-0 .tmace.

## F4: noise (20 fresh processes each, 15-30 timed calls per process, median per process)
- tm fp32 1000 atoms: median 78.5 ms, min 78.0, max 79.7, CV 0.49%, unimodal. (Note: this is 78.5 ms vs 91 ms in P1/K9/F3 for the same case: the machine state differed; F4 ran later when the other agents' load differed. Treat cross-row comparisons of absolute numbers with a +-15% caution.)
- tm fp64 135 atoms: median 43.1 ms, CV 3.8%, bimodal: 8 runs at 39.8-40.6 ms and 12 at 42.8-44.0 ms (about 8% apart). This bimodality can mislead a 3% gate for small fp64 cases.

## K8: neighbour lists (full list i,j,S, cutoff 6 A and 6.5 A with skin; 16 threads available; vesin/matscipy/ase are single threaded; atoms 1080, 10985, 98415, 975560 (the 1e6 point only cubic skin 0 and triclinic skin 0.5); ms per build, median)
| atoms | cell, skin | tm native | vesin | matscipy | torch-sim | ase |
|---|---|---|---|---|---|---|
| 1080 | cubic 0 | 3.0 | 5.1 | 36 | 59 | 332 |
| 10985 | cubic 0 | 24.6 | 23.2 | 218 | 4407 | 1707 |
| 10985 | cubic 0.5 | 31.5 | 40.0 | 313 | 4413 | 2435 |
| 10985 | triclinic 0.5 | 31.2 | 38.6 | 314 | 4413 | 2417 |
| 98415 | cubic 0 | 249 | 192 | 1428 | timeout | 17227 |
| 98415 | triclinic 0.5 | 320 | 221 | 1900 | timeout | 20780 |
| 975560 | cubic 0 | 2317 | 1820 | 13359 | timeout | 179580 |
| 975560 | triclinic 0.5 | 2912 | 1501 | 17922 | timeout | 211655 |
Edge counts agree across packages at each size. Peak RSS at 1e6: tm 6-8 GB, vesin 7-9 GB, matscipy 4 GB, ase 84-111 GB. Findings: tm native is 1.7x faster than vesin at 1e3, equal at 1e4, and vesin is 1.3-1.9x faster at 1e5-1e6 (tm's list is parallel but does not scale to these sizes; one-off: tm threads 16 vs vesin 1). torch-sim: `torch_sim.neighbors.torchsim_nl` (public default selector, CPU tensors) took 4.4 s at 1e4 atoms and hit my 900 s limit at 1e5 and 1e6 (status failed/timeout, no record was written for those cases; not in the jsonl). Skin never changes triclinic vs cubic cost noticeably.

## Failed / unsupported summary
- F3 MPA-0: failed, missing mpa0.tmace file (all 20 cases).
- K8 torch-sim at 1e5 and 1e6 atoms: timeout after 900 s (not recorded in jsonl).
- mt fp32 fidelity gate fails at >=1000 atoms (timed anyway; error reported).
- sx on MPA-0 (density block) / OFF23 for P1: not attempted; sx JSON extraction and run for OFF23 medium works (U1), MPA-0 untested.
- Not run: tm graph scope, sx0, P1/S1/K9 for models other than OMAT-0, S1 fp32.

## Addendum: where the CPU time goes (TurboMACE, OMAT-0, 1000 atoms, fp64, 16 threads, ASE scope)

Single-call timings on the same 16 cores: tm graph scope 132.8 ms, tm ASE scope 160.8 ms, Symmetrix capacity ASE 131.9 ms. cProfile of the ASE calculator shows 158 of 160 ms inside `compute_graph`, so the wrapper and the neighbour list are not the gap. The engine alone is about equal to Symmetrix in this configuration, not 2x faster.
`TM_PROFILE=1` per call: layer-2 conv forward 24.5 ms plus backward 79.4 ms (65% of the call); layer-1 conv forward 8.2 ms plus backward 13.4 ms; symmetric contraction about 17 ms; everything else under 15 ms. The layer-2 conv backward is 3.2x its forward pass, where about 2x is expected. That is the first target.
Open question: the earlier "1.11-2.5x faster" figure (CLAUDE.md, PERF_NOTES.md, now `archive/PERF_NOTES-2026-10.md`) was graph-only on an older build; this run is on kernel-opt after the nine merges, so a CPU regression from those merges has not been ruled out.
