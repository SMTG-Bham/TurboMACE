# TODO.md records (frozen 22 November 2026)

`TODO.md` was retired on 22 November 2026. Open work now lives in GitHub issues, and finished work in
`CHANGELOG.md`. This file keeps the text of `TODO.md` at commit a732701f, because code comments, benchmark
reports and issues cite its measurements, its design notes, and the experiments that were tried and not kept. Two
things changed from the original: checkboxes became plain bullets, and repository links point from this directory.
Do not add new work here: open an issue. New results go to their own `bench/baselines/<set>/`.

## Where each open item went

| Former item (section: topic) | Issue |
|---|---|
| AMD engine: trained-model accuracy findings; HIP displacement convergence | #202 |
| AMD engine: `scripts/hip/validate.py` on Radeon/wave32; Radeon execution | #199 |
| AMD engine: controlled MI210 baseline extended to Radeon | #203 |
| AMD engine: the AMD development plan | #198 |
| AMD engine: runtime preparation and graph replay, still to do | #209 |
| Blocking any release: the checklist (LICENSE and metadata, CITATION.cff, tag 0.1.0) | #480 |
| Blocking any release: GitHub Actions billing, `ci.yml` green | #481 |
| Blocking any release: `wheels.yml` | #482 |
| Blocking any release: CUDA suite and matrix on the A100 against `main` | #483 |
| Blocking any release: `MD` / `Relaxation` on macOS/Metal | #484 |
| Documentation: docs build warning-free with `-W` | #485 |
| Accuracy and speed: real trained models; qualification set on Metal | #486 |
| Accuracy and speed: phonons/vibrations (#46 follow-up); E16; E19; qualification controls | #487 |
| Correctness: E18 bond scans | #488 |
| Correctness: E21 ensembles; deprecating `turbomace.torchsim` | #489 |
| Correctness: transactional allocation recovery, image-enumeration limits | #490 |
| Correctness: scale tests and spline-table memory | #491 |
| Correctness: torch-sim on GPU in long runs | #492 |
| Correctness: MD blow-ups that keep finite positions | #493 |
| CPU performance: thread-count determinism | #494 |
| Accuracy and speed: competitor matrix follow-ups | #495 |
| Accuracy and speed: batched-driver reruns; `compare_serial`/`compare_batched` with a real checkpoint | #496 |
| Accuracy and speed: symmetrix-xl comparison on one machine | #369 |
| Accuracy and speed: density blocks | #497 |
| Accuracy and speed: attention conv dE/dR aliasing; R per edge chunk | #498 |
| Large systems on CUDA: W1/W2 close-out; relaxation and MD above ~10M atoms | #499 |
| Large systems on CUDA: speed of tiled runs; tiled capacity after host offload; tiled multi-system virials | #500 |
| Large systems on CUDA: conv backward measurements; CUDA performance ideas | #501 |
| Small systems: kernel structure; small-system host and neighbour-list ideas | #502 |
| Small systems and batching: NpT at small sizes; step graphs; refill and rebuild cost | #503 |
| Small systems and batching: deterministic `refill="auto"` | #504 |
| CPU performance: open parts of #286-#316 | #505 |
| CPU performance: pending decisions (#313, #315, #316, #293) | #506 |
| Spline table build and neighbour list | #507 |
| Metal: #23 ports (materialised-weight conv, per-system rows, lean edge MLP, fused readout, per-pair grids) | #508 |
| Metal: receiver ALU, grouped GEMM, fp16 coefficients | #509 |
| Metal: mace-torch on MPS, torch-sim validation, compile-failure notice test | #510 |
| Multi-GPU domain decomposition (all five items) | #120 |
| Features: path-integral MD | #47, #65, #143, #67, #135, #373, #140 |
| Features: polar follow-ups | #511, #477 (torch-sim outputs) |
| Features: host dispersion performance | #512 |
| Features: LAMMPS follow-ups; LAMMPS on the CPU | #513 |
| Features: bond constraints and HMR | #514 |
| Features: domain-decomposition load balancing | #515 |
| Features: mixed heads; second derivatives; per-atom virials | #516, #477 |
| Features: batched relaxation simplifications | #517 |
| Features: flaky `test_cpu_against_mace[residual-exact]` | #518 |
| Features: temperature-ramp leftovers | #519 |
| Research experiments E23-E29 | #520 |
| Documentation: paper scope | #521 |
| Documentation: ASE `atoms.info` once per step | #522 |
| Code `TODO(perf)` comments | #211, #478, #479 |

---

## The text of TODO.md


- Qualify #218 owned topology-upload reuse on MI210: lifecycle/copy and strict124 checks pass; graph/ASE medians improve in both phased orders. Retain the original negative-version control limitation and small-fixture scope; no universal percentage speedup is claimed.

- #251: resident ROCm first-order energy VJPs qualified on MI210 in all four precision/radial modes,
  including weighted batches, independent finite differences and saved-force/caller-stream lifetime.
  Host contracts and measured wrapper cost gates pass; see the autograd qualification report.

- Qualify #246 independent HIP multi-GPU inference on MI210: two-device parity, unequal/empty shards, feature/output routing, failure recovery, and matched scaling/memory. MD/relaxation remain separate issues.
- Validate the LibSci-specific HIP cold-table guard with genuinely cold trained parallel engines and four effective host OpenMP threads per worker; record bounded cold diagnostics and matched one/two-GPU warm scaling. Static/unknown BLAS providers remain outside runtime provider detection.

MI210 receiver tiling/keep/lazy qualification (#214/#228/#230) is recorded in the integrated report. Physical recovery scope is one calibrated fp64/exact case. Auto sizing, regeneration/offload, tiled geometry/virials (#231/#232) and Radeon remain outside this group.

MI210 explicit host D3/D4 qualification (#215) covers ATM/charges/PBC/optional outputs/cache changes; its measured host cost is recorded separately from MACE execution. Resident dispersion and Radeon remain unsupported/unqualified.

Open work only, in the order to work through it. Finished items are in `CHANGELOG.md`.
`CLAUDE.md` ("NEEDS TESTING", "Validation gotchas and contracts") has the rules behind
several items. "PERF_NOTES" below is `archive/PERF_NOTES-2026-10.md`, the performance
notebook up to early November 2026.

### AMD engine (#198, initial implementation #125)

HIP runtime preparation (#208/#220) and graph replay (#209) are on main as opt-in experiments (#279);
MI210 results are in `docs/development/hip-runtime-preparation-wip.md`: both pass their hardware tests
with positive dispatch counters, neither is faster, and the measured cost of a small call is in the
generic conv and symcon kernels. Defaults remain generic. Still to do: caller streams and unsupported
schedules with replay on hardware, host/Torch memory, and the unchanged 3% gate on controlled hardware. Non-DSO compiler inputs must remain
explicitly pinned. Offline compilation does not qualify Radeon/wave32 execution; all three
issues remain open. See [preparation contracts](../../../docs/guide/hip-runtime-preparation.md).

The [AMD optimisation and feature-parity parent issue](https://github.com/SMTG-Bham/TurboMACE/issues/198)
tracks the individual acceptance criteria and dependencies. The current ARCHER2 work starts with a
controlled MI210 baseline (#203), trained-checkpoint qualification (#202), recoverable host batches
(#219), vibrations (#235) and phonons (#236). Each completed issue needs its own correctness evidence;
engine changes also need the same-hardware 3% comparison before acceptance.

- Resolve the [trained-model accuracy findings](../../../archive/reports/hip-foundation-2026-11.md) (#202)
      without weakening the existing limits; OFF23-small selected cases pass, MP-0/OMAT remain incomplete.
- Qualify the resident ROCm dispatch/tensor/stream/prepared-graph cluster (#207/#217/#234/#233) on MI210;
      cached untiled asynchronous submission is distinct from blocking topology setup. See the integrated report.
- Qualify opt-in HIP checkpointing (#213) on MI210: native24, default warm124, calibrated pressure4
      and profile8 pass. Arena/total-owned savings and replay cost are archived separately; controls
      remain off by default. Near-zero-memory HSA abort remains outside typed-OOM recovery.

- Execute `scripts/hip/validate.py` on a Radeon/wave32 target; `gfx1100` has compile/link coverage only.
      The MI210 (`gfx90a`, ROCm 6.3.4) synthetic-model numerical suite passed on 11 November.
- Extend the [controlled MI210 baseline](../../../bench/baselines/hip-mi210-controlled-2026-11/REPORT.md)
      (124 cases, 12 profiles, owned allocation peaks) to Radeon. The MI210 host-workflow candidate passes
      its matched 3% gate; apply the same gate to each subsequent optimisation.
      Use the profiles to measure block-sender convolution, eager launches and host graph/staging.
- Qualify host-compiled HIP spline preparation (#210) on MI210: fresh warm124 3% gate,
      cold108/table36/profile36 pass; cold gains and measured host-RSS cost archived separately.
- Enable HIP host-batched Vibrations (#235): synthetic MI210 parity, constraints, rebatching and restart qualified.
- Enable HIP host-batched Phonons (#236): synthetic MI210 force constants, bands, DOS, acoustic correction and restart qualified.
- Qualify trained-model HIP displacement convergence and Radeon execution separately.
- Continue [the AMD development plan](../../../build_tools/AMD_PLAN.md): resident tensors/neighbour search,
      HIPRTC, graph replay, checkpointing and tiling, then distributed workflows and integration extensions.

### Blocking any release
- Qualify the reusable `MD` / `Relaxation` API on macOS/Metal when a host is available; Linux qualification
      reports live in `bench/baselines/simulation-objects-2026-11/`.
- Fix GitHub Actions billing so CI can start (jobs currently fail in 2-4 s: "recent account payments have
      failed or your spending limit needs to be increased"), then get `ci.yml` green: CPU tests on Linux and
      macOS, the `nvidia/cuda` compile job.
      The separate CPU NonLinear planner and historical-trajectory failures have
      fixes passing the Linux CPU suite (2629 passed, 46 skipped); evidence is in `bench/baselines/cpu-nl-gate-2026-11/`
      and `tests/fixtures/ensembles_golden/README.md`. Actions still needs its own run.
- Add a top-level MIT `LICENSE` file and complete the package metadata with authors, classifiers
      and keywords. Preserve the native dispersion licences and third-party notices; `pyproject.toml` now declares
      `MIT AND LGPL-3.0-or-later AND Apache-2.0`.
- Run the CUDA suite and the CUDA benchmark matrix on the A100 against the merged `main`;
      `bench/baselines/a100-cuda.json` is the reference. The later RTX 4080 SUPER runs, including dispersion,
      are recorded in `archive/reports/validation-2026-10-28.md` and `archive/reports/dispersion-validation.md`.
- Run `wheels.yml` (cibuildwheel) and install the wheels into clean Linux and macOS environments; check
  the
      macOS wheel with and without a Metal device (Metal is built by default on macOS).
- Tag a first release (0.1.0) and turn the "Unreleased" section of `CHANGELOG.md` into its entry.

### Needed to back the accuracy and speed claims
- Phonons/vibrations (#46): qualify trained checkpoints with displacement-size sweeps against fp64
      exact-radial forces on CPU/CUDA and assess the fp32/Metal floor (E19). Benchmark native displacement
      batches against ASE with the same model, corrections and hardware; report wall time and peak memory
      before claiming a speedup. The ASE-backed calculation API and thermochemistry examples are in place.
- **Competitor matrix follow-ups** (`bench/baselines/compete-2026-11`, 9 Nov): multi-GPU scaling (`domains=`, LAMMPS) and MP-0a on a polycrystal against
      Symmetrix-XL; capacity sustained over 100 MD steps; ALCHEMI on the same GPU (needs an NGC NIM container); Symmetrix-XL tiled mode (aborts on our install: check flags with its authors' docs); ML-IAP + cuEquivariance row (1e3-3e3 atom-steps/s, probably misconfigured); (cold first call: done, `cold-start` round, 1.5 s at 40,000 atoms against Symmetrix 3.2 s); `compute()` floor at 135-1080 atoms (1.4-1.5x Symmetrix); 64-bit edge indices (water stops at 27.9M atoms).
- Run real trained models, not only synthetic ones: MACE-MP-0 small, OFF23, a
      real multihead model, a real embedding-spec model (OMOL) or NonLinear block. Check accuracy against
      mace-torch and speed on CPU, CUDA and Metal. (MPA-0 medium: `tests/parity/test_mace_mpa.py` on CPU/CUDA
      with `TM_MPA0_MODEL`, #23 density, PERF_NOTES; not yet on Metal.)
- Density blocks (#23 density follow-up, proposals in PERF_NOTES): fold `node_div` into its consumer
      (the symmetric contraction's load of A, or the first layer's skip `elem_linear`) and `edge_sum`'s
      forward
      into the conv forward; batch the first plain block's 12 per-element skip GEMMs; Metal: port the
      vectorised/fused `node_div`.
- Run the qualification set (`tests/qualification/`) on Metal and additional real checkpoints; the
      28 October follow-up includes cached MACE-MP-0 medium parity and bond scans.
- Re-run the batched-driver comparisons (`relax_sweep.slurm`, `relax_gpu.slurm`, `md_gpu.slurm`) on an
  idle node
      with repeats (median and spread), archive them as a new set in `bench/baselines/` and regenerate the
      published
      tables with `python -m bench.report`. Warm the other tools' engines too (their times now include one
      spline-table
      build). The current set (`a100-relax-md-2026-10`) is single runs on a shared cluster.
- Re-record the benchmark baselines on idle, controlled hardware (the Ice Lake CPU one is done:
      `bench/baselines/icelake-cpu-controlled-2026-11/`, #283, repeated on main 30d33575 in
      `icelake-cpu-controlled-2026-11-15/`, #318): the M1 Max baseline (`bench/baselines/m1max-metal.json`) was taken
      on a busy laptop (up to 2x run-to-run variation). Rerun the M1 Max benchmarks (Metal and the CPU row of
      "Typical speed", whose comparison figures were removed in #318) and archive them: #354. Use repeats and report
      spread. Done in `bench/baselines/m1max-2026-11-17/` (two rounds on an idle machine, 17 Nov).
- Redo the symmetrix-xl comparison on one machine with matched threads and precision, ideally with a CUDA
      comparison on the A100 (the M1 Max one, against Symmetrix-XL on Metal and symmetrix 0.3.0 on the CPU, is in
      `bench/baselines/m1max-2026-11-17/`); keep the setup notes in `bench/README.md`
      current.
- Run `bench/compare_serial.py` and `bench/compare_batched.py` with a real checkpoint (e.g. MACE-MP-0
  medium) on
      CPU, CUDA and Metal; archive the JSON next to the baselines.
- Attention conv weights: alias dE/dR with R (run the conv's sender pass before the receiver pass, which
  then
      writes dE/dR over the weight it has just read): one [E, K] buffer less, about 10 KB/edge in fp64 (#23
      att follow-up).
- CPU attention edge MLP: vectorisable activations (#304, `TM_ACT_SIMD`, CHANGELOG; measured on an
      exclusive node).
- CPU attention edge MLP buffers and passes (#308): tried and not kept. The lean path (the production one;
      the non-lean path only runs with `TM_ATT_MLP=0`) was fused into one parallel loop over blocks of 64-256
      edges (all layers per block, activation / A+B add / mask on the block in cache, no hidden-activation
      buffer, no second gradient buffer, no basis-gradient array). Synthetic attention model (128x0e+128x1o, 8/22/38,
      r_max 6), shared node, so noisy. Edge MLP is 85% of the call there (fp64, 1 thread, 320 atoms: forward
      1621 ms, backward 1627 ms of 3832). One thread, 320 atoms, call median fp64 / fp32: old 3643 / 1842 ms,
      block 64 +4.9% / +6.7%, 128 +1.8% / +3.1%, 256 +0.2% / +1.5% (all slower). 16 threads, 320 / 1080 atoms,
      fp64: 128 -2.5% / -4.9%, 256 -2.3% / -4.5%; fp32: 128 +2.9% / +2.7%, 256 -2.0% / -2.8% (mixed signs;
      3 interleaved rounds, node load about 15, so not conclusive; no exclusive-node run was made). Results: forward bit-identical, backward at rounding level (OpenBLAS picks another kernel for a
      small row count: 128-row blocks differ by 3e-9 of the largest force in fp32; one block of all edges is
      bit-identical to the old path). The fused result is thread-count independent. The activations and masks
      are cheap next to the GEMMs, so removing their passes does not pay. Not tried: the dE/dR aliasing (needs
      `conv_host.hpp`) and per-chunk R in the conv.
- Attention conv: compute R per edge chunk inside the conv (last edge-MLP GEMM fused into the
  materialised-weight
      conv) so neither R nor dE/dR is materialised (#23 att follow-up).
- Lean attention edge MLP and the first-block element-pair radial on Metal (`MEdgeMlp`: MPS GEMM straight
  into R,
      mask on the last hidden layer; the exporter change already applies) (#23 att, Mac follow-up).

### Large systems on CUDA (#19, branch `cuda-tiling`)
- Regression tests in `tests/` for tiled runs (tiled vs untiled across variants, determinism: `test_cuda_tiling.py`; NVRTC and
      `TM_JIT=0`, the GPU graph build `TM_DEVICE_GRAPH_EDGES=1` bit identity, `prepare_graph` / `None` edges, int32 image
      shifts: `test_cuda_owned_graph.py`; auto tiling: `test_cuda_memory.py`, W1/W2 close-out; the >2^31-element indexing check is its slow test).
- W1/W2 close-out follow-ups (`w1w2-close`, CHANGELOG): done there: fp64 capacity re-measured (13.0M atoms, 6.42 KB/atom peak: target
      6.5 met), pinned buffers allocated at once (10M first call 32.9 -> 30.8 s, second 29.2 -> 27.9 s), host offload buffer by
      register (24.1M first call 119 -> 89.9 s with the 1 GiB tile-growth reserve), counts-only MD graph (10M step 30.83 -> 28.99 s,
      MD at 20.1M atoms), indexing audit above 2^31 elements, the tiled regression tests. Closed in `merged-verify` (CHANGELOG): (1) the 16M "third `md()` call" failure was the speculative chunk snapshots (72 B per atom per step beside 1 GiB free), now capped by the free memory; (2) relax and NpT at 2^21+ atoms tested against stored edges (relax needed the optimiser-step release; stored edges cannot relax 2.1M atoms). Open: (3) fp32 repeated-call capacity is 25.0M atoms, 25.74M runs one call
      (the second is out of memory: only 0.5 GB free after the first, no regrow); (4) the first call at 24-25M atoms is still 17-20 s
      above the steady call (pinned allocation of 65 GB plus kernel and table setup); (5) done in #112: MD and compute() beyond 2^31 edges run on
      the counts-only graph (tile-local ids in the lazy tile lists); a real-model MD run beyond 22M atoms is still to be timed.
- Relaxation and MD above ~10M atoms (`merged-verify` follow-ups): (a) done in #114 (`engine.reserve_external`, the relax
      driver reserves the optimiser's memory, no release at 4.0M fp32 / 2.1M fp64; MD retries a single structure that runs out of
      memory). #122 also covers correctness at 2.16M atoms: counts-only FIRE/L-BFGS relaxation in fp64/fp32 and fp64 NpT
      against stored edges (`tests/relax/test_relax_large.py`, slow; it now keeps fp32 L-BFGS and fp64 NpT, the small twin in
      `test_relax.py` covers the other optimisers and precisions; BFGS only small because its Hessian is dense). Left: L-BFGS's captured step keeps ~130 row vectors of temporaries per step (6.75 GB at 2.16M atoms, beside 40
      vectors of history), which a leaner two-loop recursion could cut; the MD chunk reservation (`TM_MD_RESERVE_STEPS`) starves
      the 15.9M-atom rebuild, so MD near the limit runs one step per sync; (b) the relax
      optimiser step is retried but later steps of `_advance` (cell algebra, constraints) are not; (c) MD at 16M atoms takes about 55 s per step
      with no speculative chunk (each step syncs, host work is negligible against the step); (d) addressed in #319: counts-only
      graphs materialised during host-offload planning regenerate and drop their edges again, restoring `graph_counts_only=1`.
      Same-version geometry switches can rematerialise them (fp64/fp32 synthetic regression). The earlier 16.1M-atom run
      retained 6.7 GiB of graph arrays; a production-scale repeated 19.7M-atom MD rerun remains to be recorded.
      Not done for measured reasons: exact-radial fusion (no per-edge weights in the default spline radial), bf16 at rest (see above).
- Speed of tiled runs (#34, W2; A100-80, MACE-OMAT-0 medium, SrTiO3 fp32, E+F+S, compute() with a new
      neighbour list every call). Profile (TM_PROFILE, steady call): at 400k atoms untiled 1.06 s per call, 32k-row
      tiles keeping the backward reads 1.08 s, replaying 1.38 s; the extra is the replay alone (conv 234 ms, linear
      45, elem_linear 13, node_div 8, edge_sum 1); the conv backward costs the same per atom tiled. At 12.0M atoms
      (automatic, both layers replayed) the replay is 8.6-9.9 s of 44-46 s, per-tile geometry and harmonics in both
      passes 1.3-1.5 s, per-tile forces 0.9-1.2 s, small-tile GEMMs (linear, symcon) about 1.5 s more than untiled
      per atom, and 1.7-2.1 s of host time per call (TM_PROFILE `cuda host:` line: the arena's cudaMalloc after the
      workspace release 1.2 s, the kept tile lists' build 0.5 s). Done: the workspace is kept across neighbour-list
      rebuilds when the list fits beside it (`model._release_for_list`, TM_NL_RELEASE=1 for the old rule: 2.0M atoms
      6.88 -> 5.40 s, 4.0M with 8k-row tiles 13.39 -> 12.32 s), and tiles that the 15% margin held under 32k rows
      grow (`grow_tiles`, TM_TILE_GROW=0: 12.0M atoms 4k -> 32k rows, 45.5-48.3 -> 43.7 s). Round 5 (base 10.0M atoms
      31.4 s, 3.18e5): host keep (`TM_TILE_HOST`, CHANGELOG): replaying layers keep the linear after the conv (8 KB
      per atom and layer) in pinned host memory, copied per tile beside the computation, so copied tiles skip the conv
      and the linear in their replay: 10.0M atoms 26.1 s (3.84e5, target met), 12.0M 41.6 -> 35.1 s, 4.0M (8k rows)
      10.5 -> 9.8 s, bit-identical (job 61219498). Budgeted since (TM_TILE_HOST_MB, default a quarter of the
      available host memory, off under a quarter of the tiles): 10.0M atoms with --mem=240G keeps 39% of the tiles,
      29.2 s (every tile 25.9 s, none 31.3 s; job 61225881). Still open: the first
      call at 10M+ (34.7 s: the 153 GiB of pinned memory are prepared in the background, the registration probably
      holds the driver while the call runs); the remaining replay of node_div/elem_linear (2% at 400k atoms; keeping
      the symcon input too would double the PCIe traffic); the arena's cudaMalloc after each release at 10-12M atoms (the idle arena could hold the
      neighbour search's output between calls); geometry recomputed per tile and layer in both passes.
      Round 6 (10.0M atoms, host keep budget default): the MD step was 12.7% slower than compute() because the
      rebuild kept torch's cached search blocks (fixed, CHANGELOG: 33.6 -> 30.9 s per step; the 27% more skin edges
      cost little, the conv skips past-cutoff edges: skin 0.5/0.3/0.1 = 33.6/33.1/32.8 s before the fix). Host stages of
      a compute() call (`compute stages`, job 61231428): setup 0.14 s, neighbour list 1.6 s (the search kernels alone
      0.53 s, job 61235360; the rest is torch's cudaMalloc of the 15 GB list after the arena was freed), prepare_graph
      0.17 s, arena cudaMalloc 1.1 s, engine 27.3 s. Tried and not kept: (a) keeping the arena beside the list
      (TM_NL_BYTES_PER_EDGE 44/30): only 17.5 GiB are free beside the 47.9 GB arena and the list plus the graph build
      need about 44 B/edge = 32 GiB, so the arena is still released (29.8-30.0 s, no change; job 61231379); (b) the
      search reading bin-ordered positions instead of gathering xw[order[t]]: 10M atoms 529 -> 534 ms, 1M 57 -> 53 ms,
      identical edges (job 61235360); (c) cell-list regeneration for MD graphs (+4%). Done (round 6, `counts-graph`, CHANGELOG): the counts-only graph for regen plans (the search's count pass gives each atom's
      degree, its receiver degree for a symmetric list: row_ptr from `counts[node_perm]`, no pair arrays, no sort, the arena
      stays beside the search, no fill pass or graph build; materialise-by-regen fallback for plans that are not fully
      tiled): 10.0M atoms 29.36 -> 27.80 s (-5.3%), 4.0M 11.17 -> 9.58 s, 2.0M 4.72 -> 4.68 s (job 61240738). Still open
      from it: the second call at 10M is 1.4 s slower in the engine than later ones (29.2 s against 27.8 s; not investigated: the baseline's second call is not slower); MD/relax rebuilds (`graph_inputs`) still build their list and graph; the counts-only graph was not tried there
      (`TM_MD_REGEN` regenerated 4% slower than stored edges before it). The pinned-memory
      registration of the first call (item 4) now runs beside the call (#115: 10M first call 29.19 -> 28.24 s). Left at 10M
      (28.9 s against 25.6 s, job 61476011): model preparation 0.9 s (spline tables 0.55 s), the arena cudaMalloc 0.62 s, the
      first GPU neighbour list +0.5 s, Python setup +0.3 s; `load(..., elements=)` now prepares the tables and
      kernels while loading (#115, `TM_PREPARE_AT_LOAD`: first call 28.5 -> 28.2 s, 8.0% above steady; at 98k atoms
      0.77 -> 0.32 s). The host keep registers 128 MiB chunks (#115 follow-up, job 61736409; was 1 GiB, and each
      registration stalled the call's kernel launches for about 40 ms): first call over the steady call 4.3% -> 2.8%.
      Left: the arena allocation (0.4 s; allocate it in chunks beside the forward pass) and a counts-only first call
      (-0.3 s, needs a tiling prediction from the edge count).
      #115 (14 November): 25.74M atoms fp32 now runs three calls in a row (128, 123, 123 s; the second call ran out of memory
      on a 0.57 GiB block torch kept reserved from the first call's outputs; `compute()` empties the cache before staging).
      Tried and not kept (round 5): harmonics computed in the per-tile geometry kernel, and the receiver of each edge
      read from the tile's receiver array instead of a binary search (bit-identical): per-tile geometry 0.53/0.58 ->
      0.47/0.52 s per call at 10.0M atoms (forward/backward), 0.4% of the call (job 61219333); host keep of only half
      the tiles (TM_TILE_HOST_FRAC=0.5) 28.8 s at 10.0M atoms against 26.1 s for all (the copies keep up).
      Tried and not kept: partial keep (TM_TILE_PART): a replaying layer kept the end of its conv -> linear chain
      (16 KB per atom) for as many leading tiles as memory allowed, so those tiles skipped the conv and linear in
      their replay (bit-identical). Forced at 400k atoms with 32k-row tiles: 1.383 s replaying, 1.251 s with 6 of
      13 tiles kept, 1.112 s with all. Automatic, it found little room: 2.0M atoms keep everything already; 4.0M
      (8k-row tiles) 12.32 -> 12.27 s (0.4%) once it left room for the next neighbour list, 13.42 -> 14.07 s when it
      did not (the larger arena is then reallocated every call); 12.0M 43.71 -> 43.64 s. Not attempted, for measured
      reasons: Morton/cell-ordered receivers (untiled Morton order gave 1.5% earlier, gather locality is not the
      limit, and the per-element linears need species-contiguous rows); replaying fewer ops (the replay is already
      only the conv chain the backward reads); removing the lazy lists' per-tile host sync (lazy lists cost 0.4% at
      400k atoms with 32k-row tiles, 1.388 vs 1.383 s).
      Round 7 (#105, CHANGELOG; job 61927215, `bench/baselines/cuda-tiled-host-keep-2026-11-16/`): the host-keep
      budget goes to the layers by replay saved per kept byte, so a partial budget keeps one layer whole: 10.0M atoms
      25.5 -> 24.5 s per call with the same 59 GiB (4.08e5 atom-steps/s), 6.5M fp64 33.6 -> 32.3 s; half the host
      memory (`TM_TILE_HOST_SHARE=0.5`, 119 GiB) 23.2 s (4.32e5), left as an option because it doubles the pinned
      memory. Open from #105: 4.5e5 at 10.0M atoms. Not started: several tiles per host sync or a device-side tile
      loop, fixed-shape tiles for CUDA-graph capture, a planner that chooses from measured cost.
      Round 8 (#105 round 2, CHANGELOG; `bench/baselines/cuda-tiled-r2-2026-11-17/`, profile in `profile/`). Profile of
      main `e140c456` (job 61977414): 10.0M atoms fp32 24.5 s per call, the device busy 23.80 of 23.85 s (idle 51 ms;
      629 host syncs; 19 cudaMalloc, 2.8 ms; outside the engine 0.42 s: setup 156 ms, neighbour search 187 ms, results
      57 ms); kernels: conv receiver 8.9 s, conv forward 6.2 s (612 forward + 375 replayed tiles), linears 3.0 s, edge
      regeneration 1.14 s (four passes), dE/dH sum 1.1 s; replay 2.6 s (layer 0 all 306 tiles 1.7 s, layer 1 the 68
      tiles the host keep leaves 0.9 s); host-keep copies 4.9 s on their own stream, hidden. 25.4M fp32 91.7 s: busy
      88.0 s, host gaps 3.4 s (arena cudaMalloc after the release 1.3 s, Python setup 0.6 s), 1.1M kernel launches
      with 1.5 s of short gaps (4k-row tiles), the offload's row copy 7.8 s on its own stream, regeneration 3.5 s.
      Done: the counts-only graph after host-offload calls (25.4M 91.7 -> 89.8 s, 13.0M fp64 96.3 -> 95.2 s),
      `TM_REGEN_ONCE` and `TM_TILE_DEV_KEEP` (10.0M 24.5 -> 23.0 s; 22.5 s with `TM_TILE_HOST_SHARE=0.5`, 4.45e5).
      Both were opt-in at first and are the default since the capacity runs of 17 November
      (`bench/baselines/cuda-tiled-defaults-2026-11-17/`: `compute()` at 10-22M atoms fp32 and 6.5-11M fp64, sizes mixed
      in one process, MD at 10-20M and relaxations at 2-16M atoms run as with both off, same results, no slower; they
      use device memory the call leaves free, 73 instead of 54 GiB at 10M atoms, and keep 300 bytes per atom for the
      next search and 3 GiB free). Graphs from 2^31 edges are never materialised.
      Tried and not kept: (a) the node arena mapped with CUDA virtual memory (512 MiB chunks) and trimmed from its end
      instead of released before the neighbour search (`TM_ARENA_VMM`, `trim_workspace`; patch in the #105 round-2 notes):
      25.4M atoms with the stored list 91.6/91.7 -> 92.5/92.7 s (mapping 78 GB in chunks is slower than one cudaMalloc),
      with the counts-only graph 89.5-89.6 (released) vs 89.6-89.8 s (trimmed), job 61983920; (b) 64k-row tiles at 10M
      atoms 24.22 s against 24.33-24.36 (-0.5%, rounding-level), at 12M no gain (job 61978201). Measured, not attempted:
      (c) Morton-sorted atoms (a spatial key within each species): distinct senders per tile 6.95 -> 4.02 per row at
      10M/32k rows, 9.72 -> 5.15 at 25.4M/4k (`tstats.py`), calls 24.35 -> 24.05 s (-1.3%) and 91.5 -> 91.2 s (-0.4%)
      with the atoms sorted in Python; the graph-build key belongs to #109; (d) tiles per host sync / a device-side tile
      loop: the 629 syncs per call leave the device idle 51 ms of 23.85 s at 10M, 165 ms before the lists' k_runs at
      25.4M (0.2%); (e) fixed-shape tiles for graph capture: launch gaps 75 ms (0.3%) at 32k-row tiles, so not pursued
      (1.5 s at 25.4M's 4k-row tiles, where the lazy tile lists' per-tile host sync rules out capture as it stands); (f) the
      remaining node_div/edge_sum replay of host-kept tiles: 0.11 s per call at 10M (0.45%), less than keeping their
      inputs would cost in kept tiles; (g) a planner from measured cost: forcing the alternatives (`TM_TILE_KEEP`,
      `TM_TILE_HOST`, `TM_H_OFFLOAD`, `TM_TILE_GROW`, 16k/64k rows, untiled) at 2M, 4M, 10M and 12M atoms found the
      automatic choice the fastest feasible one within its memory policy (only more host memory, or the device memory
      the opt-in switches use, is faster; job 61978201). Still open: 4.5e5 at 10M with default settings; the arena
      allocation and the 1.5 s of launch gaps at 25M.
- Tiled capacity after the host offload (W1 follow-up, `engine.host_offload`): the node arena is 3.01 KB/atom
      fp32 at the limit (3.07 before the best-of-four placement), peaking in layer 1's forward (its input 0.5, layer
      2's input H 2.0 being written, the skip connection 0.5); 25.6M atoms of SrTiO3 fit on an A100-80. Done: the
      row fetch overlaps the previous tile (prefetch, +0.9% instead of +7.7% at 12M atoms with 8192-row tiles), and
      near the limit the tiles grow (24.1M: 32k rows, 96 s per call; 25.0M: 16k rows, 101 s). Left: (1) the first
      call near the limit still uses the estimate (24.1M: 16k rows, 119 s; 25.0M: 8k rows, 127 s), the regrow
      takes the measured headroom only once and keeps half of it; (2) the row copy runs on SMs (16 blocks): a
      copy-engine gather (host-side packing of each tile's misses) would free them, but needs the miss list on the
      host; (3) the caller's neighbour list (20 bytes per edge) plus the graph build (16) is now about 36 bytes per
      edge at prepare_graph; (4) the earlier options (b) spatial node order across species with a rolling per-row
      lifetime of H/dE/dH, (c) the skip gradient recomputed in layer 1's tiles, and offloading layer 2's input H
      while layer 1's forward writes it (it is 2.0 of the 3.01 KB/atom peak) remain possible.
      Tried and not kept: H and dE/dH stored in 16 bits at rest (fp32 compute), which would save 1-2 KB/atom.
      Against fp64 on rattled SrTiO3 (1080 atoms; budget 2e-4 eV/A max force, fp32 today 5.7e-6): bf16 H and
      dE/dH 1.6e-2 eV/A and NVE drift 7-10x fp32; fp16 2.2e-3; fp16 scaled by 2^10 on dE/dH only 4.9e-4 (passes
      on water, 1.2e-4). Energy and stress pass in every format. No overflow (scaling changes nothing): the error
      is the mantissa. Real tiled bf16 kernels matched the emulation to 4e-8 eV/A.
- Conv backward is 61% of an untiled call (receiver pass 37%, sender pass 25%). A warp-per-edge receiver
      pass was tried and was slower (599 vs 472 ms at 400k atoms); see PERF_NOTES.
      W3 (`TM_CONV_SPLIT`, auto in fp64): split sender pass from 4096 rows plus one receiver channel per thread
      where the default was two; OMAT-0/MPA-0/OFF23 medium 4-7% faster from 10k atoms to 1M, OFF23 small 2-3%
      (CHANGELOG). Tried and not kept: the split in fp32 (102k atoms fp32, per pass forward 58.0 -> 67.4 ms,
      receiver 69.9 -> 90.0, sender 63.7 -> 66.1; call 265.6 -> 297.4 ms; three groups 321.9 ms; 1M atoms 2636
      -> 2943 ms), the fp64 forward pass (114.4 -> 130.8 ms) and the fp64 receiver split (OMAT-0 102k layer 2
      131.3 -> 125 ms against 118.5 with one channel per thread; OFF23 small +24%), although registers fell
      (fp32 layer-2 receiver 168 -> 127/130, forward 106 -> 66/78): the repeated per-edge work (spline location,
      harmonics, the receiver's 17-value reduction and gY/gr update) costs more than the occupancy gains; the
      receiver does not get under ~120 registers by output-l groups. One receiver channel per thread on OFF23
      small (C = 96, default three): +35%. Not measured: MP-0 medium/small, MP-0a small (not in the model
      cache), real attention models; the fp32 receiver with one channel per thread.
      Spline-coefficient loads (W3 round 3, OMAT-0 medium SrTiO3, A100-80, diagnostic builds): the NVRTC kernels
      already locate the spline once per edge and load each weight column once (one float4 in fp32, two
      double2 in fp64); no row is shared between paths (each path has its own columns). Replacing the
      coefficient loads by constants cut the conv passes 191 -> 168 ms (fp32) and 416 -> 342 ms (fp64) at 102k
      atoms; reading the same row for every edge (all cache hits, same instruction count) 155 / 338 ms. So the
      remaining spline cost (12-19% of the conv) is the cache/memory side, not load issue. Kept: fp64 rows in
      two planes (`TM_SPLINE_PLANES`, CHANGELOG; -2 to -3.5% per fp64 call, -2.1/-2.5% under PR #68's fp64
      rule, so near the 3% gate). Tried and not kept (102k atoms, conv ms fp32 / fp64): `__ldg` (190.8 / 415.5,
      noise); `ld.global.nc.L1::no_allocate` (212.7 / 620.3: fp64's second double2 hits the line the first
      fetched); L2 `evict_last` policy (191.6 / 438.1), with no_allocate (192.9 / 609.8); computing the next
      edge's spline location one iteration ahead (`TM_CONV_PIPE=1`: 193.0 / 473.2 vs 191.4 / 460.8 in that
      job), with the index loads two ahead (`=2`: 213.0 / 468.5), and `prefetch.global.L2` of the next edge's
      coefficient lines on top (232.2 / 505.9): the extra live registers (layer-2 fp32 forward 106, receiver
      168, sender 138) cost more than the hidden latency. Done (round 4, `TM_CONV_LOC`, CHANGELOG): a per-edge
      location buffer (row index, t, 1/h) written by a small kernel per pass group, 4-5% per call from 10k atoms.
      A first version where the forward kernel wrote it (graph-sized per conv, untiled only, read by the backward
      passes) gave 2.3-4% (102k fp32 272.4 -> 266.1 ms); reading it in the forward pass too doubled the gain.
      Dropped (0.3% of the call, see below): one location pass per call instead of per pass group (needs a graph-sized buffer per conv layer
      from its forward to its backward), and the `edge_sum`/`node_div` locates of density blocks (their own
      radial). Not tried: species-pair grouping (rows are 20-40 KB, L1 holds a few, and sorting edges by row lost the gathers'
      locality before).
      Tried and not kept (round 6, `conv-knots`, A100-80, OMAT-0 medium SrTiO3 102k atoms, compute() with a new
      neighbour list per call, error against fp64 `radial="exact"` on 1080 atoms rattled 0.15 A; scripts in
      `scratch/2026-11/dev/conv-knots`, jobs 61231165/61231250/61231404/61231576). (1) Coarser tables: the
      default `spline_tol=1e-7` builds 1413 intervals per pair table on average (6 pair tables x 1794 columns,
      about 232 MB in fp32). fp32 ms per call / max force error eV/A /
      max stress error eV/A^3 by `spline_tol`: 1e-7 226.1 / 8.7e-6 / 1.8e-8; 3e-7 223.1 / 8.1e-6 / 2.7e-8; 1e-6
      221.7 / 1.0e-5 / 2.3e-8; 3e-6 218.7 / 2.2e-5 / 3.7e-8; 1e-5 217.7 / 8.3e-5 / 5.7e-8; 1e-4 216.8 / 7.7e-4 /
      5.4e-7; 1e-3 222.8 / 9.2e-3. fp64 (ms / dF / dS): 1e-7 429.8 / 1.4e-6 /
      1.7e-9; 1e-6 427.0 / 7.3e-6 / 4.6e-9; 1e-5 422.9 / 8.4e-5 / 3.7e-8; 1e-4 423.0 / 7.7e-4 / 5.6e-7. A table
      1000x coarser (about Symmetrix-XL's knot count) buys 4.1% (fp32) / 1.5% (fp64) at 100x the accuracy target;
      the in-target 1e-6 buys 1.9% (fp32; its force error already sits at the 1e-5 fp32 test limit)
      and 0.6% (fp64, 7x over the fp64 force limit). `TM_PAIR_SEGS` 32/64/256 and `TM_PAIR_GRID=0`
      move the call by under 0.3% (224.3 / 223.3 / 224.3 vs 223.7 at 128 segments; shared grid 224.9). So the
      cost is the coefficient bytes read per edge (about 20 KB, independent of the interval count), not table
      residency; the default tolerance stays. (2) E22: two channels per thread already is the default in the
      receiver and sender passes (the fp64 receiver takes one, PR #68);
      the forward with `TM_FWD_CPT=2`: fp32 224.2 -> 229.3 ms (+2.3%), fp64 429.4 -> 423.2 (-1.4%): below the 5%
      bar. fp64 `TM_RECV_CPT=2` 477.2 (+11%), `TM_SEND_CPT=2` 430.0, `TM_CONV_SPLIT=0` 476.6, `=1` 527.9,
      `TM_CONV_SPLIT_K=3` 430.7, `TM_CONV_SPLIT_PASSES=rs` 430.4. (3) Register caps (`__maxnreg__` injected in the
      NVRTC source of one pass, layer-2 fp64 forward/receiver/sender 174/252/176 registers, fp32 108/168/139):
      fp64 receiver 168 / 128 / 192: 438.4 / 493.8 / 444.7 ms vs 429.4; forward 128 / 96: 432.4 / 489.5; sender 96:
      429.3. fp32 receiver 128 / 144: 248.1 / 248.5 vs 224.3; forward 80: 226.6; sender 96 / 112: 224.9 / 224.3.
      Spilling costs more than the occupancy buys, so the register allocation stays at the compiler's choice
      (code reverted). (4) One spline-location pass per call: `k_conv_loc` is 0.56 ms of 216.6 ms (0.3%) at
      102k fp32 (profile-r5), so removing three of its four launches cannot reach 1%: dropped from the open list.
      Tried and not kept (W3 round 5, factored radial, plan "Ideas taken from competitors" item 2): spline the
      last hidden layer (64 wide) and form each edge's weights as h(r) W_last in the conv kernels. Eligible on
      every real model checked (MACE-OMAT-0, MPA-0, OFF23 small/medium: e3nn FullyConnectedNet, last layer
      linear, no bias), but it trades 4 coefficient loads + 3 FMAs per weight for 64 FMAs per weight, and
      round 3 bounded the whole spline cost at 12-19% of the conv. Arithmetic: OMAT-0 102k-atom SrTiO3 has
      7.55M edges (74/atom), layer 2 has 1280 weights per edge, so h W alone is 6.2e11 FMAs per pass: 63 ms fp32
      / 127 ms fp64 at A100 peak, against 34.8 / 86.1 ms for today's whole layer-2 forward. Timing prototype
      (forward NVRTC kernel only, `TM_FACT_PROTO`, lower bound: the h row from the existing table into shared
      memory per warp, W in 64 registers shared by all paths, numbers wrong; job 61218012, A100-80) at 10k /
      102k atoms, forward pass layer 1 + layer 2: fp32 1.32 + 3.44 -> 5.41 + 9.37 ms and 12.9 + 34.8 -> 54.2 +
      93.8 ms (call 220.6 -> 319.5 ms); fp64 2.84 + 8.59 -> 12.97 + 22.18 ms and 28.2 + 86.1 -> 138.5 + 268.6 ms
      (call 427.8 -> 720.7 ms); layer-1 forward registers 48 -> 168 fp32. The receiver and sender passes would
      add the same per-edge h W work (the receiver also needs dE/dh = W gw for dE/dr). Even 3xTF32 or fp64 DMMA
      tensor cores (floors ~24 ms fp32, ~64 ms fp64 for the layer-2 forward's h W) cannot recover more than the
      12-19% the coefficient loads cost. Not worth pursuing on these models.
      Tried and not kept (W3 round 7, `fp64-dmma`, fp64 DMMA `mma.sync.m8n8k4.f64` in the conv; analysis plus
      upper-bound timing, no kernel written). Structure (OMAT-0 medium, A100-80, 102k atoms, 7.55M edges, call
      430 ms, conv 78%): layer 2 has 10 paths, 86 CG entries, 76 (path, m1, M) pairs, 22 (path, m1) rows and 40
      (path, M) outputs per edge and channel (layer 1: 4 paths, 16 entries); weights are channel-diagonal
      (out[u,M] = sum w[p,u] A[M,(p,m1)] h[u,m1], A = CG.Y per edge), so a tensor-core tile needs K = (p, m1) <= 22
      and M <= 16 with 76/352 = 22% of the dense A nonzero (block-dense per path, 8x4 tiles of path blocks 1x1..7x3),
      i.e. 6 to 12 DMMAs per 8 channels per edge, 12-24 SMSP clocks per channel: no better than the 27-29 clocks
      of the FMA code for the whole contraction (the 2x DMMA rate is lost to padding). The receiver's channel
      reductions (gY, gr) as tensor products with K = channels need a second GEMM for dw and come to about the
      time of the whole kernel with the contraction removed. Bound experiment (temporary `TM_DMMA_X` modes in the
      NVRTC generators, wrong results, contraction taken as free but B-build w*h, spline evaluation, loads and
      reductions kept; jobs 61258317 base, 61258666): 102k fp64 kernel ms base -> contraction free: forward (2 layers)
      113.7 -> 86.7, receiver+gh (layer 2) 138.9 -> 90.4, receiver (layer 1) 56.3 -> 25.9, whole call 430.4 -> 324.6
      (-24%, the ceiling for any tensor-core scheme); C=256 (synthetic, 20k atoms) 178.1 -> 134.5. But removing only
      the per-thread c(m1,M) = sum cg*y multiplies (86 redundant FP64 multiplies per edge and channel, same for
      all lanes; `TM_DMMA_X=1`) already gives the whole forward gain (113.7 -> 87.1; the z/acc FMAs cost nothing
      visible, hidden under the loads), and in the receiver it gives 2 ms. So the forward's remaining cost is the
      spline loads and evaluation, which DMMA cannot touch, and the DMMA-recoverable part is the c multiplies,
      at most 26 ms = 6% of the call. Delivering c from shared memory or a per-edge buffer (38 LDS.128 per warp
      and edge instead of 76 DMULs, 608 B/edge of buffer, 4.6 GB at 102k atoms) is expected to keep half of
      that (about 2-3% of the call, under the gate), E22 (two channels per thread, which halves the c cost)
      was measured no faster before. Nsight counters are not permitted on BlueBEAR (ERR_NVGPUCTRPERM, job
      61258483), so pipe utilisation was not measured directly. No DMMA kernel built; code reverted.
- Multi-system batches with tiling are covered by the variant checks only on small systems; check
      per-system virials of large tiled batches.

### Known correctness gaps
- E16 remaining: the FP32/Metal rounding floor and phonon/Hessian convergence for non-C2 splines.
- E18: bond scans (dimers, crowded bonds) per real checkpoint through mace-torch, CPU, spline and GPU.
- Transactional whole-engine allocation-failure recovery; resource limits for very large image
  enumerations.
- E19 and E21 before trusting accelerated simulations: phonon/Hessian convergence, ensemble distributions
  and
      effective samples per second (E20, the pressure across neighbour rebuilds, is done for turbomace.md's
      NpT).
- Scale tests still open: more than 2^31 flat feature elements on GPU (CUDA). Spline-table memory with
  many
      elements and pair-dependent radials is measured (#23 pairrep, PERF_NOTES): per-pair grids
      (`TM_PAIR_GRID`)
      cut MACE-OMAT-0 medium with 7 elements from 8131 to 2045 MiB (fp64; fp32 half); with 8 elements
      ((Sr,Ba,Ca)(Ti,Zr,Hf,Nb)O3) 2621 MiB, 1979 MiB with shared tables for equal radii sums
      (`TM_PAIR_DEDUP`), just inside the 2 GiB CPU budget (it fell back to the exact MLP before); 9-10
      elements in fp64 will exceed it again. Open: the same per-pair grids on Metal (`kernels.hpp` k_locate,
      `metal_engine.mm` fill_sploc, which keep the shared grid). MACE-MPA-0 medium with 8 elements needs
      1593 MiB in fp64 (4431 before; 2109 without `TM_PAIR_DEDUP`). Decide whether the default CPU budget
      should rise to 4 GiB; for `apply_cutoff=False` models one table in the transformed distance would serve
      every pair.
- torch-sim on GPU in long runs: autobatching with the Verlet skin, NPT and cell filters.
- MD blow-ups that keep finite, in-range positions still stop the whole `MD.run` instead of failing one
      structure: an NpT cell collapse (singular cell, image counts beyond int32), coincident atoms. `md(...,
      domains=)` stops on any blow-up. Only the neighbour search failing on positions non-finite or beyond 1e7 A
      is caught per structure (`driver._runaway_of`).

#### Qualification backlog (27 Oct 2026 audits)
Correctness and qualification first, then performance experiments. The original audit files were folded into
this section; the finished parts are in `CHANGELOG.md`.
1. **E16, spline continuity after storage.** FP64 CPU/CUDA coefficients now remain double; FP32/Metal retain
   float. Refinement checks quarter/midpoints; `spline_error` samples stored polynomial values/derivatives
   after rounding in double arithmetic, excluding backend evaluation roundoff. Unmet interval-cap and
   stored-error targets warn. Native tests check both sides of knots. FP32 rounding and non-C2/Hessian
   convergence remain open; do not interpret the diagnostic as a global energy/force bound.
2. **E17, undefined geometry.** CPU/Metal evaluations and CUDA `compute_graph` now reject invalid geometry on
   each call, including isolated nonfinite positions and unrepresentable distances. CUDA `compute_torch` keeps
   its asynchronous default: use `check_geometry=True`, or call the engine checker before another evaluation,
   for synchronized recoverable errors. Native CUDA neighbor validation covers empty-cell inputs too.
   Unchecked
   pointer APIs still require valid buffers and topology/version management.
3. **E18, checkpoint cutoff screening.** Some synthetic source models (nonlinear, nonlinear_mixed, attention)
   already jump at the cutoff in original MACE; that is source-model behaviour, not a conversion error. Run
   bond scans (dimers and crowded bonds) through mace-torch, CPU exact, spline and GPU for each real
   checkpoint, tracking energy, force, work consistency and topology changes.
4. **Allocation failure:** a CUDA out-of-memory error (`cuda_detail::OutOfMemory`: `cudaMalloc` or cuBLAS)
   resets the engine's graph, graph version and prepared tables and leaves it usable, which the OOM back-off
   in `relax`/`md`/`compute` relies on; other CUDA runtime failures invalidate the engine and require reload;
   capture cleanup, constructor resources and NVRTC module/program ownership are exception-safe. Tests inject
   `cudaMalloc` failure after capture: out of memory leaves the same engine correct, another error code
   rejects reuse until a fresh engine is loaded (`tests/backends/cuda/test_cuda_resources.py`). Transactional
   recovery from other runtime failures remains unsupported. Caller arithmetic can still overflow before
   `ensure`. Very large valid image enumerations need resource-admission limits; partial-PBC native cells
   still need a fully invertible cell.
5. **fp32 total energies with large atomic offsets:** CPU/CUDA now assemble final energies in double,
   independently of float feature storage; Metal host outputs preserve double offsets too. Regression tests
   compare offset changes, node/system energies and unchanged derivatives. Resident MPS outputs remain float32
   and cannot preserve sub-ULP interaction changes; compensated total sums need not equal sums of
   already-rounded node outputs.
6. **Before trusting accelerated simulations:** E19 phonon/Hessian convergence with displacement sweeps (cubic
   Hermite is not generally C2); E20 pressure across neighbour rebuild cycles (done for `turbomace.md` NpT:
   `test_md_npt_reuse_matches_fresh_lists`, long runs in `docs/guide/md.md`); E21 ensemble distributions
   and effective samples per second, not mean temperature or short NVE runs.
7. **Numerical controls worth keeping in the qualification suite:** independent-system translation, rotation,
   permutation and batch-splitting tests. Translating by 1e9 Å moves exact forces about 3e-8 eV/Å
   (conditioning from subtracting large coordinates, not broken invariance); compare wrapped coordinates plus
   image counters for long trajectories.

#### Research experiments (unscheduled)
- **E22 two channels per CUDA thread** (reuse spline location, spherical harmonics and CG-times-harmonic terms
  across channel u and u+32). Already on the CUDA list below. Compare 1, 2 and (if registers allow) 4 channels
  per thread, collecting registers, spills, occupancy and L2/DRAM traffic. Keep it only for at least 5%
  complete-call gain beyond noise, otherwise retain the existing path.
- **E23 exact edge-aligned SO(2) convolution** (Passaro and Zitnick, ICML 2023). It is algebraically
  equivalent to the full convolution only if every angular component, path and learned weight is kept;
  truncating orders or changing the radial network/nonlinearity changes the model. Low-order, channelwise
  specialised kernels may beat it. Build a one-operator reference prototype first.
- **Exploratory:** E24 Wigner-6j recoupling eligibility, E25 grid contractions (SCALE-CG assumes fixed CP
  rank), E26 shared geometry for committees and calibrated uncertainty, E27 heat current and seeded reverse
  passes, E28 multiple time stepping with an exact residual split, E29 explicit long-range capability
  (charge-conditioned local MACE is not an electrostatic model).
- Require any improvement to show up in the complete declared workload at the same numerical budget, including
  memory and repeated-timing uncertainty.

### Multi-GPU domain decomposition (#120, Sulis results in `bench/baselines/sulis-dd-2026-11`)
- 6-GPU points of the fixed-mode scaling series and weak 170k on 9 GPUs (start-up failures of jobs 2292632/3;
      reruns 2295043/4 with `bench/domain/slurm/scale.slurm`).
- Halo overlap where the exchange is short: on 2 GPUs at 170k atoms/GPU (untiled) the interior/boundary tile cut
      costs ~9 ms per step, about half the 18 ms exchange it hides, so 2 GPUs run 91.4% against 94.5% on 3 (job
      2295797, `bench/domain/slurm/w170k_prof.slurm`). Choose the overlap per graph (exchange time against the
      cut's cost), or make the cut cheaper.
- Small domains across nodes: 345k atoms on 9 GPUs reach 77%, 14.5 ms of halo per step left exposed. Fewer bytes:
      fp32/bf16 halo rows, only the channels the next layer reads, or a per-step ghost selection (25-36% fewer rows,
      `halo_rows.py`).
- Counts-only capacity and speed on 6 and 9 GPUs; repeats at 6 and 9 GPUs.
- Host offload with the halo overlap (today the overlap is off while offloading: +7-8% per step across nodes).

### Performance ideas

#### CUDA (each worth single-digit percent; see PERF_NOTES)
- **Non-conv kernels at large N (`nonconv-large`, 9 Nov; done: sorted-key offsets, 3xTF32 linear, see CHANGELOG).**
  Profile before (102k fp32, job 61258627, device busy 216 ms; conv 147 ms = 68%): cuBLAS sgemm 31.5 (14.5%), `k_count`
  8.1, symcon 8.0 (bwd 5.0, fwd 3.0), `k_nl_pairs` 5.1, `k_node_div_bwd_v` 3.2 + `k_node_div_es_v` 2.3, `k_dvec` 2.6, `k_geom`
  2.3, `k_zbl` 1.5, edge radix sorts 0.7, forces/virial 1.3, memsets/copies 0.5. 1M (job 61259317, after the changes, busy 2061 ms): conv 1499 ms
  (73%), k_lin_tc 0.27 s total, symcon 0.08, `k_nl_pairs` 0.05, node_div 0.05, k_dvec 0.025, k_geom 0.021. Tables:
  `scratch/2026-11/dev/nonconv-large/kernel-tables.md`. What is left outside the conv is ~56 ms at 102k, none above 12%: the
  linears (25 ms; the tensor-core kernel runs at ~36% of the TF32 pipe, no gain from chaining, a 3-stage pipeline or a
  128-row tile was not tried), symcon (8 ms; NVRTC kernels, one thread per (atom, channel), coefficient loads), the
  neighbour search (5 ms), the double-precision edge geometry and harmonics (k_geom + k_dvec, 5 ms: fp64 spherical harmonics
  and their gradient per edge, kept in double by design).
  Tried and not kept: `TM_LIN_TC_CHAIN=2/4` (102k 213.8/212.9 vs 213.5 ms for 1, energy error 2.0e-6/4.2e-6 vs 0.9e-6 eV/atom).
  Not tried: a fp32 harmonics path for the edge geometry (accuracy), fusing the elementwise kernels (together 2.6 ms at 102k).
- **Non-conv kernels at large N, round 2 (`nonconv-2`, 9 Nov; done: 128 x 64 tensor-core linear, several nodes per thread in symcon, geometry kernels in registers; see CHANGELOG).**
  Remaining profile (fp32 102k, busy 197.4 ms, conv 148.3 = 75%, call 206.8 ms = 4.9e5 atom-steps/s): linears 23.5, symcon 6.9, `k_nl_pairs`
  5.0, `k_node_div_bwd_v` 3.2 + `k_node_div_es_v` 2.3, `k_zbl` 1.5, `k_dvec` 1.15, `k_geom` 0.87, edge sorts 0.7, forces/virial 1.2. Host: of the 207 ms call,
  setup 1 + neighbour list 6 (5 on the GPU) + graph preparation 2 + engine 193 (`TM_PROFILE` stage line).
  **fp64 at 102k (job 61290115): call 425.7 ms, busy 416.3, conv 331.7 (79.7%), non-conv 84.6**: GEMMs 38.8 (9.3%), symcon 15.5, node_div 10.3,
  `k_geom` 4.5 + `k_dvec` 3.0, search 5.1. fp64 linears already run on the tensor cores (cutlass `d884gemm_128x64_16x3` and `xmma` f64 `tensor8x8x4`
  64x64 kernels, 31 + 35 launches): the analogue of the fp32 scheme (a hand-written DMMA linear with the segments/terms of `k_lin_small`, one launch per
  layer) can only save the launch/tail overhead and the gap to cuBLAS: the fp32 launches' FLOPs (~500 GFLOP, from the standalone 20.4 TFLOP/s at 2.63 ms for
  53.5 GFLOP) over 38.8 ms is ~13 TFLOP/s = ~66% of the 19.5 TFLOP/s DMMA peak, so even 85% would save 8 ms = 1.9% of the fp64 call, under the 3% gate,
  and a kernel would have to beat cutlass's own tile kernel: not built (analysis only, no measurement of a DMMA kernel for these shapes).
  Tried and not kept (standalone harness `scratch/2026-11/dev/nonconv-2/mb/lt.cu`, 1.63M rows x 128 x 128, V0 = the `k_lin_tc` of main: 2.63 ms):
  3-stage and 4-stage pipelines 0.97x/1.02x (4 stages: occupancy 1, 0.71x); 128 x 128 tiles 4x2 warps 1.14x but 2x2 0.97x; 64 x 128 0.69x; 256 x 64 1.05x;
  pre-split hi/lo operands in global memory (no `cvt` of the weights; the fp32 kernel would need 4 extra weight arrays): 0.97-1.06x, no better than splitting
  in the kernel (1.04-1.10x); `cvt.rna.tf32` vs integer rounding 1.08x for the integer one; minimum 2-4 CTAs per SM (`__launch_bounds__`) 0.86-0.98x;
  breadth-first MMA issue on the 64 x 64 tile 0.95-1.06x (on 128 x 64 1.15x; the kept kernel). Ablations of the 128 x 64 kernel (2.27 ms): no global loads 1.88, no
  A/B fragment loads and splits 2.14-2.26, nothing but MMAs + fragment adds + a skipped epilogue 1.53 (MMA-only floor 1.2: 9.1 clk per `m16n8k8` MMA, 137 TFLOP/s of 156).
  So the old kernel ran at 39% of the TF32 pipe, the kept one at 52-55%, and the remaining gap is the latency between dependent MMA chains, the loads and the fragment
  adds at two CTAs per SM, not an operand-supply limit. Next step for the linears would be a persistent kernel with the weights resident in shared memory
  (B hi+lo for K = 128 x 64 columns = 64 KB) and the A fragments read straight from global memory with a permuted k order (a thread's float4 of A feeds four MMA
  steps), which removes the A shared-memory traffic and the per-stage barrier; estimated floor 1.5-1.7 ms of the 2.3 (another ~6 ms at 102k, 3%). Not built.
  `TM_SYMCON_ATOMS=8` (nodes per thread): the backward spills, 23.5 ms (227.7 ms per call); fp64 backward with 4 nodes 18.5 ms vs 8.1 (R = 2 equals the unchanged 8.1).
  Not tried: a lane-count buffer so `k_nl_pairs<true>` skips its recount pass (~1 ms; the output order must stay: the owned-graph tests need the same
  edges as the host build), `k_node_div_*` (5.5 ms: spline locate per edge in the edge-sum part), fp32 harmonics for the edge geometry (accuracy).
- batch the roughly 70 small cuBLAS GEMM launches (0.9 ms of GPU time at 1080 atoms fp32, 0.8 ms fp64); a grouped
  hand-written GEMM kernel (one launch per linear, all paths) was slower than cuBLAS (#23 residual: OMAT-0 1080
  atoms fp32 4.14 -> 4.38 ms). **cuBLAS grouped GEMM tried and not kept (W3, November):**
  `cublas{S,D}gemmGroupedBatched` (CUDA 12.5+, fp32 and fp64) with one call per linear and wave of paths (paths
  writing the same block in later waves; element ranges of an elem_linear as groups; device pointer table written
  by a kernel from a by-value parameter pack so graphs carry it), 75 -> 23 GEMM calls per step. GPU time barely
  moves (1080 atoms fp32 0.90 -> 0.86 ms, fp64 0.81 -> 0.66 ms; 135 atoms fp32 0.56 -> 0.59 ms), and every grouped
  call costs about 0.45 ms on the host and serialises host and GPU (it behaves like a synchronous call): `compute()`
  1080 atoms fp32 6.9 -> 17.6 ms, 135 atoms 3.4 -> 14.6 ms, 11k atoms 32.2 -> 35.0 ms; under graph replay (fixed
  graph version) 135 atoms fp32 1.52 -> 1.69 ms, fp64 1.80 -> 1.76 ms. The launches it removes are hidden by graph
  replay (now automatic below 1280 atoms) and by GPU work above that; what is left is GPU efficiency of the small
  GEMMs, which a fused JIT linear (inside its producer/consumer kernels) would have to win;
  **(done for small graphs, W3 round 5: `TM_LIN_SMALL`, see CHANGELOG)** one kernel per linear and pass up to 1280
  atoms (fp32) / 384 (fp64): GEMM time at 64 atoms fp32 358 -> ~150 us. Open: (i) the kernel is no faster than
  cuBLAS from ~1000 atoms (fp32; a 64 x 64 tile, 4 x 4 per thread variant could move the threshold up), and in fp64
  loses from ~500 atoms; (ii) the per-launch floor is now 3.5-5 us for the small layers and 10-20 us for the
  4-block layers with several paths per block (stage latency: one global round trip per 128-wide k chunk); fusing
  a linear into its producer or consumer (the linear after the conv, the skip `elem_linear`, the linear before
  symcon) would remove those launches and the round trip of its input, not tried; (iii) cuBLASLt with tuned
  algorithms was not tried, since the per-path launches it keeps are the latency floor. Tried and not kept inside
  `k_lin_small`: a two-stage register prefetch (fp32 +1-2% at 64-135 atoms, +7-8% at 480-1080: more registers),
  more k groups (`TM_LIN_SMALL_CTA=32`: +1-7%), fp64 with FMAs instead of DMMA (64 atoms 0.720 vs 0.590 ms);
- (done, W3 round 4: `TM_CONV_GHBUF`, see CHANGELOG) a per-edge gH buffer so the conv sender pass becomes a plain
  sum. Tiled calls whose tile rows do not fit run each tile in receiver blocks (done, `room-fp64`: per-block
  sender lists inside a tile; 1M atoms fp64 5.25 -> 4.47 s); near the capacity limit (fallback or grown tiles) it
  stays off by design. Open: the block lists are rebuilt for every layer and tile (a radix pass and one host sync, not
  measured separately); keeping them for the second layer of a tile was not tried. Lazy sender lists and
  these sub-block lists currently require direct gradient execution: CUDA graph capture would need retained
  topology metadata and persistent upload buffers instead of in-pipeline host synchronization. The reverse-edge fused
  sender pass (`TM_CONV_FUSE`, #23) only pays with three channels per thread: with two (C = 128) the receiver
  kernel's extra registers cost more than the sender pass (OMAT-0 1080 atoms fp32 4.14 -> 4.52 ms, 8640 atoms
  21.8 -> 27.3 ms);
- (done, `room-fp64`) the choosers' `held` sums are one helper, `CudaEngineImpl::room_held`; the choices of call 1 and 2
  are identical on the 10M fp32 and 1M fp64 probes. Open: about 0.1 GiB (1M fp64) of what call 1 sees is still not
  counted on call 2 (some buffer outside `room_held`); harmless at the margins in use. The graph arrays that exist on
  every call (sender, receiver, edge permutation, image shifts) are counted only by the untiled gH chooser, as before:
  counting them in the others changes no choice, and dropping them there lost the buffer at 1M fp32 (2.60 vs 2.27 s).
- (measured, round 6: already the default in the receiver and sender passes; forward 2 channels is -1.4% fp64 / +2.3% fp32; see the conv-knots entry above) two channels per thread in the conv kernels (E22 above);
- fusing the small elementwise kernels (add, act, bias, energy axpys) into their neighbours was not tried (W3): at
  1080 atoms they are a few us each (fwd add 0.007, act 0.007 ms) and the 70 non-GEMM, non-conv kernels together
  0.72 ms fp32 including geometry, symcon and the neighbour list; under graph replay (below 1280 atoms) their
  launches cost nothing;
- (done, W3: the device graph build with kept scratch is the default from 4096 edges; `compute()` 1080 atoms fp32
  6.85 -> 5.74 ms) the remaining per-call host cost of `compute()` at small N: two host syncs per device build
  (index check, element ranges and row_ptr), the Python neighbour-list path (~1 ms at 60-135 atoms);
- a torch-allocator workspace callback;
- make `libnvrtc` an optional `dlopen` dependency, falling back to the generic kernels;
- the stored-monomial symcon kernels for L=0-only outputs (MACE-OFF23 small: walk symcon 0.17 vs 0.12 ms,
  +1.3% of the call; #23 corr follow-up);
- CUDA exact radial (#23 follow-up, #113): tiled consumers now compute weights per tile (`TM_REX_VIEW`).
  Untiled consumers, including layers of partially tiled attention models, still need graph-sized weights;
  the planner accounts for that limit. Untiled calls still materialise weights once. The tiled forward pass
  computes the weights without dW/dr (`TM_REX_VALUES`, -14% per call at 98k atoms). Not pursued: fusing the
  last radial layer into the conv `_wm` kernels. The profile on #113 shows that the MLP GEMMs are 70% of the
  exact call and reading Wm is not, so recomputing the last layer in every conv pass would be slower. Plain TF32
  on the MLP GEMMs is out on accuracy (5e-4 eV/atom); the fp32 MLP GEMMs run on the 3xTF32 kernel (`TM_REX_TC`, -9%
  per call). Tried and closed with #113: the input and activation passes (`k_rex_in`, `k_rex_act`, 14% at 98k)
  folded into the GEMMs. An fp64 kernel for the basis and first layer gave -1.8% at 98k atoms and was slower below
  2^17 edges (#424, closed); the fp32 passes in the 3xTF32 GEMM's epilogue gave no gain.
- the per-atom joint embedding (K6: 0.67 ms vs mace-torch 0.33 ms at 11k atoms) is the host NumPy path used only
  with per-atom features or `TM_EMB_SYSTEM=0`; the default per-system path gathers cached `[S, D]` rows in the
  engine (0.1-0.17 ms, faster than mace-torch at every size), so nothing was changed (W3);
- `TurboMACE.compute` on many structures: the ~0.9 ms fixed cost per call of the GPU path, which sets the
  128-atom threshold (not addressed by W4, which worked on the md/relax drivers).

#### Small systems: kernel structure (W3 round 4, branch `small-n`)
Profile at 64 / 135 atoms (A100-80, MACE-OMAT-0 medium, fp32, one graph-replayed call, job 61206699): 108 / 128
kernels, 0.80 / 1.31 ms; GEMMs 355 / 526 us (51 sgemm launches at 6-9 us each, latency-bound; the gemm-group work),
conv 277 / 546 us, symcon 52 / 70 us, everything else 127 / 193 us. Graph replay leaves almost no gaps (busy 811 of
a 988 us span, the rest is the staging copies), so fusing small elementwise kernels saves only their own ~1.5-2.5 us
each (as the fused readout found). Done: edge-split conv forward (`TM_FWD_J`), the small-row linear kernel
(`TM_LIN_SMALL`, W3 round 5), forces/virial load batching (see
CHANGELOG). Open:
- The conv sender pass at small N: one warp per (sender, slab) over all its edges, 112 / 212 us at 64 / 135 atoms
  (14-16% of the call) on 32 / 68 blocks. The edge split of the forward (J warps, partial sums in warp order) applies
  as is; not done here because the per-edge gH buffer work (sender as a plain sum) replaces that kernel when the
  buffer fits, which it always does at small N. If that does not land, split the sender like the forward.
- symcon at small N (52-70 us, N blocks of 128 threads) and the one-block `k_sys_energy`/`k_sys_virial_fin` tails are
  the next smallest-grid kernels; below 3% each.
- Tried and not kept: op-level streams (`TM_STREAMS=k`, W3 round 4, code in
  `scratch/2026-11/dev/small-n/cuda_engine.streams.cu`, test `test_cuda_streams.tried.py`): untiled calls under graph
  replay issued each op's forward/backward on one of k streams, ordered by the device memory ranges the ops read and
  write (last writer of each read range; last writer and readers of each written range; overlapping arena slots count
  as one; hidden dE/dr writers listed; exact radial/edge_mlp/unknown ops as barriers), each side stream with its own
  cuBLAS handle; captured as parallel graph branches. Bit-identical on every case checked, but MACE's op graph is
  almost a chain: the only independent work is the second layer's skip `elem_linear`, the first readout, ZBL and
  their backward passes (the arena's lifetime reuse adds further write-after-read edges; with `TM_PLAN=0` the
  schedule is no wider and the call slower). Gain on top of the edge-split forward (job 61210288, ms per call,
  1 -> 4 streams): Si 64 fp32 0.725 -> 0.715 (-1.4%), fp64 0.765 -> 0.760; SrTiO3 135 fp32 1.180 -> 1.157 (-1.9%),
  fp64 1.497 -> 1.483 (-0.9%); 8 x 60 fp32 2.058 -> 2.048, fp64 3.433 -> 3.408. Under 3%, so reverted. Splitting the
  conv backward into receiver and sender tasks (dE/dY, dE/dr beside the sender pass and the next layer's backward)
  was the one larger branch (~30 us at 64 atoms), but the per-edge gH buffer makes the sender depend on the receiver.
- Round 6 (`small-md`): forces and virial partials now share one launch below 1280 atoms (`TM_TAIL_SMALL`, -3.4% at
  Si 64 fp32, -2.8% at 135). Not done, each below the 3% gate on its own at 64-135 atoms (fp32 Si 64 call, 442 us in 78
  launches, job 61231446): the 8 `k_zero_multi` + 8 `k_axpy` gradient zeroing/accumulation launches (25 us, 5.6%, only
  worth it as one fused plan step), `k_conv_loc` x4 (13 us), the five DtoD copies (10 us), k_sys_energy/k_energy_final
  tails (4 us), `k_dvec` (6 us; mergeable with the forces launch). The 64x64-tile `k_lin_small` variant (item 3) was done in round 7 (below) as
  a 4 x 4 register tile: `k_lin_small` was 136 us (31%) of the Si 64 call.
- Round 7 (`lin-64`): the 64x64-tile idea of round 6 was done as a 4 x 4 register tile (`TM_LIN_SMALL_RM`) with the
  k split re-aimed at one wave of CTAs (see CHANGELOG): `k_lin_small` is still ~100 of the ~400 us of the Si 64 fp32 call
  because every launch has a floor of 4-6 us (4-16 CTAs: 5.4-6.6 us, one CTA's global round trip + multiply-adds +
  reduction, plus the launch), so what is left is the number of launches (17 per call), not the tile: only fusing a
  linear into its producer/consumer kernel removes it. Tried and not kept:
  - fused elementwise launches (`TM_FUSE_SMALL`, patch in `scratch/2026-11/dev/lin-64/cuda_node_ops.with-fuse.cu`): the
    energy op's memset + 3 `k_axpy` + `k_energy_final` as one kernel (sum in input order, bit-identical), its three
    gradient axpys and the residual add's two as one multi-pointer axpy: 6 launches fewer, job 61240785 (RM 4 tile),
    fp32 Si 64 0.4030 -> 0.3964 ms (-1.6%), SrTiO3 135 0.8155 -> 0.8082 (-0.9%), 8 x 60 -0.2%, 1080 +0.3%; fp64 Si 64
    0.5469 -> 0.5386 (-1.5%), 135 1.1263 -> 1.1184 (-0.7%). Under the 3% gate, reverted. About 1.1 us per launch
    removed in graph replay; reaching 3% needs ~11 launches. Not tried: the 8 `k_zero_multi` (zeroing before the
    first writer's backward, bound to the arena's lifetime reuse, would have to move into the producing kernels),
    `k_conv_loc` x4 (each layer has its own spline table and the buffer is shared, so one launch cannot serve both
    layers), `k_dvec` (per-edge, the forces kernel sums per node over a different edge order).
  - K chunk 64 alone (`KCD=2`, old 2 x 4 tile, 8 CTAs/SM): fp32 -1.4% Si 64, -1.8% SrTiO3 135, fp64 +2.8% / -0.7%;
    only together with the CTA rule below it pays. CTA targets 1, 2, 3 (fp32 RM 4): within 1.5% of each other from 64
    to 1080 atoms (2 best); fp64 1 and 2 equal, 3 loses 7% at 64 atoms (two waves again).
  - Forcing the kernel above its size limits with the new tile: fp32 3840 atoms (64 x 60) 9.227 -> 9.256 ms (+0.3%),
    fp64 1080 atoms +1.4%: the limits stay (fp64 480 -3%: moved to 512).
  - Programmatic dependent launch (`griddepcontrol`, overlapping a kernel's launch with its predecessor's tail) would
    hide part of the 1.1-1.5 us per launch but needs sm_90; the A100 does not have it. cp.async staging (no register
    round trip, loads of all K chunks issued up front) was not tried: it cannot transpose the backward's W^T tile.
- Not tried: a persistent per-layer kernel with grid-wide sync. After the edge split the conv kernels fill the GPU at
  64-135 atoms, the GEMMs are cuBLAS calls (the gemm-group work) and the remaining small kernels are ~15% of the call,
  so a cooperative layer kernel would mostly save the ~1.5 us per-kernel overhead of ~60 launches (~10%) at the cost
  of reimplementing the GEMMs inside it.

#### Small systems and batching (W4, branch `md-graph`)
- NpT at small sizes (#117 measurements, A100-80, OMAT-0 fp32, SrTiO3 135 atoms, ms per step): NVT 1.45, NpT with
      CRescale 5.96, with `MonteCarloBarostat` 4.4-4.8. CRescale runs without step graphs (a varying cell) and the Monte-
      Carlo barostat syncs every step (`evaluates`). Two ideas: speculative chunks that end at each Monte-Carlo move
      (the moves are every `interval` steps, so the chunks between them need no trial evaluation), and step graphs
      for a varying cell (the cell as a graph input).
Profile before W4 (A100-80, MACE-OMAT-0 medium, NVT Langevin 1 fs, skin 0.5 A, log every 10; ms per MD step / engine
call alone): 64 atoms fp32 1.31 / 0.79, 135 atoms 1.99 / 1.36, 8x60 atoms 2.77 / 2.23, 64x60 atoms 11.3-12.6 / 10.3.
The rest was the per-step host sync serialising ~0.7 ms of Python host work (skin check 0.25 ms, integrator 0.2 ms,
`compute_torch` 0.23 ms) with the GPU, the virial switched on at log steps re-capturing the engine graph (+0.09 ms
per step), and rebuilds (every 18-50 steps, 3-5 ms each). Done: speculative chunks (`TM_MD_SYNC`), virial every step on
CUDA, fixed-cell skin cache, L-BFGS step as a CUDA graph; round 3: ExpCell algebra as CUDA graphs and graphs padded
to bucket shapes (`TM_PY_GRAPH_PAD`) (see CHANGELOG). Open:
- Relaxation rebuilds (W4 round 8, `w4-rebuild`, A100, MACE-OMAT-0 medium, 256 structures): a rebuild's host window was
  4.7 ms at ~2000 atoms and 126 systems with the GPU idle (search 3.8, skin reference 0.6, `prepare_graph` 0.5), and
  the search's 3.8 ms was mostly a Python loop of `np.linalg.det`/`inv` per system. Stacked LAPACK calls and one host
  read in `skin_reference` (`TM_NL_PREP`, same edges bit for bit, same rebuild counts) bring the window to 1.9 ms and
  the run up by 3.5-5.7% with a variable cell (see CHANGELOG). What is left of a rebuild: search 1.2 ms (numpy table
  build, ~20 launches, one sync), skin reference 0.3, `prepare_graph` 0.5 (a sync for the shift width), the eager
  first call of the new list; a refill step costs ~15 ms against 3.5 for a plain step (harvest, `_Batch`, `_merge`
  1.6, rebuild, eager call), 85-95 refills per run: the next lever.
- Tried and not kept (W4 round 8): per-system skin check with per-system rebuilds and list splicing. A shadow
  simulation in the driver (trajectories unchanged; each system keeps its own reference and is rebuilt alone when
  its own bound passes the skin; job 61258403) shows it would ask for rebuilds MORE often, not less: FIRE + ExpCell
  270 of 501 steps against 146 for the batch-wide rule (a rebuild resets every system's reference, so the fastest
  system sets the interval for all of them; per system each one runs out on its own), with 10 of 44 systems (13% of
  the atoms) per event; L-BFGS 162 against 127, 17 of 19 systems (31% of the atoms) per event; total system
  rebuilds fall to 42% (2693 against ~6400) in FIRE. The graph of the whole batch is still prepared at every event,
  and an event's cost was mostly fixed (launches, syncs, `prepare_graph` 0.5 ms), so splicing could only pay if the
  event cost scaled with the rebuilt atoms; it would need an engine-side graph splice and a device-side search
  without host syncs. Not built. The cheap part (host preparation) was the real cost, see above.
- Tried and not kept (W4 round 9, `skin-bound`, A100, MACE-OMAT-0 medium, 256 structures, ExpCell/NoCell, interleaved A/B in one process after a full
  warm-up run, median of 3-4 runs; jobs 61314510, 61316597 on fast nodes): a tighter, rigorous skin bound. (a) Strain term `max(0, 1 - sigma_min(C0^-1 C))`
  instead of the Frobenius `||C0^-1 C - I||_F` (proof: `|d| >= sigma_min |d0| - 2u` for a pair left out of the list; closed-form smallest eigenvalue of
  `M M^T`, ~25 elementwise launches, run as a `_graphed` CUDA graph to cost +5 us per check, rounding margin 1e-7 on the eigenvalue; it also lets any
  expansion pass without a rebuild). (b) `u1 + u2` (the two largest displacements) instead of `2 u1`. Randomised adversarial tests (strained cells, worst
  pair pushed to the maximum, checked by brute force; strain term against LAPACK) passed; patch kept in
  `scratch/2026-11/dev/skin-bound/skin-bound-rejected.patch`. Rebuilds per 500 steps with ExpCell: FIRE 149 -> 129 (a), 122 (a+b); L-BFGS fp32 168 -> 127 / 136, fp64
  126 -> 120 / 113; NoCell unchanged by (a), 120 -> 112 and 145 -> 115 (fp32 L-BFGS) by (b). Throughput: (a) +1.2% FIRE fp32, +1.4% L-BFGS fp32 with ExpCell, 0
  in fp64 and NoCell; (a+b) 0.6-0.8% with ExpCell, +0.8% and +2.8% NoCell FIRE/L-BFGS fp32, 0 in fp64; MD (SrTiO3 135/320/1080 atoms, 600 K, 2 fs, 1000 steps):
  NVT unchanged (the fixed-cell path is untouched, ~135-156 rebuilds per 1000 steps, 150 -> 140 with (b)), NpT 1-4% SLOWER (the strain term per step) with the
  same rebuild counts, because the displacement term, not the strain, sets the interval. Each rebuild costs ~7 ms in all (2.5 ms host with the GPU idle:
  search 1.6, `prepare_graph` 0.4, eager first call 0.5; then ~5 ms more GPU/host overlap-less time on the next step, visible as `since1` steps of 5.5 ms against
  3 ms), so 20-40 fewer rebuilds should give 5-10%, yet only ~1 ms per avoided rebuild showed (trajectories and refill decisions change with timing).
  Not kept (<3%, and slower NpT). Other findings: (1) job node matters: `bear-pg0102u16a` ran this benchmark at 4000-4700 structure steps/s against 7900-8000 on
  `u10a`/`u15a` (FIRE fp32 ExpCell), so A/B numbers from different nodes are not comparable (the sbatch template excludes it now, print `hostname`);
  (2) Python's cyclic GC is not a cost here (disabled, frozen or high thresholds: same throughput, job 61313869), though a per-step `dict`-recording
  profiler hook made it look like 130-300 ms pauses; keep profiling hooks allocation-free; (3) the rebuild window is now 2.5 ms of host time (search 1.6 = numpy
  table build and ~20 launches with one sync, skin reference and `prepare_graph` 0.4, eager call 0.5), nothing cheap is left in it; a device-side bin table
  (no numpy, no sync) and overlapping the search with the previous step's status read would be the next levers.
- #118, second round (CHANGELOG; `bench/baselines/cuda-md-skin-2026-11-16/`): `skin="auto"` (1.0 A for CUDA calls of under
  1024 atoms) and the device graph build from 256 edges make small-cell MD 4-22% faster per step (Si 64 0.600 -> 0.468
  ms, SrTiO3 135 0.932 -> 0.864). Not kept: capturing the CUDA graph on the first call after a rebuild (host time
  -0.19 ms per rebuild, run time unchanged: the direct pass overlaps GPU work, so the "~0.4 ms of 1.8" noted below
  under "Still open" is not there to win). Open: the items of the next entry (those batches are above 1024 atoms and
  unchanged); the 1024-atom limit comes from crystals and hot disordered Si only, a liquid or a molecular system
  was not measured; one short relaxation of 64-320 atoms shows no measurable change either way.
- #118 (partly done, see CHANGELOG): the rebuild window is 1.02-1.17 ms (from 1.73-1.97; FIRE + ExpCell 1.17, L-BFGS
  + NoCell 1.02), relax 2.8-4.6% faster from the first round and 0.8-1.3% from the host bin table (`TM_NL_TABLE`), NPT
  MD 1.7-3.0%, NVT 1.0%. Left of the issue: a window below 1 ms and 3% on fixed-cell NVT. What remains per rebuild
  (A100, 256 structures): the search 0.40-0.46 ms (four native launches, the status read and the GPU time the host waits
  for; the table itself is one `_core.nl_table` call), the skin reference 0.19-0.21 (two clones, one upload, an
  `einsum`), `build_graph`'s own host copy of the cells (it waits for the step's queued GPU work) and Python 0.32,
  `prepare_graph` 0.18-0.19 (two syncs: graph check and host copies of `elem_ptr`/`row_ptr`). Levers: fold the graph
  check into the build's final synchronisation (the build must then be safe on bad indices before the check is read);
  move the skin reference's per-system algebra to the host call that builds the table. A device-side table was not
  needed: the host table costs about 10 us, and building it on the device would need a bound for `total_bins` (which
  sizes `bin_start`) or a read.
- #118 round 2 (17 November; `bench/baselines/cuda-rebuild-r2-2026-11-17/`, the issue is closed with its targets
  not met). Kept: the graph check read with the device build's last copies (`TM_GRAPH_CHECK`) and the skin reference
  as views of the search's table (`TM_SKIN_TABLE`), together 0.1-1.3% faster on the median of nine runs
  (bit-identical; the ranges overlap main's in five of seven cases). Host window 1.00-1.18 ms on main, about
  0.05 ms less now (not below 1 ms for the 256-structure relaxation). What a rebuild costs in wall
  time (CUDA events at every evaluation): relaxation 2.4 (fp32 L-BFGS NoCell) to 7.2 ms (fp64 FIRE ExpCell) per skin
  rebuild, of which the host window is 25-40%; the rest is the engine's first call on the new list (runs directly:
  3.66 ms against 1.46 for a replay, fp32 FIRE, synchronised) and the second (captures the graph: 2.90 ms). MD of 64
  cells: 1.0-1.2 ms per rebuild. **The next lever is that first/second call** (a batch under `TM_GRAPH_MAX` replays
  graphs; round 1's capture on the first call did not pay in MD, where the first call is only 0.4 ms slower; in the
  relaxation it is 2.2-4.3 ms slower, so measure it there: graph update instead of re-capture when only the edge count
  changes, or keeping the plan between lists). Tried and not kept, patch `scratch/2026-11/cuda-r2/r118/all-attempts-r2.patch`
  (job 61978202, A/B in `ab-61978202.jsonl`):
  - The small search in one native call on kept buffers, its fill launched before the edge count is read with a
    capacity bound (`TM_NL_ONECALL`), with or without its four launches as a CUDA graph (`TM_NL_GRAPH`): 0.3-0.5%
    slower in MD (ranges apart) and 0.3-1% in relaxation; the host then waits for the fill instead of working while
    the GPU runs it (search host time 0.46 -> 0.57 ms).
  - A speculative search (avenue 3): for an MD step taken again after a chunk ran out of skin (it always rebuilds),
    launch its search before the step's status read (`TM_MD_PREFETCH`): no change (64 cells NVT 1945 against 1945 ms);
    the GPU runs the search in the same place either way. In relaxation it cannot pay: `ExpCell` needs the new cells
    on the host to build the table (that read is the status sync itself), and with `NoCell` only 10-13% of the steps
    rebuild (53-64 of 501), below the break-even hit rate of about 60% (a wasted search costs ~0.15 ms of GPU and
    launch time, a hit saves at most the ~0.1 ms of one synchronisation and launch latency).
  - An adaptive skin (`TM_SKIN_ADAPT`: "auto" widens 1.0 A by 0.25 A up to 1.5 A when a list lasted under 50 steps):
    1-5% faster with frequent rebuilds (clusters, NPT, crystals at 600 K), 3.5% slower on liquid water (64 molecules,
    0.5 fs), up to 0.5% slower elsewhere, rounding-level results. The skin map shows the best skin is the smallest
    that removes most rebuilds, which depends on temperature and time step as much as on size; no size-only rule is
    faster everywhere.
  - A cluster-pair list (avenue 6) was not built: the search is 0.7-1.4% of a step at 512-5000 atoms.
  - Measured, rule unchanged: "auto" is faster than 0.5 A in every MD run (liquid water, clusters, molecules, NPT,
    fp64), slower in one long fp64 relaxation of 320 atoms (0.6%, 11 -> 5 rebuilds in 445 steps; fp32 0.8% faster).
    The CPU stays at 0.5 A (0.5/0.75/1.0 A within noise at 64-1080 atoms, 16 threads).
- Refill cost (W4 round 8, job 61259224, fp32, per step window between status reads, host ms): plain step 3.5
  (L-BFGS) / 4.1 (FIRE), rebuild step 7.3 / 8.8, refill step 15.7 / 14.7 (merge 1.6, rebuild 2.0 + 0.6, optimiser 2.1);
  so the ~18 ms L-BFGS estimate was right and a refill costs the same for both optimisers; it is FIRE's estimate
  (2.5 ms from `dt_step - 2 (a + b n)`, with `a + b n` ~7 ms at the end of the run against a measured 3.5-4 ms plain
  step) that is far too low. Not fixed: changing the estimate changes when `refill="auto"` refills (a deterministic rule
  is open below), and no measurement showed which refill period pays.
- (done, see CHANGELOG "Reproducible batched relaxation and MD on CUDA": fixed-order per-system sums,
  `turbomace._segsum`.) Left: `refill="auto"` decides from wall-clock step times, so on CUDA (where alone and batched
  agree only to rounding) its batches, and a never-converging structure's end point, can differ between runs. A
  deterministic refill rule (step counts instead of times, or times quantised and fixed per run) would make the default
  reproducible too. The engine and `ExpCell`'s padded 3x3 algebra are deterministic but batch-composition dependent at
  rounding; `segment_reduce`'s 1-D path for groups of ~1M rows also depends on the group's alignment.
- ``_BYTES_PER_ATOM`` (``_memory.py``) does not limit the relaxation benchmark: its budget is ~13.8k atoms on an
  A100-80 (fp32) against ~2.1k atoms per batch from the queue; not recalibrated (round 3).
- (round 7, `md-engine-graph`, see CHANGELOG "Small cells: single steps, rebuilds and static IO") what is left of the
  MD-minus-engine gap, A100, fp32 (engine call -> MD step, ms, job 61248374): Si 64 0.421 -> 0.569 (+35%),
  SrTiO3 135 0.802 -> 0.976 (+22%), 8 x 60 1.679 -> 1.879 (+12%), 1080 3.168 -> 3.466 (+9%); fp64 +25% / +17% / +11% / +8%.
  Wall minus GPU-busy time is 0.06 / 0.05 / 0.04 / 0.02 ms per step (fp32), the rest of the gap is integrator kernels. The rest is ~49 tiny integrator/ring/skin kernels (~95 us of GPU time per step at 64 atoms,
  ~290 us at 1080, of which `segment_reduce` of the centre-of-mass removal is 60 us: a parallel reduction would change
  the summation order, so trajectories), and the rebuild window (1.75 ms of host time per rebuild at 135 atoms, GPU idle:
  search 0.45, skin reference 0.13, `prepare_graph` 0.28, the eager first engine call of the new list 0.58, its graph
  capture 0.32). A fused integrator kernel would have to reproduce `torch.randn`/`segment_reduce` bits, so only hash
  noise is a candidate. Not graphed: stateful components (Nose-Hoover, barostats), constraints, variable cells.
- Tried and not kept (round 7, `md-engine-graph`, A100, same-node interleaved runs):
  the whole step in ONE graph, engine call included (`compute_torch` queued its pipeline inside the step graph's
  capture, no staging, no engine graph; trajectories bit-identical, tests passed): GPU busy time per step -0.02 ms at
  Si 64 and -0.04 at 135 (copies and graph gaps), but the engine's own graph is updated in place after a rebuild
  (`cudaGraphExecUpdate`, ~0.3 ms) while the fused graph must be captured and instantiated again with the integrator
  halves (4.2 ms at 135 atoms), so wall time per step went 1.08 -> 1.48 at 135 atoms and 0.66 -> 0.68 at Si 64 (job
  61241088; rebuilds every 23-50 steps). It pays only for lists that live for hundreds of steps. The static IO that
  gives the engine's own graph the caller's buffers (kept) takes the copies without the recapture.
  `_plan_chunk` safety factor 1.5 -> 1.0 / 1.25 / 2.0 (`TM_MD_PLAN_MARGIN`, trajectories unchanged by construction): Si 64
  0.583 -> 0.576 / 0.574 / 0.573, 135 0.998 -> 0.989 / 0.993 / 1.005, 8 x 60 1.896 -> 1.891 / 1.891 / 1.903 (job 61247656):
  within 1.4%. Hiding the chunk-end sync (launching chunk k + 1 before reading chunk k, undoing both on a failure):
  not built. Wall minus GPU-busy time per step is 0.04-0.06 ms at 64-135 atoms and the rebuild windows alone account
  for it (0.02-0.043 rebuilds per step x 1.75-2 ms), so the ~6 chunk-end bubbles per rebuild interval are below 1%
  of the step; a speculative second chunk would also need the next chunk's length from a predicted skin bound.
- Tried and not kept (W4, job 61199857, 256 relaxations, before -> after): CUDA-graph replay of the relaxation cell
  filter's `expm` and `cell_gradient` and of the FIRE step (host time per step 3.2 -> 1.7 ms for the cell filter,
  0.76 -> 0.51 ms for FIRE, but steps/s FIRE + ExpCell fp32 110.9 -> 112.1, fp64 84.4 -> 86.2, NoCell 153.7 -> 153.2:
  the steps are sync-bound; the cell filter's graphs were kept in round 3 together with padded batch shapes, which
  cut the captures per run from ~115 to ~20, see CHANGELOG). Device graph build for relaxation-sized graphs
  (`TM_DEVICE_GRAPH_EDGES=16384`: preparation 1.47 -> 0.54 ms at 48k edges, relaxation steps/s +3% FIRE, +1.6%
  L-BFGS, job 61197714; within noise, default unchanged).
- Tried and not kept (W4 round 3, job 61204013, padded graphs on, structure steps per second, two repeats each):
  pipelined relaxation steps (``TM_RELAX_PIPE``): the step status (skin bound, live atoms) copied to pinned memory
  behind the queued work, the engine call and optimiser step queued before it is read, undone from references to the
  batch and optimiser state when it asks for a rebuild (optimisers whose ``step`` never writes into its state tensors),
  refills deferred one step, and no speculation when the bound extrapolated from the last two statuses (x1.5) reaches
  the skin. Results were identical (CPU LJ bit for bit in one batch, and to batch-invariance rounding across refills;
  CUDA bit for bit under deterministic algorithms), but ExpCell FIRE fp32 4962/4907 -> 4479/4646, fp64 3077/3836 ->
  3351/3357, L-BFGS fp32 1700/2414 -> 1914/2019, fp64 1931/1900 -> 1523/1522; NoCell +1-3% (FIRE fp32 6057/6161 ->
  6172/6253, L-BFGS fp64 2562/2565 -> 2597/2613). With a variable cell 29% of the statuses ask for a rebuild; the
  forecast catches ~70% (a factor 3 instead of 1.5 changed nothing, 0 doubles the undone steps) and the other 43
  (FIRE) to 80 (L-BFGS) per run waste an engine step; between rebuilds the host already keeps up with the GPU
  (status read waits ~1 ms per step at NoCell), so little was left to hide. The code and its tests are in
  ``scratch/2026-11/dev/relax-pipe/driver.pipelined.py`` and ``test_relax_pipe.tried.py``; revisit after per-system
  rebuilds.
- Round 8 (`small-cells`, jobs 61310372, 61314731; A100, fp32 unless noted): the integrator halves of the step graphs are now two fused
  kernels (`TM_MD_FUSED`, see CHANGELOG: Si 64 -7.1%, SrTiO3 135 -4.2%, 8 x 60 -31%, 1080 0%; fp64 -6.6% / -3.1%). What is left of the
  MD-minus-engine gap (Si 64 0.118 ms, SrTiO3 135 0.145, 8 x 60 0.166, 1080 0.316): the rebuild windows are now the largest part at 64-135
  atoms (0.02 / 0.043 rebuilds per step x 1.75-2 ms of host time with the GPU idle = 35 / 85 us, 7-9%), then chunk-end syncs (0.12-0.25 per
  step; the host waits ~0.27 ms per step in them, so the loop is GPU-bound and host speed-ups do not show) and the three graph launches per
  step (pre graph = `randn` + `k_md_pre`, engine graph, post graph; a few us of switch each; merging post with the next pre saves one, ~1%).
  Next lever (not built): the host is idle during a chunk, so the search of the next list could be queued behind the chunk's last step before
  the status is read (the positions at the chunk end are the ones the rebuild uses, so the list would be the same bits; discard it when the
  chunk fails or no rebuild is due; the search needs one host read of the counts to size the edge arrays, which can wait inside the
  chunk-end sync). The `randn` launch (3 us) could join `k_md_pre` only by reproducing torch's Philox/Box-Muller draw bit for bit.
- Round 9 (`small-md-2`, jobs 61335277, 61336779, 61337753, 61337014, 61340670, 61350565; A100, fp32 unless noted): kept `TM_ZBL_BLOCK`,
  `TM_ENERGY_FUSE` and the chunk safety factor 1.0 up to 256 atoms (`TM_MD_PLAN_SAFETY`; see CHANGELOG). Measurements that change the
  picture of round 8's list:
  - Where an MD step's idle GPU time goes (Si 64, CUPTI, 400 steps, 8 rebuilds, 49 syncs: wall 241 ms, kernels 186, gaps 51 = 0.127 ms per
    step): `Memcpy DtoH -> first engine kernel` (the sync bubble: status read, host launch of the engine graph) 47 x 183 us = 8.6 ms (under the
    profiler, ~100 us without), `k_md_pre -> engine` 3.4 ms, the rebuild windows (torch ops of the search, `prepare_graph`, the eager first call
    and the capture of the second call of a new graph version) ~15 ms = 1.9 ms each. SrTiO3 135: 102 syncs, 11.9 ms of bubbles, 18 rebuilds.
    The step structure itself is cheap: pre graph + engine + post graph is +7.6 us over the engine call alone at Si 64 (+9.8 us at 135), a
    merged post/pre graph +6.1 / +7.4 us (`gaps.py`, event-timed, job 61336779), so merging post with the next pre is worth 1.5-2.4 us (0.3-0.5%): not
    done; `randn` + `k_md_pre` + `k_md_post` are 4.5 + 10.4 + 3 us of kernels, the Philox port could save at most the 4.5 us launch (not built).
  - The end game before a rebuild is a run of single steps (SrTiO3 135: 5.7 syncs per rebuild, 3-4 of them one-step chunks planned at bound
    0.43-0.49 of the 0.5 skin: `seq.py`, job 61335277), each with a sync bubble. Planning with factor 1.0 instead of 1.5 removes some of them
    (syncs per 400 steps 44 -> 33 at Si 64, 87 -> 61 at 135): Si 64 -2.7% / fp64 -2.1%, 135 -0.9% / -0.6%, 8 x 60 0 / -0.1% (job 61340670);
    0.8 is worse (8 x 60 -1.4%, 135 -0.4%: undone steps cost more than the syncs they save). Speculating the last step's evaluation before the
    status read (no bubble when the chunk passes) was costed, not built: a failing step then queues the garbage engine call (0.4-1.5 ms) in
    front of the search, which costs as much as the bubbles save at 135 atoms (the steps that fail are the end-game singles, which cannot be
    predicted); worth it only with a predictor or with the search on a second stream.
  - Tried and not kept: (1) rebuilding directly from the pre half's positions when the failing step is the last of a chunk (no restore, no
    second pre, no second sync; `TM_MD_DIRECT`): Si 64 fp32 +0.05%, fp64 +0.5%, 135 and 8 x 60 0 (job 61340670; the failing step is
    almost always a single step, and the replays are 1-4 per run); (2) the count phase of the fixed-cell neighbour search replayed as a CUDA
    graph from the third search on (`prep["graph"]`; assign, argsort, searchsorted, count, cumsum and the status stack as one graph: `batched_nl`
    host time 0.445 -> 0.246 ms per rebuild, 1 sync as before): MD step Si 64 +0.04%, 135 +0.34%, 8 x 60 +0.28% (job 61337014) because a rebuild
    window is 1.8-2.2 ms of which this is 0.2; (3) the engine's CAdd backward as one kernel (two `k_axpy` -> one): bit-identical, but the NVRTC
    symcon kernels then ran 8-36% slower in the same graph at 1000 atoms fp32 (call 0.402 -> 0.425 ms; job 61350193: forward only 0.397, energy
    backward only 0.402, add backward only 0.425), cause not found (not a rounding or aliasing difference: the bits are the same); reverted.
  - Still open (each 1-2% of a small-cell step): the rest of the rebuild window (capturing a new graph version on its first call instead of
    running it eagerly and capturing the second: ~0.4 ms of 1.8 per rebuild; `prepare_graph` 0.3 ms, `skin_reference` 0.13 ms, `set_ref` 0.15 ms of
    host time on the critical path, all with the GPU idle); the width-1 readout linears going through cuBLAS (`dot_kernel` + `reduce_1Block`,
    `gemv`, two `gemmk1`: ~12 us of 400 at 64 atoms; `k_lin_small` needs vector-width multiplicities); 8 `k_zero_multi` launches (13 us at 64
    atoms: node gradients are zeroed just before their first writer because the arena is reused); `k_zbl_blk` still takes 7 us per call, of which
    the two `pow` per active edge could come from a per-pair table (~1 us, needs the device `pow` bits for the table).
- Tried and not kept (round 8): device copies of the topology arrays of a versioned graph kept across `compute_graph` calls (species, system,
  sender, receiver: 4 of the 6 host-to-device copies per call, 404 instead of 1200 `as_tensor` calls per 200 ASE calls): ASE calculator Si 64 fp32
  0.9363 -> 0.9327 ms per call (-0.4%), `compute_graph` 1.036 -> 1.014 (-2.1%), job 61314731. The call is GPU-bound once launched (the three
  `.cpu()` of the outputs wait ~0.4 ms for the engine per call), so the ~55 us of host copies hides behind the host work that follows; the rest of
  the ~0.45 ms around the engine is ASE/Python (atoms copy 0.1, skin builder 0.13, `_finish`, the `check_geometry` sync). Reverted.
  `compute(atoms)` below 128 atoms (1.63 ms fp32, 1.73 fp64: host neighbour list 0.39, eager engine launch ~0.5 ms of host time for ~110
  kernels, three output syncs, six pageable copies) never replays a graph because every call builds a new version; giving equal lists the same
  version would replay (the engine's graph costs 0.4 ms against ~1.0), but a list that lives two calls would pay the capture and update
  (~0.3 ms) for one replay: not done, no realistic loop calls `compute()` on unchanged lists.
- Conv at 40-135 atoms (not changed, profile only; job 61310372 `raw-small-sto135-fp32.json`): SrTiO3 135 fp32 is 0.765 ms of kernels per call;
  the conv kernels are 313 us (41%: `conv_recv_gh_jit` 117, `conv_fwd_jit` 2 x 51, `conv_recv_jit` 61, `k_conv_gh_sum` 34), `k_lin_small` 17
  launches 165 us, symcon 96 us, ZBL 37 us (two launches of 18.6 us: `k_zbl` is one warp per node with ~100 edges per lane group, so at 135 atoms
  it is 34 blocks of dependent loads (sender, sender species, radii) and double-precision math: 4.9% of the call, 1.7% at Si 64; an edge-parallel
  backward and a forward that evaluates V per edge into a buffer and sums it in the same lane order, bit-identical, would give up to ~3.5% at 135
  atoms: not built), the rest tiny kernels. The edge split, gH buffer and tile retunes of the earlier rounds leave the conv as one
  wave over the SMs; a persistent fused conv could save at most the 4-6 us launch floor of its ~4 launches (< 3%). No variant that could clear the
  3% gate was identified, so the conv is unchanged.

- Round 9 (`e2e-small`, host-array `compute()` and the ASE path; see CHANGELOG): what is left of the gap to the engine call at fp32, OMAT-0 medium: `compute(atoms)` 3.1-3.5x
  at 40-135 atoms (1.9x at 320, 1.4x at 1080), ASE 1.9x at 40-64 atoms (1.2x at 1080). Per call at 135 atoms (1.68 ms, engine 0.71): host setup 0.20 ms (atoms to arrays, `species_of`, the packed copy), search 0.21, `prepare_graph` 0.22 (its first
  sync waits for the fill pass: `k_graph_check` validates species/system/edges on the device and the host reads the result before the build goes on, then a second read of the element and row pointers), eager launch of ~110 kernels 0.36 ms, the engine's GPU time 0.7 and the
  result copy. Ideas not built: (1) skip or defer `k_graph_check` for graphs the search made itself (a trusted `prepare_graph` flag; ~0.05-0.1 ms of host stall behind the fill kernel), (2) a graph replay of the engine for `compute()` of a list the same
  call has seen (the plain call has no state; the ASE calculator already replays), (3) the host neighbour list below 128 atoms is 0.29 ms at Si 64 and 0.8 ms at SrTiO3 135 (`_core.neighbor_list`, ~100 ns per edge) and a small
  model's e2e call is host-bound there, so the GPU list cannot take over before ~56 atoms (OMAT-0 medium) and not at all for small models: a faster host list, or the one-block search with a CPU fallback decided from the engine's measured time, would move the
  threshold; (4) the ASE path spends ~0.25 ms of host time before the launch (`Atoms.copy` 0.08, `reusable` 0.036, staging 0.05, views): a snapshot cheaper than `Atoms.copy` is possible only by replacing `Calculator.calculate`, which ASE's caching reads;
  (5) non-periodic structures take the search's extra host read of the position extent and cannot reuse the host preparation, so molecules and clusters pay ~0.1 ms more than crystals.
- Tried and not kept / not done (round 9): (a) device copies of the topology for the plain `compute_graph` path (new list every call: no reuse); (b) Verlet-skin list reuse inside `compute(atoms)` (a stateless API: the list would have to be built at r_max + skin, ~+27% edges
  and engine time, and consecutive calls on unrelated structures never reuse it; the ASE calculator already reuses: an unchanged and a 1e-3 A rattled structure cost the same, 1.11 and 1.15 ms at 135 atoms fp32); (c) `_CUDA_NL_MIN_ATOMS` 56: at Si 64 OMAT-0 medium
  fp32 1.33 ms against 1.39 (-4%), fp64 1.48 against 1.52, and the bench's `cuda-e2e-64` (synthetic model, 0.28 ms engine) is even, +0.5% (job 61341032): kept at 128 until non-periodic structures are measured on the GPU search; lowering it is a 3-4% gain at 64-127 atoms.
- Round 10 (#104, `cuda-e2e-104`, jobs 61914796, 61915700, 61916169, 61916805, 61921111; see CHANGELOG and `bench/baselines/cuda-host-calls-2026-11-16/`): at 135 atoms fp32 `compute(atoms)` is 1.49 ms and the ASE
  calculator 0.93 ms against an engine call of 0.68 (2.2x and 1.4x; 1.5x was the target of #104 and holds for ASE only). What is left of a `compute` call: host setup 0.15 ms, search 0.24 (its status read waits for the count pass),
  `prepare_graph` 0.19, eager launch of the engine's kernels 0.34-0.41 (the ASE path replays a captured graph: 0.07) and `_finish` 0.04. Of an ASE step: the skin check 0.04 (`reusable`, about 12 numpy calls), staging 0.05, the graph launch 0.07,
  `_finish` 0.04. Ideas not built: (1) a graph replay for `compute()`: the captured launches carry the edge count, so only a repeated identical structure could replay, which no real workload does; (2) the GPU-list threshold of periodic
  cells by expected edges instead of atoms (the lists cross near 7000 edges: SrTiO3 at 90 atoms, Si at about 155); (3) the search's bin table of a non-periodic structure is rebuilt on every call (about 0.2 ms of host preparation that
  periodic cells cache), which is why the host list wins there up to 250 atoms; (4) the extent kernel of the drivers' non-periodic rebuilds (`k_nl_extent`, done here) is one block and stops paying between 3840 and 15360 atoms: a
  multi-block version with a per-block reduction would cover larger batches of molecules; the relaxation and MD benchmarks have periodic cells only, so no driver wall time was measured for it; (5) ASE's own `get_property` adds 0.35 ms
  per step at 135 atoms (its comparison of the atoms and the result copies), outside the calculator.
- Tried and not kept (round 10): (a) the device graph check read at the end of the build for lists the search made itself (`prepare_graph` 0.181 -> 0.174 ms at 135 atoms; a paired difference of 1.4%, which a switch that does nothing
  also showed at 64 atoms, where the device build is not used); (b) `_CUDA_NL_MIN_ATOMS` below 128 for periodic cells: the host list of #311 is faster than when (c) of round 9 was measured (Si 64 host 1.21 ms against GPU 1.34, SrTiO3 90
  atoms even, 135 atoms GPU 1.61 against 1.76).

#### CPU
The CPU work is tracked in the roadmap #281; every child issue of it is closed, and each finished item is recorded in
its own issue and in `CHANGELOG.md`. Measured dead ends are listed in #282 and in the "tried and not kept" entries
below; keep those. Present speeds: `docs/performance.md` ("CPU engine", generated by `bench.report` from
`bench/baselines/icelake-cpu-controlled-2026-11-15/`, #318). What stays here is what is still open and the record of
what was measured.

The conv is 55-80% of the step; spline evaluation about 20%, bound by L2 bandwidth reading ~20 KB of
coefficients per edge.
- Profile of main (#284, job 61593843, `bench/baselines/cpu-profile-2026-11/`; SrTiO3, OMAT-0 medium): conv
  backward 43-62% and forward 20-27% of the call; symcon 5-9%, linear layers 6-18% (largest at 40 atoms,
  16 threads); everything outside the ops (geometry, harmonics, zeroing, dE/dvec, forces, virial) 0.6-3%,
  Python front end 0.02-0.08 ms. Conv split (`TURBOMACE_PROFILE_CONV` build, shares of the conv): backward
  receiver groups 37-46%, fused sender 18-27%, spline evaluation 17-28%, dE/dY scatter 2-4%; forward spline
  25-40%, products the rest. The 40-atom call at 16 threads was bimodal per process on that main (fp64 4.58 or 4.9 ms,
  fp32 2.72 or 2.90 ms, the same code in either mode, job 61598293). Cause (#286): the unaligned arena before #297;
  on main (007aaee) the call has one mode (4.20-4.29 ms fp64, 2.49-2.54 fp32; every fresh process measured). `TM_ALIGN=0` alone brings
  two modes back (fp64 4.22 or 4.36 ms); with `TM_CONV_RECV=0` as well they are 4.57 and 4.97, the old values.
- Thread scaling beyond 16 threads (#285, done, job 61650069,
  `bench/baselines/cpu-thread-scaling-2026-11/thread-scaling.md`; Ice Lake 8360Y, 2 x 36 cores, SrTiO3 1080 to
  98415 atoms, fp64/fp32). Efficiency at 72 threads: 52-67%.
  - Lost core-time at 64-72 threads:
    - memory and cross-socket contention: 30-71% (inferred, no `perf`), mostly in the conv at 10k atoms and
      above; the node ops (linear 2.6x, node_div 6x core-time) scale worst per unit of work;
    - idle threads (passive-wait CPU time): 45-60% at 1080 atoms, 15-25% at 10985;
    - clock drop: 8-15%. A full socket at 24-36 threads is at its 250 W limit and drops to about 2.7 GHz, so 36
      threads as 18 + 18 are 9-18% faster than one socket;
    - placement: 0-3%.
  - Consequences for the follow-up issues:
    - #298: local first touch already equals interleave (pages split 55/45 since #297), so first touch alone is
      expected under 3%. The inferred bound for owner-local placement is 5-10% at 10k atoms and above in fp64,
      and needs a static spatial partition and per-socket tables. Done in #298 (entry below): a NUMA-split conv
      schedule is kept (2-8% at 10k-100k atoms over two sockets), first touch by owner is not.
    - #300: inferred as supported for 1000 atoms on 64-72 threads (18-29% idle thread time, an inferred gain of up to
      10%); #300 then measured it (36-72 threads, job 61661985) and found -1.0 to +0.3% at 1080 and 10985 atoms, so
      the inference did not hold (no-go, entry below).
    - #301: the bound still has to be measured (these supercells are already in cell order).
    - Docs to add: spread runs below 36 threads over both sockets, and never `--membind` a two-socket run to one
      node. Done in #298: "Running across two sockets" in `docs/performance.md`.
- Per-call cost at 3-200 atoms (#286, `bench/baselines/cpu-small-systems-2026-11/small-systems.md`, jobs 61650152 and
  61665029, 16 threads, MACE-OMAT-0 medium): conv 55-61% of a 5-40 atom call and it stops scaling past 4-8 threads at
  5 atoms (1.18 ms at 16 threads, 1.09 at 8, 4.20 at 1); linear layers 20-31% (0.25 ms of a 0.56 ms call at 3 atoms);
  45-54 OpenMP regions, an estimated 3.6-9.7% (empty-region cost 2.8 us; #300 then measured fewer regions: 0-2%, not kept); Python front end of the engine call
  0.02-0.04 ms; `compute()` +0.15-0.7 ms, ASE +0.35-0.75 ms (`check_state` of ASE 0.15-0.2 ms). Next candidates, by
  share: conv threads/grain by node count (up to 8% fp64, 21% fp32 at 5 atoms, already visible with 8 threads),
  #302 linear kernel, #300 regions, #306 symcon, a cheaper ASE `check_state`. Tried and not kept (no code, settings):
  `OMP_WAIT_POLICY=active` and `GOMP_SPINCOUNT` large: within +-1%; `passive` and `GOMP_SPINCOUNT=0`: +4.5% to
  +60%. The bimodal 40-atom call above is the unaligned arena (`TM_ALIGN=0` brings it back: fp64 4.22 or 4.36 ms, fp32
  2.52 or 2.62; both modes vanish on main, 8-12 processes per variant).
- Thread-count determinism of the OpenBLAS linear layers (done, `TM_LIN_FIXED`, CHANGELOG): the tasks are cut as
  for 8 threads at every thread count. Open, other callers of `blas::gemm_rows` and BLAS calls (read, not
  measured): the polar code can depend on the thread count (`polar.cpp` lines 435, 527, 621, 693, 780-781,
  888-889, 1143-1145, 1370-1371 through `gemm_rows`; the fallback in `polar_gemm.cpp`; `tgemm`, whose chunks follow
  `tm_max_threads()`); the exact radial path (`radial_host.hpp`, blocks of a fixed `kRexRows` inside a parallel
  region) and the spline table build (`radial_prepare.cpp`, `exact_rows` per pair inside a parallel loop) are likely
  independent of it.
- Open, follow-up of `TM_ATT_GEMM`: the packed kernel (`linear_kernel.hpp`) is slower in fp64 than OpenBLAS's DGEMM on
  one core for the 128-wide edge-MLP layers, so fp64 calls of the att128 model are 4.9-6.5% slower on one thread
  than with `TM_ATT_GEMM=0` (job 61748050; fp32 and 16 threads are faster). A faster fp64 kernel would remove that
  cost; the same holds for the baseline module, whose fixed OpenBLAS calls cost 5.9-7.2% on one thread and 11-15%
  on 16 threads at 40 atoms (a deterministic kernel fast enough there would replace them).

- blocking several edges per node in the conv forward was tried (#23 residual, `TM_FWD_EB`, 2-4 edges): 2-3%
  slower at 16 threads (the gain seen at one thread does not survive); the sender pass is now fused into the
  receiver pass through reverse edges (`TM_CONV_FUSE`, 3-4% faster);
- cheaper spline evaluation (fewer bytes per column): done for fp64 (#294, `TM_SPLINE_PACK`, CHANGELOG): rows of
  [double A, B; float C, D], 24 bytes per column, fp64 calls 6.1-7.0% faster (job 61730929). Bound job 61719562:
  B, C and D all in float would give 7.7-8.7%. Tried and not kept: float B (20 bytes per column). Its rounding,
  6e-8 of dR/dr at every knot, pushed MACE-OMAT-0 medium's stored-table error to 1.04e-7 > `spline_tol` 1e-7, and
  a rounding-aware search blew tables at tol 1e-8 past the memory budget (job 61730655). Bound-hack patch:
  `scratch/2026-11/cpu-wave1/cpu-294-spline-bytes/bound-hack-294.patch`. Open: the knot-storage variant (#294 item
  3, [knot][value, slope] per column) for many-element models whose tables exceed L3; fp32 (16 bytes per column
  already; C, D in half precision not tried). Open: the build holds the double and the packed table at once, so the
  first call's peak RSS is higher (MACE-OMAT-0 medium 1080 atoms: 1041 -> 1294 MB, RSS after the call 1041 -> 946
  MB, job 61737001); packing segment by segment during the fill would remove that.
- a cache of the radial weights does not pay at one thread;
- software prefetch of the next edge's spline row and node rows in the conv loops was tried (#23 residual,
  `TM_CONV_PF`): 5-8% slower at 16 threads (spline-row-only not measured); the conv node-loop chunk is now
  N / (16 threads) clamped to 1-4 nodes (`TM_CONV_CHUNK`, was 16, then 4; 1-4 is 16-27% faster at 40 atoms on 8-16
  threads; a fixed 1 was 1-3.5% slower on a 10k-atom water box, hence the clamp);
- Verlet-skin reuse for the plain `compute(atoms)` path (ASE and torch-sim already reuse skin lists).
- symcon kernels themselves (5-7% of the call at one thread); the small-N schedule is done (`TM_SYMCON_TASKS`,
  CHANGELOG), and so is the chunk-major coefficient table of the walk (#305, `TM_SYMCON_TABLE`, job 61594902:
  correlation 4 fp64 -6 to -8% per call, OMAT-0 per call within noise, symcon forward -2 to -11%), and so are
  #306's register accumulators and per-precision chunk width (`TM_SYMCON_REGACC`, `TM_SYMCON_CHUNK`, job
  61650008 and 61656326: correlation 4 -1 to -4.5% per call, OMAT-0 0 to -1.6%, under 3% and within the noise in
  the second job). Measured there and not kept: 8 and 64
  channels (fp32 8: +21 to +28% per call on correlation 4; fp64 64: +3 to +16%, its backward 1.5-1.7x slower).
  Open: the backward walk still accumulates dE/dX in memory (16 input components for max_ell 3, too many for
  registers) and is now the larger half of the symcon (fp32 2x the forward); the widths were timed only in the
  `v4` build (Ice Lake), not in `v3` or on AMD. ZBL now sizes its grain from the node count (#307, below).
- Node-operation clean-ups (#307, done, no switches, bit-identical, `tests/backends/cpu/test_cpu_node_ops.py`; jobs
  61650761 (base against candidate, bitwise), 61651625 (timing, per-op profiles, one run each)): unfused `GateOp`
  backward in contiguous rows with first-writer store (320 atoms fp64 1 thread 7.8 -> 4.0 ms), per-op scratch for
  `GateOp` and `NlGateOp`, ZBL keeps dV/dr from the forward, one-pass `EnergyOp`, cached first-conv index. Tried and
  not done: parallel `EnergyOp` (under 0.4% of a call, #299); the energy sum over systems in `compute_impl` cannot be
  parallel without changing the summation order, and the per-atom scatter is a copy; `NodeInputOp` lives in
  `edge_mlp.cpp` (#308). Not measured: a fused per-row readout (overlaps the linear layers, #302); `nl_gate` was
  not timed (no model of the timing set runs it), only tested bit-identical.
- Conv backward (`cpu-opt-conv-recv`, job 61324156, timing-only ablation at SrTiO3 1080 atoms, one thread, fp32 /
  fp64 share of the call): receiver groups 25 / 25%, fused sender 21 / 22%, spline evaluation in the backward
  12 / 10% (forward 9 / 11%), dE/dY scatter 2 / 4%. Per atom the 40-atom call (everything in L2) costs only
  ~6% less than the 1080-atom call, so the kernels are bound by instruction overhead of the short per-group
  channel loops (C = 128: 8-16 iterations), not by memory. Kept: explicit-SIMD sender groups and one horizontal
  sum per receiver pair (`TM_CONV_SIMD`; it clears 3% only in fp64, 3-4% per call at 320-1080 atoms; fp32 gains
  1-2%; 8 threads fp64 -4 to -5% in the combined tree; 4 threads not timed). Tried and not kept (same job): instruction-outer receiver and forward
  loops (per node, each instruction over all the node's edges, only its weight columns evaluated;
  `TM_CONV_IO` in the exploration build): 1080 atoms fp32 t1 +0-4%, t16 +1-3%, fp64 0 to +1.5%.
- Conv receiver kernel (#287, done: `recv_block`, `TM_CONV_RECV`, CHANGELOG): an instruction's pairs grouped by
  the side with fewer components, blocks of up to 10 pairs in one channel loop with dE/dweights in a register,
  each row loaded once, no dE/dweights zero fill when the instructions cover every column. Exclusive Ice Lake
  node, MACE-OMAT-0 medium SrTiO3, three interleaved rounds against main (job 61595507): 320-1080 atoms fp32 -8.7
  to -9.7%, fp64 -10.8 to -13.5% (1 and 16 threads); 40 atoms -8 to -11%; the conv backward itself -16 to -22%.
  Not measured on an exclusive node: the parts on their own. On a shared node (job 61595218, 320 atoms, three
  interleaved rounds whose medians spread by up to 11%, so indicative only) the single loads were worth 3-4% of
  the call and the choice of hub side 2% or more; blocks of several hubs instead of one, and the store without
  the zero fill, were within the noise. Open here: one transposed reduction for all accumulators of a block instead
  of a horizontal sum per pair (about 550 instructions per edge of MACE-OMAT-0 medium), blocks of more than 10
  pairs in the `v4` build (32 registers), and 16-byte vectors in the baseline x86-64 build, where every 32-byte
  accumulator is two SSE registers and the loops spill (it would change that build's results at rounding level).
- Packed-weight linear kernel (#302, done: `linear_kernel.hpp`, `TM_LIN_KERNEL`, CHANGELOG): same bits at any thread
  count, rounding-level against OpenBLAS; job 61649770: -8.5 to -9.4% per call at 40 atoms and 16 threads, -2.3 to
  -3.1% at 320-1080, -1.3 to -2.1% at one thread. Default per ISA module (group gates, job 61664240, kernel against
  `TM_LIN_KERNEL=0` in the same build, Ice Lake 8360Y): `base` OpenBLAS (the kernel was 9-34% slower per call and,
  without FMA, less accurate: fp32 `agnesi_zbl` stress against mace-torch 3.9e-7 -> 1.05e-6, limit 1e-6); `v3`
  kernel (16 threads 0 to -20% per call; one thread +0.9 to +2.9% slower at 320-1080 atoms, -2 to -4% at 40, where
  OpenBLAS uses AVX-512 on this CPU whatever the module). Open here: the `v3` default on an AVX2-only CPU (not
  measured; OpenBLAS has no AVX-512 there); FMA-free accuracy of the base kernel (e.g. two partial sums or a wider
  accumulator) if the base module should use it; ARM/Apple builds (OpenBLAS/Accelerate by default, kernel not
  measured). A size-based fallback to BLAS would make the bits depend on the chunking, so none was added. Not tried:
  other tile shapes in the `v4` build, packing the A rows of large blocks. Not timed: 135 atoms, 4 and 8 threads.
- One GEMM per written block of a linear layer (#303, no-go, nothing built beyond a diagnostic). Count (job
  61719617, shared Ice Lake node, 16 cores): in MACE-OMAT-0 medium, MACE-MPA-0 medium and MACE-OFF23 medium the only
  linear with blocks of more than one path is `msg1`, the linear after the second interaction's convolution (10
  input blocks of 128 channels to 128x0e+128x1o+128x2e+128x3o: 2, 3, 3 and 2 paths per output block in the forward
  pass; its backward, and every other linear in both passes, writes each block from one path). MACE-OFF23 small has
  none. With a per-task timer (patch below, `TM_LIN_BLKPROF=1`), those blocks carry 19-29% of the linear time and
  an estimated 1.2-3.5% of a call at 320-1080 atoms (SrTiO3; 375-1029 atoms of water for MACE-OFF23 medium), fp32
  and fp64, 1 and 16 threads, in both the default (`v4`) and the `base` module; at 40-81 atoms 1.4-2.6% on one
  thread and 2.8-6.6% on 16 (MPA-0 fp64 excluded, see below; the 16-thread shares are task thread time times the
  linear share, an estimate). In the
  `v3` and `v4` modules there is nothing to gain: the #302 kernel already runs every path into a block as one
  multiplication over the stacked weights (one accumulator, no copy). Only the OpenBLAS path (`base`, or
  `TM_LIN_KERNEL=0`) still runs one GEMM per path, and fusing it there could save only the extra passes over the
  output and the extra calls of the second and third path, a fraction of the 1.2-4.7% of a `base` call those blocks
  carry (1.2-2.3% from 320 atoms); with a copied
  input, a rounding-level change, so it falls under the 3% bar. Patch of the diagnostic:
  `scratch/2026-11/cpu-wave1/cpu-303-linear-block/blkprof-303.patch`, scripts `count303.py`, `count303.sbatch` there.
  Found on the way: MACE-MPA-0 medium in fp64 spends 10-12x longer than MACE-OMAT-0 in the forward pass of `msg1`
  because of subnormal weights; followed up as `TM_FLUSH_SUBNORMAL` (next entry).
- Subnormal model weights (`TM_FLUSH_SUBNORMAL`, CHANGELOG, follow-up of #303): the CPU engine sets weights that are
  subnormal in its precision to zero when it loads a model. Default on (maintainer's decision, 14 Nov 2026: the
  results of every model and setting measured were bit-identical); `TM_FLUSH_SUBNORMAL=0` keeps the stored values and
  warns. MACE-MPA-0 medium fp64: -17.5 to -19.9% per call, bit-identical results (job 61738960, 61737988). Not done: a flush in the
  exporter (new `.tmace` files would carry no subnormals for any backend), and the CUDA, HIP and Metal engines (GPU
  arithmetic flushes or handles subnormals differently; not measured).
- BLAS threads and a per-model thread count (#314, done: `blas.cpp` `ThreadScope`, `TM_BLAS_SCOPE`, `num_threads`,
  CHANGELOG). Remaining BLAS calls on a default call (`v4`/`v3`, splines): none per call; the spline table build on
  the first call (5.9 s at one thread, 0.45 s at 16, MACE-OMAT-0 medium, 40 atoms; the GEMM part of it not separated).
  `TM_LIN_KERNEL=0` (what the `base` build and other architectures run): linear layers 9-10% of a call at one thread,
  13-16% at 16 (320-1080 atoms). `radial="exact"`: the radial op (GEMMs and activations) 56-64%. Polar `polar_gemm.cpp`
  and attention `edge_mlp` GEMMs: not profiled (no such model in the timing set). Open: OpenBLAS pthreads builds
  (process-wide set and restore per call) and AOCL-BLAS (only `AOCL-BLAS/5.1-GCC-14.3.0` on BlueBEAR, another
  toolchain) not run; Accelerate read from the code only; with BLIS 1.0, `test_cpu_linear_tasks.py` fails or times
  out, also with `TM_BLAS_SCOPE=0` (jobs 61720395, 61730756; not investigated); the thread-count check found no extra
  threads even without control (MKL Intel layer included), so it shows no failure the scope fixes; the neighbour
  search and host dispersion do not follow a model's `num_threads`.
- Conv forward kernel (#288, done: `fwd_block`, `TM_CONV_FWD`, CHANGELOG): blocks of up to 10 pairs with the
  channel vector outermost, weighted inputs h * w in registers (no scratch row), bit-identical to the previous
  loops (native kernel test job 61646573; whole models under default / base / v3, fp32 / fp64, 1 / 4 threads, job
  61649725). Exclusive Ice Lake node, MACE-OMAT-0 medium SrTiO3, three interleaved rounds (job 61649726): per call
  -2.9 to -4.8% against main at 320-1080 atoms (fp32 16 threads -2.9 / -3.2%, the rest -3.6 to -4.8%), 3.6-4.9%
  faster than `TM_CONV_FWD=0` in the same build; conv forward 11-17% less, backward unchanged. Open: the spline
  evaluation is now a larger share of the forward (not split in this job; a `TURBOMACE_PROFILE_CONV` build would
  tell), and blocks of more than 10 pairs or 512-bit vectors in the `v4` build were not tried.
- Edge-tiled conv forward kernel (#316, **done in the engine**: `TM_CONV_TILE`, `forward_tiled` / `tile_instr` in
  `conv_host.hpp`, CHANGELOG). Bit-identical to `fwd_block` (`test_cpu_conv_tile_bit_identical`, every ISA build,
  both precisions, 1/4/16 threads, periodic and halo lists). Per call against main (job 61814599, exclusive Ice
  Lake): v4 fp32 -8.5 to -11.3%, fp64 -5.0 to -7.1% (40-10985 atoms, 1 and 16 threads); 36 threads -4.5 to -8.3%; v3
  -3.5 to -7.0%; base fp32 -3.8 to -4.1%, base fp64 +6.0 to +6.8% (so off by default there). Conv forward 1.3x (fp64)
  and 1.6x (fp32), close to the prototype's 1.37x and 1.60x. Open: (a) base fp64: the fallback conversion of the
  packed rows' floats (`__builtin_convertvector`; SSE2 has `_mm_cvtps_pd`, not tried) may be what makes it slower;
  (b) `TM_CONV_TILE=2` (one term at a time, rounding-level) is 0.1-1.4% faster per call, under the bar, left opt-in for
  the maintainer; (c) `max_ell` 4 models (l = 4 output blocks, 9 components) and channel counts that are not two whole
  vectors keep the per-edge kernel: kernels for D = 9 and a tail chunk were not written; (d) blocked exact radial rows
  are copied into the tile's scratch (a block pointer dies at a block change); cutting tiles at block ends would save
  the copy (exact radial gains only 0.5-1.0% in fp64); (e) the backward pass (design in the archive README) is the
  larger part of the conv. Tried and not kept: `__builtin_convertvector` for the packed rows' C and D in v3/v4 (17%
  slower per call in v3 fp64, jobs 61810971, 61812179; replaced by `_mm256_cvtps_pd`, no patch needed: the change is
  one line in `tile_f2d`).
  The prototype outside the engine (`archive/cpu-conv-tiles/`, README there): a stand-alone
  benchmark of MACE-OMAT-0 medium's second conv layer on the
  real 1080-atom SrTiO3 edge list with its spline rows: the present per-edge kernel (copied from main c6f5b6b)
  against kernels that keep an instruction's accumulator rows in registers across a tile of 4-16 edges of the
  node and evaluate the spline cubic in the kernel (no weight scratch). Exclusive Ice Lake 8360Y node, one socket
  pinned, three processes of 15 passes per kernel (job 61730766), ms per pass, present -> tiles of 8 / 16 edges:
  fp64 16 threads 13.73 -> 9.63 / 9.55 (1.42x / 1.44x), 1 thread 216.4 -> 141.3 / 142.2 (1.53x / 1.52x); fp32 16
  threads 7.41 -> 4.39 / 4.31 (1.69x / 1.72x), 1 thread 114.4 -> 67.4 / 66.0 (1.70x / 1.73x). With the present
  summation order the tiled kernel is bit-identical to `fwd_block` on every output (fp64 and fp32, `v4` and `v3`
  flags) at 1.37x / 1.38x (fp64) and 1.60x / 1.62x (fp32) on 16 threads. The parts: fusion without tiling 1.06x
  (fp64) and 0.98x (fp32), tiling with the weights through scratch 1.15x and 1.39x; tiles of 32 edges 1.28x in
  fp64 (their spline rows no longer fit in L2); one channel vector per chunk 1.27x; software prefetch of the next
  tile's rows 4-8% slower. Headroom measured there: the stand-alone present kernel takes 94-97% of the engine's
  layer-2 conv forward (14.59 ms fp64, 7.92 ms fp32 at 16 threads in the same job), about 8480 cycles per edge in
  fp64 against 2608 for its floating-point operations alone (clock estimated), and still 76% of its time with
  every edge on one cached spline row: the 40 KB of accumulator rows per node do not stay in L1 beside the
  weights. Where the gain shrinks: 36 threads on the socket 1.25-1.30x in fp64 (1.42-1.49x in fp32); `v3` flags
  1.34-1.37x and 1.57x; spline rows drawn from the whole 464 MB table (from memory instead of L3) 1.22x in fp64
  and 1.27x in fp32 with tiles of 8, 1.08-1.12x with tiles of 16. Not measured: anything in the engine, the first
  conv layer, other channel counts, a disordered structure, 10985 atoms. Backward: the mirrored kernel for the
  fused sender part is 1.16-1.29x at 16 threads as a pass of its own (1.9x with cached data: it is bound by
  reading 40 KB of the sender's dE/dout rows per edge); the receiver part has per-edge outputs and was only
  designed (fusion per edge, or the node's dE/dout rows in registers with the pair accumulators in L1), with an
  inferred 1.1-1.25x for the conv backward; it should be prototyped in the same benchmark before engine work.
- Reverse edge's T by parity in the fused sender pass, and one reverse-edge map per engine verified once per call
  instead of per conv op (#289, done: `TM_CONV_REVT`, CHANGELOG; kept by the maintainer although under the 3% bar,
  as it is bit-identical). The engine's Y is a sum of degree-l
  monomials of the unit vector, which is exactly negated on the reverse edge, so the reverse edge's T is 0 - T for
  odd l and T for even l: no second `pair_T` and no gather of the reverse edge's Y row. Outputs were byte-identical
  to the old path (energy, node energies, forces, virial; `TM_ISA` default/base/v3, fp32 and fp64, 1, 4 and 16
  threads, symmetric, asymmetric and moved-atom calls on one engine; jobs 61649241, 61651027). A zero sum can
  differ in sign under FMA contraction (seen at l = 5 in a native check), which cannot change a result. Exclusive
  Ice Lake node, MACE-OMAT-0 medium SrTiO3, 3 interleaved rounds against main (job 61649278): fp32 -2.0 to -3.0%
  at 320-1080 atoms (1 and 16 threads), fp64 -0.7 to -1.7%, 40 atoms -0.4 to -2.4%; conv backward -2.4 to -5.4%;
  the old path (`TM_CONV_REVT=0`) timed as main.
- Fused sender pass on domain halos and other asymmetric lists (#293, done: `TM_CONV_FUSE_PART`, CHANGELOG): a
  partial reverse-edge map (mutual, unique pairs), paired edges fused, a residual sender pass over the unpaired
  edges. Bit-identical to the old fused pass on symmetric lists, rounding-level against the two passes on the
  others. MACE-OMAT-0 medium, SrTiO3, exclusive Ice Lake nodes (jobs 61719933, 61730832, 61732283): halo graph
  (periodic images as explicit ghosts) -3.3 to -7.9% per call at 320-10985 atoms, fp32 and fp64, 1 and 16 threads;
  LAMMPS on the CPU -4.9 to -6.8% per step on 2 ranks x 8 threads (1080 and 10985 atoms; 1 x 16: -5.5 to -7.4%,
  4 x 4: -3.0 to -5.6%), default against `TM_CONV_FUSE_PART=0` in one library. Open:
  - The fused pass with weights stored per edge (attention blocks; the exact radial MLP is fused already): the
    reverse edge's weights are a row of the same edge value, so no second evaluation is needed. Not tried.
  - The per-call check of a kept map is O(in-degree) per unpaired edge whose sender receives edges (none in a
    halo). A list made of such edges only (not a case any front end produces) pays that scan on every call; not
    timed.
  - Found while testing, not caused by this change: on main (c6f5b6b) the attention variant's forces and virial
    depend on the thread count in the last bits (fp64, relative 1e-17 to 1e-16, 1 / 4 / 16 threads, job 61720171;
    also seen in fp32 with the `base` module), with and without a halo. The other variants do not.
- Tried and not kept (#293): the fused pass for radial weights that depend on the direction (NonLinear blocks,
  `direction_symmetric() == false`): the receiver pass evaluated the reverse edge's weights as well (trial switch
  `TM_CONV_FUSE_PAIR`), so only the sender pass's loop and T sums were saved. Rounding-level against the two passes
  (tested as the symmetric case). On MACE-OMAT-0 medium with the second evaluation forced (`TM_CONV_FUSE_PAIR=2`,
  job 61719933) it looked worth 4.5-7% of a call against the two passes, but there the second evaluation reads the
  spline rows the first one has just read. On a model with real pair-dependent tables (synthetic NonLinear blocks,
  128 channels, l up to 3, cutoff 6 A, O/Ti/Sr; SrTiO3 320 and 1080 atoms; job 61730832) the gain against
  `TM_CONV_FUSE_PAIR=0` in the same build was 0.8-2.7% in fp32 on the periodic graph and within +-1.0% in fp64
  and on the halo graph: under the 3% bar. The second, cold table read costs what the sender pass costs.
  Patch: `scratch/2026-11/cpu-wave1/cpu-293-fuse-halo/fuse-pair-293.patch`.
- Tried and not kept (#293): rows without edges (a halo's ghost rows) skipping the scratch accumulators in the conv
  node loops (zero fill of the output row in the forward; nothing, or a zero fill for a first writer, in the fused
  backward; trial switch `TM_CONV_SKIP_EMPTY`). Bit-identical in the tested cases (job 61720171). Halo graph with
  842-1682 ghost rows for 320-1080 owned atoms (job 61719933), per call against `TM_CONV_SKIP_EMPTY=0`: -0.7% in fp32
  on one thread (320 and 1080 atoms, ranges not overlapping), -0.4 to +0.3% in the other six cases (ranges
  overlapping; fp64 1080 atoms on 16 threads was the slower one), and the convolution's times in the one-run
  profiles within 2% either way. Left out as within the noise overall; as it is bit-identical, the maintainer may
  prefer to keep it (#289 rule). The conv loops keep running over all `g.N` rows. Patch (it
  also holds the `TM_CONV_FUSE_PAIR=2` trial of that job):
  `scratch/2026-11/cpu-wave1/cpu-293-fuse-halo/skip-empty-rows-293.patch`.
- Conv channel counts and higher l (#292, done: `TM_CONV_CC`, `TM_CONV_SENDN`, CHANGELOG). Measured gap of the
  run-time channel count against a compile-time one (exclusive Ice Lake node, SrTiO3 320-1080 atoms, fp32/fp64,
  1/16 threads, jobs 61719957 and 61730763): 16 channels 3.4-6.2% of a call, 96 0.1-2.7%, 128 0.3-2.0%, 192
  0.5-1.5%, l = 2 hidden at 128 channels 1.0-2.6%. The receiver and forward kernels already run any count in whole
  vectors with a scalar tail, so only the sender kernels and row offsets differ; compile-time counts were added for
  16, 96 and 192 (bit-identical). Tried and not kept: the sender kernels with a run-time count unrolled two vectors
  at a time for every model (bit-identical; recovered half of the 16-channel gap in fp32, none in fp64, ~1% slower
  than the constant at 128 channels; patch
  `scratch/2026-11/cpu-wave1/cpu-292-channel-paths/chunked-sender-experiment-61730762.patch`). Open: MACE-OMAT-0
  medium fp64 one thread timed +0.8 / +1.0% against main at 320 / 1080 atoms (job 61737192; job 61719957 showed +0.8% too)
  although its conv path is unchanged (code layout?); counts that are not a multiple of 8 (fp32) or 4
  (fp64) were not timed; whether the CUDA host path checks mixed multiplicities was not looked at.
- Tried and not kept (#290): dE/dr of an edge straight from its spline rows in the conv receiver pass, without
  the dweights/dr array (`RadialOp::spline_dr`: each column's derivative formed from the table row and
  accumulated at once, in the lane order of `dot8`; switch `TM_SPLINE_DR=0` in the trial build). Bit-identical
  to the old path (tested: fp64 and fp32, default, `base` and `v3` modules, 1 and 4 threads, fused and separate
  sender pass, both table grids, attention and exact radial cases; job 61649245). Exclusive Ice Lake node, MACE-
  OMAT-0 medium SrTiO3, three interleaved rounds against main (job 61649654), change of the call: fp32 320 / 1080
  atoms t1 +0.4 / +0.2%, t16 -0.1 / +0.1%; fp64 t1 +0.5 / +0.7%, t16 +1.3 / +1.4% (ranges overlap except fp64
  t16, where the new path is slower); the old path in the same build (`ALT_ENV`) was 0.5-0.6% slower in fp32 and
  0.2-0.6% faster in fp64; conv backward in the one-run profiles within 1-2% either way. Removing the 8-16 KB
  write and re-read per edge saves nothing measurable (not profiled further; presumably the array stays in L1, and
  re-reading the B, C, D planes after the receiver kernels costs as much). Patch: `scratch/2026-11/cpu-wave1/cpu-290-spline-grad/spline_dr.patch`.
- Conv reads materialised weights in place (#291, done: `TM_CONV_INPLACE`, CHANGELOG): the attention edge-MLP
  output and the exact radial weights (`RadialFn::materialised_rows`) are read where they are stored, no per-edge
  copy or zero-filled d/dr row. Bit-identical (jobs 61719597, 61719842). Exclusive Ice Lake node (job 61719842):
  attention model -1.2 to -3.0% per call, OMAT-0 `radial="exact"` fp64 -4.2 / -4.3% at 1 thread and about -0.5%
  at 16; splines unchanged. Open: fp32 `radial="exact"` timings are bimodal per process in the exact radial op's
  forward (233-303 ms at 320 atoms, one thread; not caused by this change, not investigated); the other consumers
  of the exact weights (`edge_sum`, `RadialOp::eval_exact`) still copy per edge; 40, 135 and 10985 atoms not timed.
- CPU exact radial: last layer per block of edges (#296, done: `TM_REX_BLOCK`, `TM_REX_KERNEL`, `TM_REX_ROWS`,
  CHANGELOG): no `[E, n_out]` weight arrays and no per-edge fallback; exact against spline 1.67-2.00x instead of
  2.43-2.79x on MACE-OMAT-0 medium (320-10985 atoms), peak memory 5-7x lower at 10985 atoms, rounding level (job
  61737196); the fp32 bimodality of the old path is gone with it. Open: 40 and 135 atoms not timed; the exact path is
  still about 2x the spline path, now mostly in the conv (its forward and backward read the last layer through the
  thread's block: conv backward 1057 ms against 589 ms with splines at 1080 atoms fp64, one thread) and in the
  last-layer GEMMs it now contains; `edge_sum` still copies a row per edge from the block. The cost text of the
  over-budget notice (`kExactCostCpu`, text only, it steers nothing) and the `default_spline_budget` docstring in
  `model.py` now say 1.8-2.3x (#318 and #372, from the Ice Lake controlled set of main 30d33575; 1.6x before #296).
- Tried and not kept (#301, bound only, no engine change): a space-filling-curve node order within each species.
  `build_graph_host` keeps the input order inside a species, so permuting the input atoms sets the node order.
  Exclusive Ice Lake node (8360Y), socket 0 pinned, MACE-OMAT-0 medium, graph mode, E + F + virial, cubic SrTiO3
  rattled 0.02 A, three interleaved rounds with the order of the orders rotated, a fresh process per run (job
  61719593). Orders: shuffled (random permutation), block (a 3x3x3 cell of 135 atoms shuffled and then repeated:
  a realistic supercell built from an unordered cell), natural (`unit * (n, n, n)`) and Morton (Z-order key of the
  wrapped fractional coordinates, 10 bits per axis). Median of the round medians, ms per call:

  | atoms | prec | thr | shuffled | block | natural | Morton | Morton vs natural | shuffled vs Morton |
  |---:|---|---:|---:|---:|---:|---:|---:|---:|
  | 10985 | fp32 | 1 | 7633 | 6462 | 6306 | 6361 | +0.9% | +20.0% |
  | 10985 | fp32 | 16 | 520.9 | 426.7 | 414.4 | 418.2 | +0.9% | +24.6% |
  | 10985 | fp64 | 1 | 12942 | 11319 | 11271 | 11234 | -0.3% | +15.2% |
  | 10985 | fp64 | 16 | 902.3 | 759.4 | 752.5 | 747.3 | -0.7% | +20.7% |
  | 98415 | fp32 | 1 | 73311 | 58765 | 57398 | 57662 | +0.5% | +27.1% |
  | 98415 | fp32 | 16 | 5056 | 3848 | 3756 | 3740 | -0.4% | +35.2% |
  | 98415 | fp64 | 1 | 122038 | 101994 | 103997 | 101407 | -2.5% | +20.3% |
  | 98415 | fp64 | 16 | 8488 | 6785 | 6885 | 6684 | -2.9% | +27.0% |

  The curve order is not 3% faster than the supercell's natural order in any case (best -2.9%, fp64 98415 atoms
  16 threads), so no curve key was added to the node sort. The block order sits within -1.9% to +3.0% of
  natural. Shuffled input is 15-35% slower than curve order. Almost all of that is in the conv backward (10985
  atoms: +24 to +42% against natural), with +3 to +5% in the conv forward; the node ops do not change. A caller
  whose atoms arrive unordered (for example after a shuffle or a merge of fragments) would gain that much from
  sorting them along a curve before the call, but only that case gains. The maintainer chose to document this
  instead of sorting in the engine: see "Order of the atoms in the input" in `docs/performance.md`, which has a
  tested Morton recipe. Energies of the four orders agree to
  rounding: fp64 relative 1e-15 and max |dF| 1e-14 eV/A; fp32 relative 1e-9 and max |dF| 6e-6 eV/A.
  Scripts and tables: `scratch/2026-11/cpu-wave1/cpu-301-node-order/` (`node_order_bench.py`, `bound.sbatch`,
  `analyse.py`, `bound-61719593-tables.md`; there is no engine patch, since the bound needed none).
- NUMA placement over two sockets (#298, `bench/baselines/cpu-numa-2026-11/numa.md`; exclusive node with 2 x
  Ice Lake 8360Y, MACE-OMAT-0 medium, SrTiO3 1080-98415 atoms, fp64/fp32, 64-72 threads). Kept: the NUMA-split conv
  schedule (`TM_CONV_NUMA`, CHANGELOG): 2.4-2.7% at 10985 atoms and 6.1-8.2% at 98415 in fp64, 1.4-3.9% in fp32,
  bit-identical, one socket unchanged (job 61822804). Quick test first (job 61810041): local first touch = interleave
  (within 1%); `--membind=0` +8 to +23%; two processes, one per socket with local memory, 10-17% more throughput than
  one process over both sockets, and 3.4-7.2% more than the same two processes on interleaved memory. Pages under the
  default: arena and spline tables 50/50 over the nodes, graph and edge geometry (0.8 GB at 98415 atoms) all on node 0.
  Tried and not kept (patch of the three prototypes and the throwaway page-placement dump `TM_NUMA_MAP`:
  `scratch/2026-11/cpu-wave1/cpu-298-numa-first-touch/proto-all-split-ft-maphack.patch`):
  - a static schedule of the conv node loops (each thread one contiguous block, so each socket owns half of the
    rows; `TM_CONV_SCHED=static` in the prototype, job 61811055): 19-31% slower at 10985 and 98415 atoms, on one
    socket at 16 and 36 threads as much as on two (conv backward +34-54%). The dynamic schedule's shared sweep over
    the atoms is worth more than row ownership; interleaved and local memory were equal under it too.
  - first touch of the arena by the threads of the node that owns each row share (`TM_NUMA_FT=1` in
    `Engine::plan`, buffers largest first, on top of the split schedule; jobs 61813731, 61815368): it raised the
    bytes of each buffer's row share on the owner's node from 63-69% to 81-85% (the rest are pages shared by buffers
    that reuse the same arena range) and changed the call by -0.8% to +1.8% against the split schedule alone
    (no gain; interleaved memory was as fast). The graph and edge geometry stayed on node 0.
  - running the loop body as a lambda so that one node and `TM_CONV_NUMA=0` call the old `omp for` (job 61821462):
    0.7-1.7% slower on one socket, also at one thread; the kept version hands out chunk numbers with
    `schedule(dynamic, 1)` instead.
  - not tried: per-socket copies of the spline tables (0.36 GB fp64, 0.24 GB fp32). In the two-process emulation
    the conv forward pass, which reads the tables most, was only 1.8-2.9% slower on interleaved than on local memory
    (job 61810041), and it is about a fifth of the call, so table copies are bounded (inferred) at about 1% of a call. What would reopen placement: a profile in
    which local and interleaved memory differ by more than 3% under the split schedule (other CPUs, more NUMA nodes
    per socket, larger systems). The rest of the two-process gain (10-17%) is not placement; one process per socket,
    or a domain decomposition with one domain per socket, gets it.
  - open from the issue's scope, not measured: the CPU driver's workspace release at every neighbour-list rebuild
    from 1M atoms (`_driver_graph.py`). Since #297 the arena is not zero-filled, so a rebuild re-faults its pages from
    the worker threads instead of zeroing them on one thread; the cost per rebuild is not known.
- Linear layers on every thread (`TM_LIN_TASKS`, A1, CHANGELOG) are done. Tried and not kept there (SrTiO3, OMAT-0 medium, 16 Ice
  Lake cores, jobs 61324518, 61332737, 61339555): beta 0 on each output block's first path instead of zeroing the task's rows (fp32
  results changed at one thread, OpenBLAS rounds a beta-0 SGEMM differently; no speed difference); 8-row chunks (bits change with the
  thread count, 40-320 atoms within 2% of 16-row chunks); 64-row chunks (40 atoms only -7%, once +62% in one job); building the task
  lists on every call (+5% on the 0.13-0.5 ms synthetic suite cases at one thread, hence the cache and the one-thread fallback).
  After A1 the conv backward at 40 atoms grew 1.99 -> 2.21 ms (its inputs now come from other cores' caches); not followed up.
- Fewer OpenMP regions on small graphs (#300, tried and not kept; patch
  `scratch/2026-11/cpu-wave1/cpu-300-omp-regions/omp-regions-300.patch`). Measured first: MACE-OMAT-0 medium on
  SrTiO3 with an LD_PRELOAD shim over libgomp's `GOMP_parallel*`. One call opens 33 regions on one thread and 54 on
  16 threads; the 21 extra are the linear task loops, which run without a team on one thread. The count is the same
  at 40, 135 and 320 atoms (jobs 61650151, 61650729, shared Ice Lake node). Six of the regions (conv and symcon)
  hold most of the call. At 40 atoms fp32, about 15 small regions took longer on 16 threads than on one: `embed`,
  `add`, `act`, the `edge_sum` backward, gradient zeroing (one zeroing took 18 us against 6 us), the 1- and 16-column
  readout layers (6-12 us against 1-4 us), and the virial. The virial runs one task per 4096-edge chunk, so only 1-5
  threads work below 24576 edges, and they read dE/dvec from other cores' caches: 23 us at 40 atoms and 94 us at
  135 atoms on 16 threads, against about 19 and 64-84 us on one thread. All of these together were about 1-2% of a
  40-atom call.
- Tried (`TM_PAR_MIN`): an OpenMP `if` clause on those row-local loops below a size threshold, a linear layer's
  task list run in order on the calling thread below a number of multiply-adds, gradient zeroing on one thread below
  a size, and the virial split into 3 or 9 component tasks per chunk when there are fewer chunks than threads. It
  was bit-identical to main at every thread count: 162 hash comparisons of energy, forces and virial at 40, 135 and
  320 atoms, fp32 and fp64, ISA default/`base`/`v3`, 1, 4 and 16 threads (jobs 61651142 and 61657117). Two exclusive
  Ice Lake 8360Y timing jobs, socket 0 pinned, 7 interleaved rounds each:
  - Job 61652640, thresholds 32768 elements and 1M multiply-adds: slower on 4-8 threads (fp64 40 atoms t8 +2.1%,
    5 atoms t8 +4.4%, fp32 40 t8 +2.4%). The 135-atom fp64 t16 profile showed the backward linear layers +0.14 ms:
    a 655k multiply-add layer run serially costs more than a team.
  - Job 61657118, thresholds 8192 elements and 131k multiply-adds: fp32 40 atoms t16 2.510 -> 2.460 ms (-2.0%,
    the round ranges do not overlap). Everything else is within -0.6% to +0.5%, with ranges that overlap at 320 and
    1080 atoms. On 4 threads every case is +0.1 to +0.5%.
  Not kept: within the noise outside 40 atoms on 16 threads.
  - Job 61661985 covered both sockets. Places were node-0 cores then node-1 cores, with `numactl --localalloc`;
    36 threads ran as 18+18 (`spread`), 64 and 72 threads as `close`. 7 rounds (5 at 10985 atoms), and the variants
    were run interleaved: main, candidate, candidate with `TM_PAR_MIN=0`, and candidate with `TM_PAR_SCALE=1`
    (thresholds times threads / 16; patch `omp-regions-300-v2.patch`).
    - 1080 and 10985 atoms, graph mode, 36-72 threads: candidate -1.0% to +0.3% against main, with overlapping
      round ranges in every case. `TM_PAR_MIN=0` was -0.4% to +1.1%, the scaled thresholds -1.4% to +0.7%.
    - 320 atoms: candidate -0.3% to -2.1% (fp32 36 threads 8.145 -> 8.029 ms, ranges apart).
    - `compute()` at 1080 atoms (3 rounds): candidate -1.9% to +0.7%; `TM_PAR_MIN=0` alone gave -1.1% to +0.2%.
    - At 72 threads one call opens 54 regions on main and 50-52 with the candidate. The candidate's virial was
      40-102 us against 184-276 us on main (engine time record, 320 and 1080 atoms).
    - Hashes of energy, forces and virial were the same in 288 runs: 4 variants, 40-1080 atoms, fp32 and fp64,
      ISA default/`base`/`v3`, 36, 64 and 72 threads.
    #285 estimated up to 10% from fewer regions at 64-72 threads (inferred there). This measurement does not show
    it at 1080 or 10985 atoms. The one piece worth taking later is the virial's component split: it saves 0.1-0.2 ms
    at 64-72 threads, under 1% of a 1080-atom call.
- `OMP_WAIT_POLICY=active` was within 1.2% of the default (mostly 0.5%, no direction) at 5-1080 atoms on 1-16
  threads (job 61652640). Default kept, noted in `docs/performance.md`.
- Not tried: one region per call with worksharing inside; keeping the row-to-thread mapping the same from op to op
  (the conv node loops are dynamically scheduled and the linear layers are dynamic task lists, so a row's data
  moves between cores; the conv backward's growth at 40 atoms after #131 is still open). The ZBL loops' fixed
  16-node grain keeps 3 threads busy at 40 atoms (28-34 us per pass on 16 threads against 40-51 us on one); left
  to #307.
- Serial O(N + E) passes (#299, job 61592692, SrTiO3 1080-98415 atoms, 16 and 64 threads): the host graph build is
  parallel (`TM_PARALLEL_GRAPH`, CHANGELOG). Left serial because each is under 1% of a `compute()` call even at 64
  threads: the finite check of positions (<0.03%), the copy of `r` (<0.4%), the energy sum and per-atom energy
  scatter (<0.1%; a chunked energy sum would also change its rounding), `prepare_graph`'s image-shift min/max
  scan (<0.4%), the halo key and `halo_map` (O(N)). The zero-filling `resize` of the edge geometry costs nothing on
  repeated calls (same size). Still serial in the parallel build: the node sort below 32768 atoms (<0.1 ms).
- Tried and rejected: storing only non-leaf monomials in `symcon` and 4-node coefficient blocks (#23: 5-15%
  slower symcon at 1 thread, no gain at 16; PERF_NOTES), 512-bit vectors (auto-vectorised or explicit: slower
  on Ice Lake), the `T[M,m1]` staging as a conv speed-up (only 12% fewer vector ops on CPU, pairs ~ triples),
  removing table reads (saved 5-12%).
- Compiler flags, link-time optimisation, PGO, other compilers (#313; SrTiO3, OMAT-0 medium, graph-only energy +
  forces + virial, Ice Lake 8360Y, exclusive node, one socket pinned, three interleaved rounds against the
  unchanged build; jobs 61591617, 61595978, 61602897). Bit identity was checked on energy, forces and virial at 40,
  320 and 1080 atoms for all three ISA modules, fp32 and fp64, 1 and 16 threads. Nothing became a default.
  `-fno-math-errno`: bit-identical, no measurable change (within +-0.7% at 320 and 1080 atoms; two identical
  builds differ by up to +-0.6% there). `-fno-trapping-math`: not bit-identical (fp32 `v3`/`v4` forces change at
  3e-10), no change in time. Link-time optimisation (`CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`, per module):
  bit-identical, no measurable change (-0.4 to +0.8%, the 40-atom and fp64 base outliers are run-to-run noise).
  PGO (GCC `-fprofile-generate -fprofile-update=atomic`, trained on 40/320/1080 atoms in every module, then
  `-fprofile-use -fprofile-partial-training`): bit-identical, but fp32 gains only above 300 atoms (-6% at 1 thread,
  -2 to -3% at 16) and fp64 -1.4% at 1 thread and nothing at 16; at 135 atoms (not in the training set) fp64 was
  +7% slower, so no recipe is documented. GCC 14.3 (`GCCcore` 14.3.0 of the 2025b tree) instead of 13.3: 4-11%
  faster in 15 of 16 cases (fp32 and fp64, 1 and 16 threads, 40-1080 atoms), but `v3` and `v4` are not bit-identical
  (fp64 1e-15, fp32 forces 6e-7; `base` is identical), so it stays an option for a later accuracy decision. Clang 18.1.8
  and 20.1.8 need a one-line change in `tmace_reader.cpp` to compile (recursive `std::vector<std::pair<std::string, J>>`
  with `J` incomplete); their one-thread times are -7% to +4% against GCC 13 and the results are not bit-identical in
  any module; their 16-thread numbers are not valid (this build ran without OpenMP). Not measured: PGO with GCC 14,
  Clang with the LLVM OpenMP runtime, other CPUs.
- Other CPU types (#315, measured, no code change; `bench/baselines/cpu-types-2026-11/README.md`): Ice Lake 8360Y
  (job 61720039), Sapphire Rapids 8480CL (job 61730658) and Emerald Rapids 8570 (job 61720038), exclusive nodes, main
  c6f5b6b built on each type with its own BEAR tree. The automatic `v4` is the fastest shipped module on Sapphire
  and Emerald Rapids (`v3` 3-10% slower, `base` 1.6-1.8x); `TM_LIN_KERNEL` on and the per-precision symcon chunk
  width are confirmed on all three. Open:
  - **512-bit vectors for fp64 on Sapphire/Emerald Rapids**: a `v4` build with `-mprefer-vector-width=512
    -DTM_SIMD_BYTES=64` is faster per call in fp64 on Emerald Rapids by 5.6-8.2% (ranges apart at every size and
    thread count) and on Sapphire Rapids by 0-4% (mostly under 3%), but 12-35% slower in fp32 on both, and on
    Ice Lake slower in both (fp64 up to +11%, fp32 up to
    +46%); rounding-level results. Taking it needs a decision between a fourth module used for the fp64 engine only
    on CPUs with `avx512_fp16` (the fp64 `Engine` would come from another module than `_isa.cpu`; build time and
    wheel size grow by a third) and per-precision `TM_SIMD_BYTES` inside `_core_v4` (first key the inline helpers
    of `simd.hpp`, `conv_host.hpp` and the other shared headers on the width, e.g. an inline namespace, or the
    fp64 and fp32 translation units would share differently compiled inline code). Launcher that builds the
    variant: `bench/baselines/cpu-types-2026-11/scripts/w512cc.sh`.
  - **`v3` beats `v4` on Ice Lake at 16 threads on small cells** (40 atoms fp64 -6%, fp32 -11%; 320 atoms fp32 -3%),
    while `v4` is 1-8% faster in every other case there and everywhere on the newer types. Not investigated (one
    profile at 1080 atoms only); a per-size module choice is not possible, so the cause is the item (the 64-byte
    linear kernel at a few rows per task is a candidate, inferred). Still so on main 30d33575 (#318 set, job
    61841206): `v3` / `v4` time 0.89-0.91 in fp32 and 0.96-0.99 in fp64 at 40-135 atoms on 16 threads.
  - **Not measured**: AMD (the account cannot submit to BlueBEAR's Genoa partitions), AVX2-only x86, aarch64
    servers and Apple Silicon CPUs, so `_isa.py`'s choices on Zen 2-5, the `v3` default without AVX-512, a 16-byte
    vector width and `-mcpu` builds for aarch64 are all still open.
- 64-byte alignment and huge pages for the arena and spline tables (#297, done / not kept). Measured first (job
  61591997, Ice Lake node, 1080 atoms): arena and table bases were 16 mod 64 with glibc's operator new (and the table
  rows, 28704 / 57408 bytes in fp32 / fp64 at n_out 1794, are 32 bytes off a 64-byte multiple whatever the base:
  the stride is shared with GPU host code, not padded). Kept: a 64-byte aligned allocator for the arena, tables
  and owned buffers (`turbomace/aligned_alloc.hpp`, `TM_ALIGN=0` for A/B): 5-7% faster per call at 320 / 1080 /
  10985 atoms, fp32 and fp64, 1 and 16 threads (job 61594062, 3 interleaved rounds, ranges within 1-2%), results
  bit-identical. Tried and not kept: `madvise(MADV_HUGEPAGE)` on 2 MiB aligned arena and table blocks (`TM_HUGEPAGE=1`
  in the exploration build): -0.0 to -1.2% against the aligned build in the same job (noise level, under the 3% bar).
  The compute nodes have `transparent_hugepage/enabled = always` (defrag `madvise`), so large blocks already get
  huge pages; on a node with `madvise` or `never` the hint could matter and was not measured. `perf` is not
  installed on the compute nodes, so cache-line-split loads and dTLB misses were not counted. Not separated: how
  much of the 5-7% comes from the arena and how much from the tables (an ablation job would tell).
- Tried and not kept (#309, under the 3% bar): engine-owned image shifts on the ASE calculator's CPU path (on a skin
  rebuild `prepare_graph` takes the int32 image indices, other calls pass only positions and cell; `compute_graph`
  accepted a graph without edge arrays). Bit-identical to `S @ cell` from numpy in every case probed (SrTiO3 40 atoms
  cubic and sheared, synthetic triclinic cells, fp32/fp64, `TM_ISA` base/v3/default; job 61593845); targeted tests
  passed (job 61592001). Exclusive Ice Lake 8360Y node, MACE-OMAT-0 medium, SrTiO3, energy + forces + stress, job
  61592157: host overhead of the ASE call over the engine call on the same skin list (ase minus graphskin, 16
  threads, fp32) 0.80 -> 0.76 ms at 40 atoms, 0.80 -> 0.72 at 135, 1.66 -> 0.91 at 1080, 4.3 -> 0.6 at 10985
  (fp64 1080: 1.5 -> 0.8, 10985: 4.5 -> 1.2), i.e. at most 1.4% of the call (1080 atoms fp32 t16, 54.5 -> 54.0 ms);
  at 40-135 atoms within noise. The ASE-scope gap at small sizes is not the shift path: 135 atoms fp32 t16 ASE 8.3
  ms against 7.8 ms for the engine call alone. Patch: `scratch/2026-11/cpu-wave1/cpu-309-ase-images/owned-graph-309.patch`.

#### Spline table build and neighbour list
- Spline table build (radial, #23 follow-up): first call on MACE-OMAT-0 medium is now about 0.53 s on the CPU
  (search 277 ms, fill 162 ms). A predicted power-of-two search gave no gain (reverted, see PERF_NOTES "Kernel
  optimisation: radial"). On CUDA, evaluate the table MLP on the GPU with the exact-path kernels and write the
  interleaved coefficients on the device.
  #295 (CPU, per-pair grids): adding an element to a prepared engine reuses the tables of the pairs it has (CHANGELOG,
  `TM_TABLE_INCR=0`), bit-identical; whole call with one element added to 7: Li 2.5 -> 0.74 s, Hf 1.96 -> 0.12 s
  (16 threads, fp64). Open there: the peak memory of that call holds the old and the new table (+1.9 GB at 8
  elements); growing the table in place (new pairs sit between old ones in the layout, so rows would move) or a
  layout with appended pairs (not the order of a full build) would avoid it. Reuse needs a larger column scale to
  keep the old grids: a build for fewer elements, a different tolerance, `spline_rmin` or precision rebuilds all.
  The CUDA, HIP and Metal hosts call `prepare_tables` without the flag and rebuild everything (not run here, no GPU).
  Not done: reusing the knots of n for 2n in the interval search (about 40% of its MLP rows by count). Reasoned, not
  tried: the 2n level evaluates a + k h and (a + k h) + h, which round differently from the n level's distances, so
  only left knots could be reused bit for bit (about 20% of the rows at best), and a table row taken from another
  batch size may differ in the last bit (OpenBLAS picks a kernel by size), which breaks the bit-identical tables of
  this issue; it needs the previous level's rows kept per (segment, pair) or a segment-serial walk. `TM_TABLE_LEVEL=0`
  (segment-serial) is not faster than the level-synchronous search with per-pair grids: cold first call 0 to 9%
  slower than the unchanged build (job 61651269).
- Cold first call (`cold-start` round; CHANGELOG has the numbers: 12 -> 1.4 s at 40 atoms). Open: the cold call is now the longest single NVRTC
  program (symcon backward of layer 1, 50 KB, or conv layer 2, 86 KB, 1.3-1.5 s with everything running) beside the 0.55 s table build, so
  the next gains need smaller programs: splitting a part adds partial sums in another order (not bit-identical unless the parts are
  independent), a cheaper NVRTC option set changes the code (needs its own accuracy and speed run). Not tried: shipping precompiled cubins for
  the common model shapes (the cache key would have to stay exact, and a cubin is per architecture and CUDA version); the first-call graph
  build is 0.02 s at 40,000 atoms and the neighbour list 0.13 s, so there is nothing to take there. A process that makes a second large
  call waits at exit for the multi-node compile (9 s cold): a way to abandon an NVRTC compile safely (it cannot be cancelled; the
  process-exit crash was the reason for the drain) would remove it. Warm first calls from 8192 nodes are about 0.02-0.03 s (3%) slower than
  before (the multi-node sources are generated and hashed twice, once for the prefetch and once in `build_parts`): keep the sources from
  `prefetch_jit`.
- CPU neighbour list (#311, `TM_NL_PAR`, CHANGELOG): setup, output and batches are parallel, same edge order.
  `build_graph` (the `neighbors` benchmark scope and `compute(atoms)` batches) makes one
  `_core.neighbor_list_batch` call for two or more structures (host group merge of #299/#310/#311; same arrays
  bit for bit as the per-structure loop, which `TM_NL_PAR=0` keeps; 64 x 8 atoms 5.5 -> 1.15 ms on 16 threads,
  job 61599401). Open: the counting sort of the
  in-box image points is still serial (its share was not measured separately).
  Tried and not kept (job 61593841): full-cutoff bins, 27 scanned instead of 125: 5-20% slower than half-cutoff bins
  (nl 3456 atoms 7.2 -> 8.9 ms at one thread) and a different edge order. Not built: finding each pair once (the
  mirrored edges would have to be merged back into the present order per atom).
- Neighbour list: the native list is chunked over OpenMP threads and returns numpy arrays; the GPU cell list
  is `turbomace.neighbors.cuda_neighbor_list` (`cpp/src/cuda/cuda_neighbors.cu`, warp per atom, deterministic
  order; torch-sim signature, ASE `neighbor_backend="cuda"`), the `TorchSimModel` default on CUDA models. Not
  done: graph building (sort/CSR) on the device.
- NonLinear block follow-ups (PERF_NOTES, "Kernel optimisation: nonlinear"): apply the gate inside the
  A-operand load of the following `linear_2` GEMM so the 2048-wide gate output is never stored
  (residual-owned GEMM path); drop `edge_sum` when the block's `beta` is exactly 0 (untrained models only).

### Metal backend follow-ups
- Layer-2 conv receiver pass is ALU/latency bound: move the per-edge T[M,m1] sums out of the per-channel
  loop.
- Grouped multi-path GEMM (a custom in-encoder GEMM was tried twice and is not faster than MPS).
- Compare against mace-torch on MPS (mace-torch currently cannot run on the Apple GPU: its model casts
      energies to float64).
- torch-sim's own `validate_model_outputs` fails on MPS inside torch-sim (int64 `allclose` under a float64
      default dtype); report upstream or work around.
- A test for the conv compile-failure fallback notice (no trigger exists yet).
- Model-specialised Metal conv kernels for materialised weights (#23 O1, Mac follow-up; CUDA done,
  1.2-1.3x on
      attention models): `gen_conv_src` reading `Wm[e*K+col]` and writing `gWm` in the receiver pass; time it.
- Per-system joint-embedding rows on Metal (Mac follow-up to the #23 embedding work; CPU/CUDA done): Metal
      models still evaluate per-atom rows in numpy and upload `[N, D]` doubles on every call. Give
      `MetalEngine::set_input` a `per_system` flag and gather `inputs[id][system[j]]` in `MNodeInput` (host
      memory, the graph's internal `system`), then drop the `not self.is_metal` guard of `_hx_per_system` in
      `model.py`; `tests/backends/test_embedding_engine.py` shows the checks to port.
- #23 work not yet on Metal: a fused readout (dispatch-bound small systems, no graph replay), the
      `release_workspace` / `memory_report` API, and the depth-first union-walk symmetric contraction.
      (Done in #391: `nl_gate` #393, exact radial #394, D3/D4 #396, engine-owned graphs #400, MD and
      relaxation on `mps` #411.)

#### Metal background (M1 Max, for picking the work up)
- Done: `device="metal"` (fp32), model-specialised conv/symcon kernels (`specialise.hpp`, compiled with fast
  math: pure multiply-adds, so the compiler fuses FMAs; `TM_FASTMATH=0` turns it off), conv backward as
  separate receiver and sender passes (a fused variant that stores dE/dh per edge in the receiver pass,
  `TM_FUSE=1`, is 25-40% slower now that spline rows are float4: the extra accumulators in the receiver
  kernel cost more than the sender pass they save), symmetric contraction tiled 8 atoms x 32 channels with
  the coefficient table staged in threadgroup memory, zero-copy torch MPS tensors (`compute_device`,
  float32), `TorchSimModel` and `torch_op.energy` on `mps`. `TM_TIMING=1` prints host/encode/GPU/post times
  per call, `TM_PROFILE=1` per-op GPU times (with the conv receiver/sender split), `TM_DEBUG=1` the pipeline
  limits (max threads per group is a register-pressure indicator).
- Also done: spline rows are stored interleaved (`[column][4 coefficients]`) so one float4 load fetches a
  column (the receiver pass was bound by table loads: 24 ms -> about 10 ms, forward conv 6.5 -> 1.1 ms); the
  receiver kernel loads its node's dE/dout once instead of per edge; the symmetric contraction walks the
  monomial forest depth-first (the host permutes the coefficient table into the walk order, `coef_jit`).
  `TM_RECV_J` overrides the receiver chunk count (debugging).
- Measured (128-channel synthetic model, ASE calculator, quiet machine): 7.5 ms/step at 512 atoms (68k
  atom-steps/s) and 20.5 ms at 1728 atoms (84k). History at 1728 atoms: 81-96 ms (generic kernels), 51 ms
  (tiling, fast math), 32-36 ms (float4 rows, depth-first symmetric contraction), 20.5 ms (unfused conv
  backward without the dE/dh accumulators). The receiver pass is ALU/latency bound, not table bound any
  more. Timings on this Mac vary by 2x when other processes are busy: alternate variants and take minima.
- Small systems are dispatch bound: a 64-atom step is about 3 ms for 80 dispatches (48 MPS GEMMs, the rest
  kernels). All gradient buffers live in one arena.
- Tried and not kept: a simdgroup-matrix GEMM inside the compute encoder instead of MPS (20% slower; the ~70
  GEMMs cost about 4.6 ms of 26 ms GPU time, mostly launch/serialisation); forces and virial on the GPU for
  the host-array path (`TM_GPU_FORCES=1`, kept as an option: no measurable gain at 512-14k atoms, and it
  gives up float64 accumulation). Scaling: about 20 ms per 1000 atoms from 1.7k to 14k atoms.
- Benchmarks: `bench/configs/metal.json` (21 cases, `device: metal`, fp32; `scope: mps` for resident MPS
  tensors, torch-sim on `mps`) and `bench/baselines/m1max-metal.json` (re-recorded 17 Nov, `m1max-2026-11-17/`).
- Metal fallback notices: tested for the symmetric contraction beyond the specialisation limits
  (`tests/backends/test_fallback_warnings.py`, a 16-component correlation-4 model).
- 17-18 Nov 2026 (#391, PRs #392-#418): the symmetric contraction now runs one kernel per output block in tiles of
  4 atoms. Layer 0's large L=1 block is register-limited to 384 threads per group, and 128-thread groups fill a core
  in threes. Linear layers take one launch per layer and pass (`k_lin_fused`, `TM_METAL_LIN_FUSED`, up to 512
  atoms; MPS above). MPS GEMM objects are reused between calls and commits are chunked (`TM_METAL_REPLAY`). A
  64-atom MACE-MP-0 medium call is about 1.9 ms (was 2.5-3.6), and 1728 atoms runs at 74k atom-steps/s with the
  ASE calculator (`bench/baselines/m1max-2026-11-17/`).
- Convolution, measured 17 Nov: about 9 of 19 ms of GPU time at 1728 atoms. The passes stream about 16 bytes of
  spline coefficients per (edge, path, channel) at about 730 GB/s through the cache hierarchy; the sender pass
  without table reads is 0.65 ms instead of 3.65. Tried without a gain:
  - sorting edges by distance;
  - prefetching the next edge;
  - register-aware group sizes;
  - a 100x looser `spline_tol` (only 10-15%);
  - receiver and sender passes fused through reverse edges (correct, but 1.6-2.3x slower: register spills, or
    serialised behind the receiver kernel's per-edge barriers).

  The remaining lever is fewer bytes per coefficient (e.g. fp16 for the quadratic and cubic terms, about -25% of
  the traffic). That needs an accuracy study first.
- Whole-call replay in an indirect command buffer is not possible while the linear layers are MPS kernels. Once
  they are `k_lin_fused`, the remaining CPU encode cost is about 0.03 ms at 64 atoms, so it would gain little.

### Features and scope
- Path-integral MD (#47). Closed: stages 0-3 (#58-#62), isotope free energies (#64), RPMD and TRPMD (#63),
      the interface audit (11 November: conventions #95, recorded in the guide's "Conventions" section; namespace
      #101; umbrella resume #99; PLUMED log names #100; argument checks #98; constraints and momenta #97; restarts
      after a failed walker #96; frames on disk, callback and replica averages #102) and restartable stage 4
      drivers (#144) and RPMD rates (#66, 11 November). Open issues, as of 11 November, in the suggested order:
  - Pull request #193 integrates `main` through 007aaee; its examples, benchmark and polar driver test use
    the current `MD` / `Relaxation` API. CPU and sm_80/sm_89 CUDA builds pass locally on 13 November.
    The CPU fp32 polar discrepancy is fixed without changing accuracy limits: polar readout/field linear maps, MLP internals
    and tensor-product channel/path sums retain float64 accumulation, with fp32 feature buffers.
    Validation: 151 CPU polar/export/fallback checks pass (one optional checkpoint-reader skip), and
    the expanded 37-check suite passes on portable/AVX2 builds with MKL/OpenBLAS (one/four threads).
    New native-neighbour regressions cover batch size/order
    changes and workspace release. All 40 targeted RTX 4080 SUPER checks pass: 24 polar (including
    MACE-POLAR-1-S in both precisions), 8 PIMD and 8 packed-I/O. Polar host-array/ASE calls bypass packed
    shortcuts that had omitted their extra inputs/outputs. CPU CI now explicitly requires the compatible
    polar oracle (mace-torch 0.3.17 and graph_longrange 0.4.4) after the ordinary suite on the 0.3.16 pin.
    GitHub Actions is still blocked by account billing. The CPU fp32 polar optimization (#333) now
    packs double weights for AVX2 channel-parallel products and reuses backward scratch. Reported
    four-thread full calls are 12.7–48.6% shorter than the corrected baseline; the controlled subset
    shows 29.7–48.6% reductions. Serial gains are mixed (MKL ethanol is 3.3% slower), and packed paths
    retain roughly 49–62 MiB extra workspace. Tiny polar maps also retain double accumulation to
    prevent BLAS-dependent native-batch failures; wide backbone selection remains dependency-based.
    All 40 polar checks pass across MKL/OpenBLAS, portable/AVX2 and one/four threads; 156 broader CPU
    checks and 47 CUDA checks pass, with one unrelated optional checkpoint-reader skip. The ordinary
    CPU medians change by -2.0% to +1.3%, but the formal 3% gate remains incomparable under current
    workstation load. The [optimization report](../../../bench/baselines/cpu-polar-2026-11/OPTIMIZATION-333.md)
    records timings, throughput, memory, retained attempts and remaining serial overhead; the
    [original repair report](../../../bench/baselines/cpu-polar-2026-11/REPORT.md) records the initial accuracy cost.
  - Stage 4 left: isotropic path-integral NPT with a documented barostat and centroid-virial pressure, after
        validating the bias strain term (#65); ring-polymer instantons (#143). RPMD rates (#66) closed 11 November:
        Cartesian coordinates for unbound and bound reactants, and `DistanceCV` collective variables with RATTLE on
        the centroid and blue-moon reweighting.
  - Performance (#67): the half steps replay as CUDA graphs and unbiased runs take speculative chunks
        (`TM_PIMD_SYNC`; done 8 November). Left: the remaining syncs are rebuilds (every 10-15 steps at a 1.0 A
        skin; `skin_reference` and the neighbour-list size cost a few syncs each, and graphs under 2^18 edges are
        prepared on the host); PLUMED contexts run one after another on the host (threads, or overlap with the next
        step's propagation); distribute whole walkers over GPUs (`MultiGPU`, work = P x atoms); a whole-step CUDA
        graph for small systems (a 192-atom force call is 2.1 ms on an A100). Shared centroid neighbour searches
        (#138) are implemented as an opt-in (`TM_PIMD_CENTROID=1`): faster rebuilds can be offset by the extra
        candidate-pair work. CPU/CUDA force, skin, microbatch and restart checks pass; the
        [measurement report](../../../bench/baselines/pimd-neighbors-2026-11/REPORT.md) records full-run time and rebuild
        frequency at 8/32 beads. Ring-polymer contraction of a fixed-cell correction is available (#137). The paired 32-water comparison found a kinetic-energy bias at one and four D3 beads. See the [water results](../../../bench/baselines/pimd-rtx4080s-2026-11-20/README.md).
        Larger timesteps (#139) closed 11 November: `free_ring="cayley"` with `splitting="bcocb"` keeps
        water's `K_cv` within errors at 0.75 fs and within 2% at 1.25 fs.
  - Fewer beads: PIGLET as a separately validated sampler (#135); economized path integrals (#373, Zeng and
        Manolopoulos 2026: fitted internal ring-polymer frequencies, an explicit `path_integral="trotter"|"eco"`
        selector, checkpoint and estimator changes; clean room, do not read the GPUMD patch). Takahashi-Imada
        reweighting (#136, 16 November): `ti_correction` log field, `PIMDResult.mean(..., reweight="ti")` for the
        potential, primitive and virial kinetic energies, total energy and the finite-bead path radius, `statistics.reweighted_mean` and
        `effective_sample_fraction`; exact finite-P harmonic checks in `tests/pimd/test_pimd_ti.py`, the water study in
        `examples/pimd/water_ti.py`. The P = 16 potential differs from the plain P = 64 water reference by 2.8 standard errors.
  - Features: polar models in PIMD, and with them TRPMD infrared spectra (#140). Closed 11 November: the
        i-PI socket client `turbomace-ipi` (#145); isotope FEP, TI restarts and water fractionation (#142); TRPMD
        power spectra and the water O-H stretch red shift (#141). A walker that runs away with finite forces is
        now marked failed (`RUNAWAY_FORCE`, 11 November).
  - Validation: the liquid-water qualification (#146) closed 11 November (`docs/accuracy.md`, "Liquid water"; MACE-MP
    and P > 64 not run).
  - Benchmarks on present main (follow-ups of #318; #367 and #368 closed 16 November): the liquid-water throughput
    and the i-PI comparison (#368) and the PIMD rows of `docs/performance.md` (#367) were measured on an A100 80 GB PCIe on 16 November
    (`bench/baselines/pimd-a100-80gb-2026-11-16/`, `bench/pimd_ipi.py`), and #367's polar rows the same day, after
    fixing fp64 receiver launches for 512-channel models.
  - AMD/HIP: qualify the PIMD workflows on AMD (#269), after the HIP MD driver (#256).
- Polar models (MACE-POLAR, `PolarMACE`) follow-ups: spin outputs (mace-torch's `spins` and
      `spin_charge_density`: the spin-resolved multipoles `meta["polar"]["charges"]` would need an `add_output`
      too), charges/dipoles from the torch-sim model, and an end-to-end A/B of the charge/dipole outputs on an idle
      GPU (piece by piece about 1% of a 64-atom call; the GPU was shared when they were added); CUDA
      tiling and CUDA-graph replay (the long-range ops are not row-local: their k-space and real-space sums need
      the whole system); molecule-in-box corrections (`pbc_handling="mixed_periodic"` with an open system);
      Metal; `pair_style turbomace` (per-system cell, charge, spin and field from LAMMPS); multipoles above l = 1;
      MACE-POLAR-1-M/L checkpoints not run yet. k-space speed: the passes stay quadratic in the atom count, as in
      mace-torch. On CUDA, after the power tables (6 November) the per-(k, atom) sums are float64-throughput
      bound on consumer GPUs; time them on the A100 as well. Fewer float64 operations are possible:
      `A_k`, `B_k` of `lr_feat` are `w_k` times a real (l = 0) or imaginary (l = 1) basis, so the per-atom
      sums need F + 4 instead of 2F products per channel; `lr_energy` could form its phase forces in the
      forward pass when forces are wanted. On the CPU the passes read the stored phase tables (float32 tables
      for `precision="fp32"`, fused passes).
- Host dispersion performance (#23 follow-up; #317 did the vector ATM kernel, the C6 table and MINRES on a
      packed EEQ matrix, see `CHANGELOG.md`). What is left, by measured share (SrTiO3, Ice Lake, job 61731917):
      ATM is still 79-98% of a D3/D4 + ATM call (~20 ns per triangle and thread; its passes: main 33%,
      damping 22%, gather 16%, screening 10%, cube-root pass 10%, prefactor 10%). Large D4 without ATM is
      bound by the `N^2` EEQ matrix build (37% of the call at 2560 atoms on one core) and the charge-gradient
      pass `eeq_reverse` (54%), not by the solve; a matrix-free MINRES would trade the 4 N^2 bytes for
      recomputing the `erf`/Ewald entries every iteration, so it only pays together with a cheaper (real-space
      truncated) Coulomb kernel. The 10,000-atom warning and `TM_EEQ_MAX_BYTES` still apply to the packed matrix.
- LAMMPS follow-ups (#40): Metal on several MPI ranks (one rank runs since #391; several need a halo exchange
  in the Metal engine), per-atom virials, a 2-node scaling run.
- LAMMPS on the CPU (#312, `bench/baselines/cpu-lammps-2026-11/`): one rank reaches 78-85% of the bare
      engine (MACE-OMAT-0 medium, 16 threads) since the parallel halo exchange (`TM_HALO_PAR`) and overwrite
      under a halo (`TM_HALO_OVW`), both done in #312 (they were 26-47% and 13-19% of the gap). What is left
      (measured with `TM_LAMMPS_PROFILE=1`):
  - the unfused conv on ghost senders (40-57% of the remaining gap): #293;
  - the ghost shell (34-46%): each image within cutoff + skin is a row (3,349 ghosts for 1080 atoms); the first
    layer and the conv sender passes run over it;
  - the halo exchange for image peers at one rank could copy rows directly without the buffers (now 4-8%).
  - Default build: the portable `libturbomace_lammps.so` is 36-53% slower than `TURBOMACE_LAMMPS_MARCH=x86-64-v4`.
    Consider ISA variants of the library chosen at load time, as the Python package does.
- LAMMPS CPU glue without the per-step zero shift array and per-atom energy copy (#312): tried and not kept.
      Engine-owned graph (`prepare_graph` with zero image indices, a zero cell) and per-atom energies only on
      energy steps (NULL from the pair style, C table v6). Bit-identical, but -1.7% to +0.9% per step at 16
      cores (job 61719924), within the rounds' noise; reverted. Patch:
      `bench/baselines/cpu-lammps-2026-11/inputs/glue-owned-graph-312.patch` (its `TM_LAMMPS_GLUE=0` is the old
      path).
- Bond constraints (SHAKE/RATTLE) and hydrogen mass repartitioning for 2-5 fs steps (#42), across domain
      boundaries in `turbomace.domain_decomposition`. Done: rigid X-H bonds (`hydrogen_bonds` +
      `FixBondLengths`) and `repartition_masses`, on one device and over domains (gathered constraints),
      validated on water and acetamide in water with MACE-OFF23 small. Still open for #42: a peptide or protein in
      water, a real 2-GPU (NCCL) run, per-atom masses for out-of-core input (`io.convert`, `read_gro`,
      `read_pdb` take per-element masses), default equilibrium (tabulated) X-H lengths for `hydrogen_bonds`
      (today the starting geometry's, or the user's `bondlengths=`), and the local domains path below.
      Single-device batched RATTLE (`FixBondLengths`) and the
      other constraints (`FixAtoms`, `FixCom`, lines, planes, restraints, `FixSymmetry` for relax,
      `FixInternals`) are in `turbomace.constraints` (#45). Constraints with a barostat, with `domains` and
      `FixSymmetry` in MD are done (gs_symmetric_dev), except constraints with `MonteCarloBarostat`,
      restraints with barostats and symmetry with per-axis masked barostat state. Still missing: `FixInternals` (and bonds, lines,
      planes, restraints) in a variable-cell relaxation, and a local (non-gathered) domains path: today each
      constraint call all-reduces the whole `N x 3` field (per-atom constraints could follow their atoms by
      id, bonds need both atoms on a rank or a cross-rank solver), and the barostat pressure of rigid
      molecules uses the atomic virial plus the constraint virial rather than molecular scaling.
- #45 native composition, fixed-charge Ewald/PME/DSF and fixed-composition swap/hybrid MC.
      The eight-rank ensemble and optimiser matrix passed on two A100s in [#50](https://github.com/SMTG-Bham/TurboMACE/pull/50).
      Constrained runs on two ranks and eight OMAT pressure cases passed on the RTX 4080 SUPER.
      Both CPU drivers met the [1k/100k performance gate](../../../bench/baselines/issue-45-cpu-2026-11-20/README.md).
      The newer dense optimisers reject `domains=`. `ContourExploration` supports it since #430.
- `turbomace.domain_decomposition` load balancing (#43) is still a tensor-product grid: work that varies
      along two axes at once (a sphere in water) balances only per slab; a staggered grid or recursive
      bisection would need neighbour lists of more than 26 domains.
- Mixed heads in one batch; per-atom virials; a torch op with second derivatives or weight gradients
      (training); the exact radial mode on Metal (see the Metal list).
- Batched relaxation (`turbomace.relax`; user docs `docs/guide/relax.md`, results PERF_NOTES):
  - Design, for picking it up: the cell is a log-strain `L` (`F = expm(L)`, cell `C0 F^T`, positions `s F^T`),
    its
    gradient from the virial and the Frechet derivative of `expm` (`relax/cell.py`, fixed-order series, no
    host
    branches); optimisers work on packed atom + cell rows with a per-system live mask and float64 state
    (`relax/optimizers.py`); the driver (`relax/driver.py`) does one host sync per step (a status tensor:
    rebuild flag,
    live atoms), keeps a host queue, refills by the ski-rental cost model `_StepModel` (`t(n) = a + b n`
    fitted
    online), and backs off on CUDA out-of-memory. Neighbour lists are TurboMACE's own
    (`batched_neighbor_list`) with
    the strain-aware skin rule shared with `TorchSimModel` and `SkinGraphBuilder` (change them together).
  - Clean room: written from the papers in the module docstrings; torch-sim and ASE are black-box oracles in
    tests
    and benchmarks only; do not read PhaseFinder's `fastrelax.py` (written against torch-sim internals).
  - AIRSS-set benchmark:
    `python -m bench.compare_relax --set airss --airss-dir <directory of AIRSS .cell starts>
    --device gpu --precision fp32` (then fp64, then `--tools turbomace --refill eager,auto,0.5`).
  - (done) `_BYTES_PER_ATOM` calibrated (`refill-auto`).
  - Known simplifications, to revisit if a benchmark points at them: neighbour lists are rebuilt for the whole
    batch
    on a refill (not spliced per system); FIRE 2.0 does not re-evaluate forces after its half step back.
  - Flaky: `tests/qualification/test_q1_parity.py::test_cpu_against_mace[residual-exact]` failed once in
    the full
    CPU suite (forces 2.4e-9 against 1.5e-9) and passes alone at 1 and 4 threads: order or state from an
    earlier test.
  - Jobs (BlueBEAR scripts, any Slurm cluster with the module lines adapted): `sbatch --account=<project>
    --export=ALL,TM_ENV=<python env>[,CUDA_STUB_DIR=<dir>]
    scripts/cluster/<script>`, where `TM_ENV` has torch, ase,
    mace-torch, torch-sim and this TurboMACE (pass it with `--export`: BlueBEAR does not copy the shell's
    variables
    into a job). `relax_cpu.slurm` (CPU suite; `CUDA_STUB_DIR` on CPU nodes for a CUDA build),
    `relax_gpu.slurm`
    (rebuilds the editable install, GPU tests, strained-set benchmark), `relax_sweep.slurm` (size, policy,
    queue and
    mixed sweeps; `STAGES=` selects), `relax_sweep_cpu.slurm`, `md_gpu.slurm` (`MD_STAGES=`). Logs go to
    `build/jobs/`, JSON to `bench/results/`; publish through `bench/baselines/` and `python -m bench.report`.
- Batched MD (`turbomace.md`):
  - Full ensemble qualification (E21: distributions, effective samples per second).
  - Then decide whether to deprecate `turbomace.torchsim` (torch-sim kept only as a benchmark reference).
  - Temperature ramps (#127) leftovers: a `first_step` for single-device `MD.run` so a ramp (and the hash-noise
    step) continues across calls (today each call starts the ramp again); store the schedule in `domains=`
    checkpoints (a resume needs the same `Ramp` and `steps`, unchecked).

### Documentation and housekeeping
- Get the docs build warning-free with `-W`: in a bare venv with `docs/requirements.txt`, autodoc reports
  4
      warnings (`turbomace.neighbors` and `turbomace.ase` fail to import; the same on the commit before the
      Metal
      docs). Check the Read the Docs environment and `docs/conf.py` mocks.
- Add `CITATION.cff` and a short statement of how the engine was developed independently of symmetrix and
  the
      other reference code (clean room, see `CLAUDE.md`).
- Decide the paper or preprint scope: engine design, accuracy qualification, benchmarks on named hardware,
      comparison with mace-torch and symmetrix-xl.
- ASE calculator, joint-embedding models: read the features from `atoms.info` once per step instead of
  four
      times (two `check_state`, the state copy in `calculate`, `_compute_built`); ~0.065 ms per step together,
      ~2.5% of a 64-atom CUDA step (#23 embedding follow-up, `archive/ab-experiments/emb/aseprof.py`).

Runtime preparation (#208/#220/#209) is experimental and opt-in (#279): generated node add and staged graph replay pass on an MI210 but are not faster than the generic path; see `docs/development/hip-runtime-preparation-wip.md`. Generic HIP defaults and qualification limits are unchanged. See the runtime-preparation WIP handoff in docs/development.
