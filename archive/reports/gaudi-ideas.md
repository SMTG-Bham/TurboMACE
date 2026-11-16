# Gaudi2 backend: speed-up ideas (survey of 7 November 2026)

A ranked set of ideas for making `turbomace.gaudi.GaudiModel` faster, drawn from the literature and
from measurements on the card. The status, the design and every earlier measurement are in
[gaudi.md](gaudi.md); this page adds the new probes (job 685847, gaudi003, module 6, SDK 1.24.2) and
the reasoning behind each idea. The scratch scripts for the probes are in `build/gaudi/ideas/`
(git-ignored).

## Status of each idea (updated as they are followed up)

| # | Status | Result |
|---|---|---|
| H1 | **done** (`plans=True`) | 108 atoms 3.49 → 2.60 ms, 864 atoms 7.5 → 6.5 ms per `compute()`; bitwise the same results |
| H2 | **host side done:** stored skin-list grouping, live-edge compaction, grouped-order arrays; `SkinGraphBuilder` caching | ASE MD per step: 864 atoms 8.85 → 6.2 ms (median, with fused plans), 2,916 atoms 22.2 → 15.6 ms, 97,556 atoms 645–773 → 446–460 ms. Open: geometry on the card from displacements since the rebuild (vec0 + u_i − u_j keeps float32 accuracy), live compaction on the card (per-chunk prefix sums), R1 strided slots on the card; then a device integrator |
| H3 | **done for plan sizes** (`fuse_plans`): recorded plan segments fused greedily into 4 recipes (A: 1, B: 3) | 108 atoms 2.47 → 1.81 ms, 864 atoms 6.52 → 6.06 ms; one recipe for all of B would need concat/slice joins for row-block writes |
| K1 | **done** (`symcon_wf=True`) | contraction −35%; step −2.7% (11k), −3.3% (97k) |
| K2 | **done (Horner forward and backward):** | at 11k, layer-1 forward 1.010 → 0.945 ms and backward 2.269 → 1.757 ms; layer 2 0.72 → 0.64 ms; node pairs per coefficient load not tried (forward not load-bound) |
| K2 leftovers (#174) | **items 1 and 2 not pursued** (16 November) | (1) Per-block choice of the per-term or weights-first kernel by bundle count. Weights-first has fewer bundles in every block, including the layer-2 forward that measured faster per-term (281 against 300), so the rule cannot pick it; the gain is at most about 0.03 ms of a 50 ms step at 11k. (2) Fewer backward parts: 96 or 128 monomials per part instead of 64 add bundles (layer 1: 2909 → 3233/3217; 192 runs out of VLM), and the 10,976-atom step is unchanged (51.9 / 52.1 / 51.9 ms). Scripts: `build/gaudi/t_symcon_bundles.py`, `t_bwdparts.py`, `t_bwdab.py` |
| K3 | **bounded by ablation:** the R GEMM over half the rows | 11k atoms 53.28 → 52.32 ms (−1.8%, untiled); at 97k also no R1 tiles (2–3%) and R memory 39 → 19.5 GB |
| K4 | **bounded, and near the ISA floor:** every transposing reduction replaced by one copy saves at most 8.6% at 11k | staging several edges does not cut ops: the in-group butterfly only reads each dual group's lower group, so every quad needs its own swap and 3 shuffle levels (about 5 ops per sum either way); merging pairs of quads before the butterfly saves about 3% of part G at most |
| K5 | **not pursued** (static count) | receiver part G is VPU-bound: 353 bundles, 247 arithmetic ops plus about 60 cross-lane moves, 26 NOPs; two edges per iteration would only share loads. Part A: 444 bundles, about 284 VPU ops |
| K6 | **probed, not pursued on the MME:** the R GEMM is bound by its fp32 output. **16-bit R storage misses the fp32 force gate** (16 November, #177; CPU emulation, MP-0 medium, 864 atoms, against fp64): R and dE/dR in fp16 4.1e-4 eV/Å and 3.6e-6 eV/atom, bf16 2.7e-3 eV/Å and 7.2e-5 eV/atom; fp16 R alone 2.0e-4 eV/Å, fp16 dE/dR alone 3.7e-4 eV/Å (fp32 storage 3.7e-8). The gate is 2e-4 eV/Å | [1M,64]×[64,1280]: fp32 3.40 ms, bf16 3.35 ms (2.8e-3 error), split bf16 ×3 3.55 ms (7e-6), ×6 3.62 ms (6e-7); emulation `bench/gaudi/r16_accuracy.py` |
| W1 | open: needs a distilled inner model (training, outside the engine); no small MP-0 model is available locally | DMTS reports 3.7–5.6× with MACE-OFF |
| W2 | **done:** batch neighbour lists on a thread pool (`build_graph`, all backends) and `compute_pipelined` (two model copies on two threads) | 108-atom structures: 2.49 ms one at a time before, 1.54 per structure in batches of 16, 0.94 with threaded lists, 0.65 pipelined |
| W3 | **done:** recipe disk cache, tuner count cache, atom-count buckets for batches | model load 22 → 5.1 s; first step at a known shape in a fresh process 181 → 102 ms (864 atoms); new random batches 78–92 → 24.6 ms (54 recipes compiled over 6 batches instead of 318–358) |
| W4 | open: needs halo hooks in `GaudiModel` and a transport (host-staged first); not useful while jobs get one card | |

## Where the time goes now

| Atoms (edges) | Step | What bounds it |
|---|---|---|
| 108 (9k) | 3.1–3.2 ms | **Host.** 102 launches from Python at 15–18 µs each (1.5–1.9 ms) plus 0.9 ms of neighbour list and graph prep; the card is idle about half the step |
| 864 (68k) | 6.9–7.4 ms | Host head 2.7 ms (neighbour list 1.4 ms) before the first launch, then about 4 ms of device work |
| 10,976 (868k) | 54–55 ms | Device (about 45 ms) plus a 6–8 ms host head |
| 97,556 (7.6M) | 0.449 s | Device: layer-2 receiver pass 158 ms, layer-2 forward 73 ms, symmetric contractions about 60 ms, Z receiver 36 ms; host head 62–73 ms |

The closest published comparator is Symmetrix-XL (Fu et al., arXiv:2610.01036): MACE-OMAT-0 medium,
fp32, A100, **6.15 µs per atom-step**. This backend runs MACE-MP-0 medium at 4.5 µs per atom-step at
97k atoms (0.437 s with K1). TurboMACE's own CUDA engine on an A100 takes 2.6–3.75 µs per atom-step
(gaudi.md). The structures and edge densities differ, so none of these is a like-for-like
comparison.

## New measurements behind the ideas

**P1. Launch plans: recording and replaying a step from C.** The runtime can now record every queued
launch, copy, event and synchronisation of a step (`tmg_rec_start` / `tmg_rec_stop`) and issue them
again in one call (`tmg_replay`), with the tensor bindings already resolved. The replayed step gives
bitwise the same forces (`build/gaudi/ideas/t_replay.py`). In the replayed step below, the host
neighbour list and graph prep are skipped and the inputs are unchanged:

| Atoms | Normal step (median) | Replayed step | Host issue during replay |
|---|---|---|---|
| 108 | 3.19 ms | 1.32 ms | 0.90 ms for 118 commands (7.6 µs each) |
| 864 | 6.98 ms | 4.05 ms | 1.10 ms for 124 commands (8.8 µs each) |
| 10,976 | 55.1 ms | 46.1 ms | |

A Python `rt.launch` costs 12–18 µs: ctypes, rebuilding the binding vector, a name lookup
(`synTensorRetrieveIds`) and `synLaunch`. From C the same launch costs 7.6–8.8 µs.

**P2. Device-side cost per recipe.** A long kernel was queued first, so that the host's issue time
hid behind it, followed by 50–200 trivial recipes. Each recipe added **1.3–4.7 µs** of device time
(`t_devlaunch.py`). At 108 atoms, the roughly 118 recipes therefore cost about 0.2–0.55 ms of the
1.3 ms the card needs.

**P3. Mixed-precision MACs on the TPC.** `v_bf16_mac_acc32_b` and `v_f16_mac_acc32_b` (bf16 or fp16
inputs, fp32 accumulators, 128 lanes) issue at the same rate as `v_f32_mac_b` (64 lanes). Measured
throughput per TPC: **150–170 G lane-MACs/s against 75–91 G** for fp32, so 7.2–8.1 against 3.6–4.4
TFLOPS over 24 TPCs (`t_mac.py`). There is also an fp8 `v_f8_mac_acc32`.

**P4. Symmetric contraction with the weights folded in (implemented, `GaudiModel(symcon_wf=True)`).**
See idea K1 below.

## Ideas, ranked by expected gain per unit of work

| # | Idea | Helps | Expected gain | Effort | Evidence |
|---|---|---|---|---|---|
| H1 | Launch plans (record once per graph bucket, replay from C) | ≤ 2k atoms | 108: 3.2 → about 2.2 ms with host prep, 1.3 ms without | small (done as an experiment) | P1 |
| H2 | Device-resident MD/relax with a Verlet skin: positions to edge vectors on the card, per-step live-edge lists, asynchronous neighbour rebuild | all sizes, in MD | 864: 7 → about 4 ms; 97k: −55 to −65 ms (−12 to −15%) | large (G3) | P1, host timelines |
| H3 | Whole step as one or two Synapse graphs | ≤ 1k atoms | 108: about 1 ms | medium to large | P2, Gaudi2 white paper |
| K1 | Symmetric contraction, weights-first (**done, default**) | ≥ 1k atoms | contraction −35%; step −2.7% at 11k, −3.3% at 97k | done | P4 |
| K2 | Symmetric contraction as an optimal product DAG (Kaliuzhnyi–Ortner) with a reverse pass; node pairs per coefficient load | ≥ 1k atoms | contraction another −20 to −40% | medium | counts below |
| K3 | Pair symmetry for the radial path (once per undirected pair) | ≥ 30k atoms | R memory halved (39 → 19.5 GB at 97k), so no R1 tiles; −2 to −4% | medium | E4 numbers |
| K4 | Lane reductions amortised over several edges (Z receiver, receiver part G) | ≥ 10k atoms | Z receiver −20 to −30%, part G −10 to −15% | medium, uncertain | gaudi.md E3 |
| K5 | Two edges per iteration in the split receiver parts (retry) | ≥ 10k atoms | uncertain | small | Lee et al. 2025 |
| K6 | Opt-in mixed precision: split-bf16 GEMMs on the MME; bf16 storage of R | ≥ 30k atoms | GEMM time and HBM traffic; accuracy must be measured | medium | P3, literature |
| W1 | Distilled multiple time stepping | MD (ns/day) | 3–5× in simulated time per wall second | large (model work) | Cattin et al. 2026 |
| W2 | Pipelining independent structures (relaxation batches, replicas, committees) | screening | step → max(host, device) | small to medium | timelines |
| W3 | Atom-count buckets and a recipe disk cache | screening, many sizes | removes 0.2–0.3 s per new size | small | E1, first-call times |
| W4 | Several cards (domain decomposition, `turbomace.dd` on Gaudi) | > 100k atoms | close to linear across a node's 8 cards | large | CUDA `dd/` |

### Host and launch path (small and medium systems)

**H1. Launch plans.** This is the HPU-graph and CUDA-graph idea: replay cuts host dispatch while the
device work stays the same (Habana, "Run Inference Using HPU Graphs"). TorchMD-Net 2.0 (Pelaez et al.,
*JCTC* 2024) captures its whole step, neighbour list included, behind fixed-capacity padded buffers
and reports up to 8.7× more steps per day for small molecules. The prerequisites are already in place
here: edge counts are padded to buckets, so recipes and buffer addresses stay fixed while a graph
changes inside its bucket, and every input goes up from persistent pinned buffers. A plan is valid
for one key (N, edge bucket, element set, radial paths, buffer generation).
- **Host prep still runs:** in `compute()`, record on the first call for a key and replay afterwards.
  The sender sort, which today overlaps the forward pass, must then finish before the replay starts;
  that costs about 0.1 ms at 864 atoms.
- **Host prep skipped:** the plan alone is the step, once H2 provides the geometry.
- **Rules:** replay must never run after a `Buffers.get` growth (it invalidates the key), and staged
  synchronous copies cannot be recorded (`tmg_rec_bad` counts them). The force and virial downloads
  use them today and must move to pinned asynchronous copies.

**H2. Device-resident MD and relaxation (G3).** Allegro's LAMMPS integration keeps positions and
neighbour lists on the GPU and pads input buffers by 5% to avoid reallocation (Musaelian et al., SC23,
arXiv:2304.10061). FeNNol (Plé et al., *JCP* 2024) uses a 2 Å skin and rebuilds every 80 steps. Zhang
and Guo (arXiv:2508.16086) build the neighbour list on the CPU while the GPU runs MD. For Gaudi:
- The neighbour list with a skin is built on the host only when the skin criterion trips. The
  existing rigorous rule (`neighbors.skin_bound`) carries over.
- One small TPC kernel per step forms vec, r, the spline row and t from positions and the stored
  (sender, receiver, image) arrays, and writes each receiver's **live-edge list** (r < r_max) with a
  per-chunk prefix sum. The conv kernels read edges through that list: one extra contiguous scalar
  load per edge. The radial and geometry kernels, which are cheap per edge, run over all skin edges.
  This keeps the skin's 16–40% extra edges out of the expensive conv kernels.
- An **asynchronous rebuild**: start the next list on host threads from positions k steps old, with
  the skin enlarged by the maximum displacement since then, so the search (32–46 ms at 97k) never
  blocks a step.
- **Gain:** the host head disappears from ordinary steps: 2.7 ms of 7 ms at 864 atoms and 62–73 ms of
  0.45 s at 97k. Together with H1 the 864-atom step is the replay's 4.05 ms. Verlet integration on
  the card is a few flat kernels.

**H3. One recipe per step.** The Gaudi2 white paper (Habana, 2023) says the graph compiler slices
operations so the MME and TPCs overlap, keeps activations in the 48 MB SRAM and runs "bubble-free
between kernels". The Core C++ 2024 talk on the Gaudi MLIR compiler (Mordechai and Paparo Bivas)
describes slicing and bundling that save kernel-to-kernel latency. Today the step is about 120
recipes, each with its own 1.3–4.7 µs device cost and 7.6+ µs host cost (P1, P2), and the compiler
overlaps the MME and TPC only inside the small groups `tmg_group` builds.
- **Plan:** build the forward and the backward each as one Synapse graph of custom nodes and GEMMs,
  with intermediates as non-persistent tensors (the compiler plans their memory) and graph inputs and
  outputs persistent.
- **Risks:**
  - compile time for about 60 nodes, which a recipe disk cache softens (E1 showed
    `synRecipeSerialize` replays in a fresh process);
  - kernel scalars baked into recipes;
  - the compiler may insert copies around custom kernels;
  - the no-overlap rule for persistent tensors.
- **Pay-off:** at 108 atoms the step would be close to the card's own 1 ms or less; for ≥ 10k atoms
  the compiler might overlap more GEMMs (linears, the dE/dh3 GEMMs) with TPC work.
- **First step:** compile the layer-1 forward chain (Z kernel, its GEMMs, linear, symmetric
  contraction) as one graph and compare it with the same work as separate recipes.
- **Probe (7 November, `tmg_probe_chain`, `build/gaudi/ideas/t_chain.py`).** A chain of n flat-add
  kernels, x_{i+1} = x_i + c, as one graph with non-persistent intermediates, against n recipes:

  | Elements (step size) | n | Separate recipes | One recipe |
  |---|---|---|---|
  | 55k (108 atoms × 128 × 4) | 40 | 10.9 µs per kernel | 3.1 µs |
  | 442k (864 atoms) | 40 | 11.2 µs | 5.6 µs |
  | 5.6M (11k atoms) | 40 | 36.1 µs | 33.5 µs |

  Results are correct, and 40 nodes compile in 3–7 ms. The separate figure includes Python issue;
  replay from C issues at 7.6 µs per command, so a one-recipe step should cut the small-system device
  time by about half again.
- **What a whole-step graph needs** (from the recorded plan): the creation parameters of every node
  (kept on `Node`, not kept today); one persistent section per buffer with tensors at offsets for the
  views (R1 tiles, element row ranges), since persistent tensors of one recipe must not overlap in
  different sections; control dependencies in recorded order for in-place accumulation (symcon
  parts, gradient adds); uploads before and downloads after the recipe (segments A/B become two
  recipes around the host's late work).

### Kernels (large systems)

**K1. Weights-first symmetric contraction (implemented today).** The current kernels form every
monomial, accumulate each term (M, m, k) with its scalar U value into one accumulator per (M, k), and
contract with W[s][k] at the end. Layer 1's L = 1 block has **1616 terms and 159 accumulators** per
node and 64-channel block, against **316 (M, m) pairs**; its L = 0 block has 293 terms against 94
pairs. Folding the weights into the coefficients on the host,
cw[s][(M, m)][u] = Σ_k U(M, m, k) W[s][k][u] (float64, once per model, 89 elements), leaves one vector
MAC per pair into at most 2L+1 register outputs. That is the order mace-torch and cuEquivariance use,
where the contraction takes the species index (NVIDIA cuEquivariance blog, 2024).

The per-element coefficient rows of a part sit in VLM, reloaded when the element changes. Nodes are
sorted by element, and the channel-block loop is outermost, so one part holds up to 150 rows of one
channel block. The forward keeps four independent partial chains per output. The backward forms
T_m = Σ_M g[M] cw[(M, m)] and updates dE/dx with explicit MACs, in an order that spreads consecutive
monomials over different components (`spread_order`); without that order and the explicit MACs it
had 5211 stall NOPs in 8751 bundles.

| Layer-1 contraction | Current | Weights-first |
|---|---|---|
| forward bundles (all parts) | 3701 | 1652 |
| backward bundles | 6122 | 3927 |
| forward, 10,976 atoms | 2.02 ms | 1.01 ms |
| backward, 10,976 atoms | 3.36 ms | 2.27 ms |
| layer 2, forward + backward | 0.79 ms | 0.72 ms |

At 10,976 atoms the A/B in one process gives a median step of 55.09 → 53.63 ms (−2.7%; best 54.33 →
52.30). At 97,556 atoms, in separate processes, the median is 0.459/0.464 → 0.444/0.447 s (−3.3%)
and the best 0.451 → 0.437 s (223k atom-steps/s). It is now the default; `symcon_wf=False` keeps the
per-term kernels. Accuracy is unchanged: 3.2e-8 eV/atom and 1.3e-6 eV/Å against the CPU engine, and 7e-7 eV/Å
from the current kernels. The layer-2 forward alone is slightly slower (0.214 → 0.247 ms: 94 VLM
loads against 28 register accumulators), so the choice could be made per block by bundle count.

**K2. Next for the contraction: an optimal product DAG and node pairs.** The weights-first forward
still has about 560 stall NOPs in 1652 bundles, and every degree-3 monomial costs a multiply as well
as its MAC.
- **Product DAG:** Kaliuzhnyi and Ortner (arXiv:2202.04140) build the correlation basis as a DAG in
  which each node is a product of two earlier nodes, so each costs one multiplication, with few
  auxiliary nodes; PACE (Lysogorskiy et al., *npj Comput. Mater.* 2021) evaluates ACE recursively the
  same way. For this model the 278 degree-3 monomials of the L = 1 block share 89 degree-2 prefixes,
  so the prefixes cost 89 multiplies and each monomial one more. A Horner-style emission folds that
  into the MAC: Σ_c cw x_a x_b x_c = Σ_(a,b) x_a x_b (Σ_c cw x_c), one MAC per pair plus one multiply
  per prefix.
- **Two nodes per coefficient load:** each VLM coefficient row then serves two MACs, which helps if
  the forward turns out bound by its load slot.
- **Fewer parts:** the backward's parts can be merged now that they are smaller (7 parts, each node
  reading x and G again).

**K3. Pair symmetry in the radial path.** *Ablation (7 November, `build/gaudi/ideas/t_k3.py`):* with the
R GEMM over half the rows, as pairs would give (wrong results, timing only), the 10,976-atom step is
52.32 against 53.28 ms (−1.8%). The edge vectors i→j and j→i are exact negations, so r, the spline
location, h3 and R would be bitwise the same and the results unchanged. The obstacle is the pairing
itself: the threaded search lists each pair from both ends, and finding each edge's reverse costs a
scan per edge. It fits the skin path (once per rebuild) or a search that emits half-lists. Every undirected pair appears as two edges with the same
r, so h3(r), R = h3 W and the spline location are identical, and Y(−u) = (−1)^l Y(u). Computing h3
and R once per pair halves the R GEMM (3.24 ns/edge on the MME), the hidden-layer kernels and R's
memory: 39 GB → 19.5 GB at 97k. Then R and dE/dR fit `r1_budget` untiled, which was worth 2–3% at 11k,
and systems of about 150k atoms fit on one card with R1. The conv kernels read R through a pair index
(one scalar load; R rows are 5 KB, far above the 256 B gather granularity that Lee et al.,
arXiv:2501.00210, found necessary for full gather bandwidth on Gaudi). The dE/dR side gains less,
because combining the two directions needs a pass over both rows. I found no MLIP paper that
quantifies this (the survey left it unverified), so it is an original but modest idea: about −2 to −4%
at 97k, and mainly a memory win.

**K4. Lane reductions amortised over edges.** *Ablation (7 November, `build/gaudi/ideas/t_k4.py`):* with
every transposing reduction replaced by one vector copy, which gives wrong results but shows what they
cost, the 10,976-atom step is 48.32 against 52.88 ms (−8.6%). That is the most any reduction scheme can
win there. The Z receiver kernel spends about 100 of its 150
vector ops per edge on the transposing reduction (16 dE/dY sums plus dE/dt), and receiver part G
reduces 16 sums per edge. Today's reduction shares work between four vectors at the dual-group
levels, about 5 ops per sum.
- **Idea:** stage the unreduced vectors of four edges in VLM. The load and store slots are idle in
  this VPU-bound kernel. Then run one wider transposing reduction whose group and lane levels are
  shared too.
- **Catch:** the TPC shuffle reads only the lower 8-lane group of each dual group, so the in-group
  levels need select masks. A count gives about 2–3 ops per sum at 64 sums, against 5.
- **Expected:** Z receiver −20 to −30% (−7 to −10 ms at 97k), part G −10 to −15%. Uncertain; build a
  compile-only bundle prototype first.

**K5. Two edges per iteration in the split receiver parts (not pursued, 7 November).** Static counts
show part G VPU-bound (353 bundles: 247 arithmetic ops plus about 60 cross-lane moves of the
reduction, 26 NOPs, 193 loads) and part A mostly so (444 bundles, about 284 VPU ops, 55 NOPs). A second
edge per iteration would share the U loads, not the arithmetic, so it cannot gain much; reducing VPU
work (K4) is the lever. Original note: Interleaving two edges lost when the
receiver pass was one kernel (1053 against 1016 bundles), because the doubled live state spilled.
Parts A (444 bundles) and G (353) now each carry about half the live values. Lee et al.
(arXiv:2501.00210) recommend unrolling ×4 on Gaudi to cover the 4-cycle latency. Worth a compile-only
retry of part G, which needs no harmonics and has the fewest live values.

**K6. Mixed precision as an opt-in mode (like the CUDA backend's `tf32`).** P3 shows the TPC doubles
its lane rate with bf16 or fp16 inputs and fp32 accumulation; the MME's bf16 peak is 432 TFLOPS
(Habana Gaudi 3 white paper, Gaudi2 column), against the 50–68 TFLOPS measured here for fp32.
- **Caution from the literature:** single-pass TF32 drifts in NVE and stalls relaxations near
  1e-3 eV/Å (Bhutani et al., NVIDIA blog on PET-MAD, 29 October 2026), and FeNNol saw reduced-precision
  matmuls fail energy conservation. Three-pass splits (TF32×3; bf16 with 3 parts and 6 products,
  Henry, Tang and Heinecke, ARITH 2019) reach fp32 accuracy, and Benoit (arXiv:2510.23621) found bf16
  linears with fp32 accumulation preserved NVT/NPT observables in MACE.
- **For this backend:**
  - the R and dE/dh3 GEMMs as split-bf16 MME GEMMs: one bf16 GEMM with K tripled,
    [A_hi A_hi A_lo]·[B_hi; B_lo; B_hi], is exactly the 3-product scheme and needs no extra launch.
    About 30 GB of fp32 GEMM work per step at 97k, mostly hidden today, so the gain is in contention
    and the unhidden 40%;
  - fp16 storage of R (fp32 accumulation) to halve the R1 kernels' 5 KB-per-edge reads.
- **Measure first:** 2000-step NVE energy drift and relaxation convergence. The conv kernels are
  latency-bound (vector unit busy in 35–40% of bundles), so do not expect the 2× of P3 there.
- **Probe (7 November, `build/gaudi/ideas/t_bf16gemm.py`, `tmg_gemm_dt`).** For the R GEMM shape,
  [2^20, 64] × [64, 1280], fp32 takes 3.40 ms (50.5 TFLOPS) with relative error 3e-7. bf16 inputs:
  3.35 ms, 2.8e-3. A 2-way split as one GEMM with K tripled: 3.55 ms, 7e-6. A 3-way split with six
  products: 3.62 ms, 6e-7, so it matches fp32 accuracy as Henry et al. report. None is faster: with
  K = 64 the GEMM is bound by writing its 5 KB-per-edge fp32 output (about 1.6 TB/s), not by the MME.
  Low-precision MME work does not pay for these shapes. Only a narrower *output* (R stored in
  fp16/bf16, which the conv kernels would also read in half the bytes) could, and that needs the
  accuracy checks above.

### Workflow level

**W1. Distilled multiple time stepping.** DMTS (Cattin et al., *JPCL* 17:1288, 2026) runs a distilled
3.5 Å model in the inner steps and the expensive model every 3–6 fs, for about 4× in homogeneous
systems; DMTS-NC with a MACE-OFF23 distillation gives 3.66–5.64× (Gouraud et al., *JCTC* 22:5957,
2026). This needs a second, small model trained on MP-0 medium outputs. The Gaudi side would be the
plans of H1 for both models in one process, and the inner model's steps are where launch overhead
matters most. This is the largest gain in simulated time per wall second, and it lies outside the
engine.

**W2. Pipelining independent structures.** For batched relaxations, replicas and committees, the
host head of structure k+1 (neighbour list, prep, sender sort) can run while the card works on
structure k. The step then costs max(host, device) instead of the sum: at 864 atoms 4 ms instead of
7. This needs two sets of graph buffers and plans, alternating.

**W3. Atom-count buckets and a recipe disk cache.** Recipes are per shape, so a new atom count
compiles about a dozen recipes (the first call at a new size is 0.23–0.3 s against a 3–55 ms step).
In screening many structures, pad N to buckets as edges are padded today (isolated pad nodes with no
edges, sliced out of the results), and serialise recipes to disk (`synRecipeSerialize`, E1).

**W4. Several cards.** The node has 8 Gaudi2 cards. `turbomace.dd` already decomposes one structure
over GPUs with halo exchanges per layer; a Gaudi port needs the halo hooks in `GaudiModel` and a
transport (host-staged first; Gaudi2's on-chip RoCE ports later). This becomes worthwhile above about
100k atoms, where the R buffers dominate memory.

### Considered and not recommended

- **SO(2) / eSCN convolutions** (Passaro and Zitnick, ICML 2023): O(L⁶) → O(L³) pays at high L. Here
  L ≤ 3 with 86 CG triples per channel, and the per-edge Wigner rotations of 40 output rows would cost
  about as much as the triples they remove.
- **Gaunt tensor products** (Luo, Chen and Krishnapriyan, ICLR 2024): not weight-compatible with a
  trained CG-based MACE.
- **Ozaki scheme II** (Ozaki, Uchino and Imamura, arXiv:2504.08009): needs integer GEMMs, which the
  Gaudi2 MME does not list.
- **The GEMM-free "streaming" reformulation** of Sobek / Symmetrix-XL (arXiv:2607.18074,
  2610.01036): its central idea, accumulating per receiver and never materialising messages, is what
  the TPC kernels already do. Its other half, recomputing radial factors in the backward instead of
  storing R, is the R0 path, which loses to R1 here because the MME computes R for free alongside TPC
  work.
- **Coefficient tables in the 48 MB SRAM:** tried for the spline table (gaudi.md E3 step 8), no gain.

## Suggested order

1. **H1 in `compute()`:** record the first call per key, then replay; move the force and virial
   downloads to pinned asynchronous copies. Small work, large gains below 2k atoms.
2. **K1:** on by default since this survey; choose the variant per block by bundle count (the layer-2
   forward alone is slightly faster with the per-term kernel).
3. **H2** (device geometry, live-edge lists, asynchronous skin rebuild), which makes H1 the whole MD
   step.
4. **K2 and K4** as compile-only bundle prototypes first (the bundle model predicts these kernels
   within a few per cent).
5. **H3** for the layer-1 forward chain as a probe of the graph compiler.
6. **K3**, then **K6** behind an opt-in flag with NVE-drift checks.

## References

- Habana Labs, *Intel Gaudi2 AI Accelerators White Paper* (2023); HL-225H datasheet (2023); Intel Gaudi
  TPC documentation v1.24 (docs.habana.ai).
- Y. Lee, J. Lim et al., "Debunking the CUDA Myth Towards GPU-based AI Systems", arXiv:2501.00210
  (ISCA 2025).
- S. Y. Lee et al., "FlashTP", ICML 2025 (PMLR 267:33143).
- V. Bharadwaj et al., "An Efficient Sparse Kernel Generator for O(3)-Equivariant Deep Networks",
  arXiv:2501.13986.
- M. Geiger et al., NVIDIA cuEquivariance blog (18 November 2024) and documentation.
- S. Passaro, C. L. Zitnick, "Reducing SO(3) Convolutions to SO(2)", ICML 2023.
- S. Luo, T. Chen, A. Krishnapriyan, "Gaunt Tensor Products", ICLR 2024.
- A. Musaelian et al., "Scaling the leading accuracy of deep equivariant models…", SC23,
  arXiv:2304.10061.
- C. W. Tan et al., arXiv:2504.16068; Chorošajev and Bény, "Sobek", arXiv:2607.18074; Fu et al.,
  "Symmetrix-XL", arXiv:2610.01036.
- A. Benoit, "Speeding Up MACE: Low-Precision Tricks", arXiv:2510.23621.
- Y. Lysogorskiy et al., "PACE", *npj Comput. Mater.* 7, 97 (2021); I. Kaliuzhnyi, C. Ortner,
  arXiv:2202.04140.
- G. Henry, P. T. P. Tang, A. Heinecke, ARITH 2019, arXiv:1904.06376; H. Ootomo, R. Yokota, *IJHPCA*
  (2022); K. Ozaki et al., arXiv:2504.08009.
- Bhutani et al., NVIDIA blog on tensor cores for MLIPs (29 October 2026); T. Plé et al., "FeNNol",
  *JCP* 161, 042502 (2024).
- R. P. Pelaez et al., "TorchMD-Net 2.0", *JCTC* (2024).
- Zhang and Guo, arXiv:2508.16086.
- Cattin et al., "Distilled multiple time-step", *JPCL* 17:1288 (2026); Gouraud et al., "DMTS-NC",
  *JCTC* 22:5957 (2026).
