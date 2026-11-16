# Gaudi2 backend: port notes and measurements

Status: **in development**. `turbomace.gaudi.GaudiModel` computes energies, forces, stress and
atomic energies of MACE-MP-0 medium, MACE-MH-1 and MACE-OFF23 small with the whole network on the card: geometry,
convs, symmetric contractions, linears, adds, activation, readout, dE/dvec, forces and virial. The
host builds the neighbour list and evaluates the element-only values once per element (see "Energy
and forces" below). `turbomace.load(..., device="hpu")` returns it ([user guide](../../docs/guide/gaudi.md)). This page also records
the environment, the de-risking experiments (E0–E4) and the decisions they drive. Every number here
is from physical Gaudi2 hardware unless marked otherwise.

## Energy and forces (G2)

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator

model = tm.load("build/gaudi/fixtures/mp0_medium.tmace", device="hpu", precision="fp32")  # a GaudiModel
res = model.compute(atoms)                    # as TurboMACE.compute: energy, forces, stress
res = model.compute([a, b, c], node_energy=True)  # a batch: one block-diagonal graph
atoms.calc = TurboMACECalculator(model)       # ASE, with the calculator's Verlet-skin list
```

`load(..., device="hpu")` needs `precision="fp32"` and the default spline options (it raises
`ValueError` otherwise). A single structure uses the runtime's threaded neighbour list; a batch
uses the native list per structure and `tmg_graph_prep_edges`, which groups arbitrary edges by
receiver (a stable counting sort). The ASE calculator passes its skin list the same way: edges at
or beyond r_max are placed at the last spline knot (t = 1), where the radial functions and their
slopes vanish, so they contribute nothing. The summation order within a receiver then differs from
the single-structure path, which changes results at float32 rounding level (2e-6 eV on 4222 eV).

Inside a Gaudi allocation, after `source scripts/cluster/sol_gaudi_env.sh` and
`bash bench/gaudi/build.sh`. Tests: `python -m pytest tests/backends/gaudi/test_gaudi.py` (marker `gaudi`;
skipped without a card, the runtime or the fixtures).

**What runs where.**
- **On the card,** fp32 TPC kernels generated per model:
  - both convs: forward, receiver pass and sender segment sum, with the radial functions
    evaluated from spline tables inside the kernels (the R0 path); the first conv, whose input
    depends only on the element, through its radial MLP's hidden layer instead (the Z path, see
    "Element-factorised first conv" below);
  - both symmetric contractions with the weights folded into the coupling coefficients per element
    (`symcon_wf=True`, the default since 7 November; see "Weights-first symmetric contraction" below):
    one vector MAC per (M, monomial) pair, the forward in parts of at most 150 pairs whose
    coefficient rows sit in VLM, the backward in parts of at most 64 monomials; each body loops over
    the 64-channel blocks at run time (see "Instruction-cache limit" below);
  - every linear as MME GEMMs, one per path; element-dependent linears as one GEMM per element
    present over its rows (the atoms are sorted by element, so each element's rows are
    contiguous); several paths into one output block summed by a flat TPC add;
  - adds, the activation (which also writes its local slope for the backward), the readout
    linears; the per-node energies are the only node values that come back to the host, where the
    energy is assembled in float64 (`energies` holds the per-atom values);
  - the backward pass: a reverse walk over the same device steps with gradient accumulation (flat
    adds) and constant seeds from the energy op.
  - the geometry (`gen_geom.py`): spherical harmonics from the edge vectors (64 edges per vector,
    closed-form polynomials of the unit vector), dE/dvec from the convs' per-edge dE/dY and dE/dt
    (G = Σ dE/dY_m ∇P_m, and u·G = Σ l_m Y_m dE/dY_m by Euler's theorem), and the forces and
    per-atom virial as fixed-order segment sums over the receiver CSR and the sender transpose
    (one vector load gathers an edge's three components; out-of-bounds lanes read zero);
  - the per-edge dE/dY and dE/dt never leave the card; built-in transposes turn them, the
    harmonics and the duplicated edge vectors into the layouts the kernels read.
- **On the host,** in float64:
  - the neighbour list, `tmg_neighbors` (threaded C in the runtime). The atoms are first sorted by
    element. It is the native list's algorithm (wrap, periodic images, bins of half the cutoff) and
    gives the native list's edge set, but builds only the image points inside the search box (the
    native list builds all 27N and discards most, serially), stores the points in bin order, and
    keeps each thread's edges in its own padded, persistent buffer. Per-chunk vectors in one array
    (the native layout) do not scale: their headers share cache lines and every `push_back` writes
    one. The full list comes grouped by its centre atom, so it is read with receiver = centre and
    the reversed pair vector: the same edge set, already in receiver order, so no sort is needed;
  - `tmg_graph_prep_last` (threaded, reading the search's buffers in place): edge vectors in
    float64 rounded once to float32, the spline interval and offset from r in float64, the receiver
    CSR and a stable counting-sort transpose by sender, written into pinned buffers and uploaded
    without staging. `TM_NL_TIMING=1` prints the neighbour search's phases;
  - values that depend only on the element (embedding, the first skip and up-projection), from the
    reference executor once per element set (cached; uploaded again only when the set changes),
    then gathered to node rows on the card (`gen_node.generate_gather`). Rebuilding them every call
    cost 5 ms, half of an 864-atom step.
- **No torch autograd** is involved; each step is one sequence of device launches (about 90) and
  three downloads (per-node energies, forces, per-node virial). Graph arrays go up as queued copies
  from pinned memory; the sender grouping (`tmg_sender_sort`) is computed on the host while the
  card runs the forward pass, and the energies are downloaded asynchronously so the backward is
  queued at once.
- **Transposes as GEMMs.** The built-in transpose node is slow for these shapes (23 ms for the
  two convs' [64, E] per-edge vectors at 97k atoms, 3 ms per [E, 6] array). A GEMM with a 0/1
  selection matrix, S^T gyr^T, picks the 16–17 lanes dE/dvec reads and transposes them in 2.4 ms;
  the others are src^T I (exact: one nonzero term per output).
- **Pieces:**
  - `cpp/src/gaudi/runtime.cpp`: a C API over libSynapse with a device, buffers, one recipe per
    kernel and shape, and an explicit shutdown;
  - `python/turbomace/gaudi/runtime.py`: ctypes, a TPC compile cache in `build/gaudi/kcache` (also
    the tuner's bundle counts, `tune.count_source`), a recipe disk cache in `build/gaudi/rcache`
    (see "Start-up caches" below), a
    recipe cache;
  - `gen_conv.py`, `gen_symcon.py`, `gen_geom.py`, `gen_node.py`: the kernel generators;
  - `tune.py`: choice of the receiver-pass order by bundle count;
  - `model.py`: `GaudiModel`.
- **Spline tables:** cubic Hermite fits of the exact radial MLP, 4096 intervals over [0, r_max],
  4.5e-8 relative with float32 coefficients.

**Accuracy** (MACE-MP-0 medium, fixtures from `python -m bench.gaudi_fixtures`, against the fp64
CPU engine; G2 targets 2e-5 eV/atom and 2e-4 eV/Å):

| Atoms (edges) | Energy per atom | Max force error |
|---|---|---|
| 108 (8,424), exact radial reference | 4.0e-8 eV | 9.0e-7 eV/Å |
| 864 (67,394), exact radial reference | 2.7e-8 eV | 6.8e-7 eV/Å |
| 10,976 (856,166), spline reference | 2.7e-8 eV | 1.1e-6 eV/Å |
| 97,556 (7.6M), spline reference | 2.5e-8 eV | 1.3e-6 eV/Å |

Stress agrees to 1e-9–6e-9 eV/Å³ and atomic energies to 1e-5 eV. Since the geometry and the
node-local ops moved to the card (7 November) the edge vectors, the forces and the linears are
float32: the energy error rose from 1e-8 to 2–4e-8 eV/atom and the force error from 2–4e-7 to
about 1e-6 eV/Å, still 200× inside the targets.

**Qualification on the card (11 November, issue #163, gaudi001 module 4).** Rotation (cluster, forces rotate
within 2e-5 eV/Å), periodic translation, a sheared triclinic Si cell and Si–O pairs at r_max ± 1e-3 and
± 1e-6 Å against the fp64 CPU engine (no jump at the cutoff) are tests in `tests/backends/gaudi`. NVE
through `turbomace.md` on the 864-atom fixture, 2 ps (velocity Verlet, 0.5 Å skin, 300 K start, about 330 K
mean): the conserved energy spans 1.13e-2 eV at 1 fs and 2.82e-3 eV at 0.5 fs (4.0×, the dt² of Verlet),
with linear drifts of 4.3e-4 and 1.2e-4 meV/atom/ps; 18.6 and 16.6 ms per step including about 95 skin
rebuilds (one every ~21 steps at 1 fs). Not yet run: the qualification set in `tests/qualification/`
(no HPU entry) and NVE beyond 2 ps.

Repeated calls are bitwise identical, and the host chunking does not change the results (1e-9).
**Resolved 16 November (#164): not bitwise reproducible across processes.** About one process in four got a result that
differs at float32 rounding level (864 atoms: 1e-10 relative in energy, forces 7.5e-7 → up to
9.8e-7 eV/Å against the CPU engine), the same for every call within that process. It is older than
7 November's changes (the session's starting commit 7f84e55 shows it too, 2 processes in 8), and it
is not the Python hash seed (fixed seeds still vary), the tuner's kernel choices (identical), buffer
addresses (shifting every allocation in one process changes nothing) or recipe compilation
(recompiling every recipe in one process changes nothing). A device read of memory nothing writes
(content random at allocation, then constant) would fit; not found yet.

*11 November (issue #164, gaudi001 module 4).* With the recipe disk cache warm, 12 of 12 processes now
agree bitwise (108 and 864 atoms): every process loads the same compiled recipes. With the cache off
(`TM_GAUDI_RCACHE=0`) 4 of 12 processes give one of four other 108-atom results (864 atoms agreed). The
recipe files of two agreeing processes differ byte for byte (serialisation is not deterministic), so they
were bisected by swapping files between per-process caches: one recipe, the `_to_rows` transpose GEMM
`gemm|9216|6|6|1|0` (the [6, E] edge arrays times I6), flips the result. In isolation that GEMM is exact
and writes nothing outside its output in 8 fresh compilations, and pinning every built-in GEMM to a
deterministic IEEE fp32 implementation (`synNodeSetDeterministic`, `synNodeTypeSetPrecision`, now always
on, no speed change) still leaves 2 of 12 processes different. Filling every new device buffer with a
value (`TM_GAUDI_POISON`, a debugging switch in `runtime.py`) changes the 108-atom result
deterministically (1e30 and 0 give two of the variants seen; NaN gives the usual result but makes the
864-atom result differ between two calls in one process), while poisoning the same named buffers from
`Buffers.get` (`TM_GAUDI_POISON_ONLY`) does not. So the result depends on memory contents or timing, not
on the GEMM's arithmetic, and the read value steers something like a work split (the results stay finite
and within float32 rounding). Next: per-kernel output dumps of a differing and an agreeing process
(debug mode, one recipe per op), starting with the consumers of `dV6` and the chunk tables.
`TM_GAUDI_RCACHE_LOG=1` prints each recipe's cache file, name and key.

*16 November (#164 resolved, gaudi002).* The cause was on the host, not the card.

- **How it was narrowed down.**
  - Within one cache-off process, a second eager model compiles no recipes, since it shares the first
    model's. Yet the first model kept a variant result in all its calls while the second gave the usual one.
    So the cause was state owned by the model.
  - Comparing every device buffer of the two models found the conv spline tables (`table`, uploaded once by
    `Buffers.put`) differing by up to 5e-4 in contiguous row ranges.
  - Earlier probes did not see this because they ran with a sync after every launch. Those runs never showed
    the variant (0 of 8), which hid the dependence on timing.
- **The cause.** `spline_table` evaluates the radial MLP with the torch reference executor. The first
  multi-threaded float64 `torch.sin` of a process sometimes returns values up to 6.8e-9 off (about 3e7 ulps) in
  one worker thread's row range. Later calls agree with numpy to 1e-16. The finite-difference slopes (d = 1e-6)
  then amplify that.
- **It is a torch bug, not a TurboMACE one** (torch 2.8.0+cpu, AVX-512, 18 threads; corrected 16 November).
  - Plain torch, with nothing else loaded, gets the first `sin` wrong in 3 of 12 fresh processes.
    Loading `turbomace._core`, OpenBLAS or libgomp first raises that to 7 of 12.
  - `cos`, `exp(-x)` and `sqrt` are affected too; `tanh`, `log` and `sigmoid` were not, in 12 processes each.
  - The bad rows are exactly one thread's share (241 of 4097). Even `sqrt` is then off by 3e-11 relative.
  - Pinning `ATEN_CPU_CAPABILITY` (avx512 or avx2) does not help.
  - Scripts: `build/gaudi/t_ops164.py`, `t_ops164b.py`, `t_sinrepro.py`.
- **Why the earlier clues pointed elsewhere.**
  - Compiling recipes cold changed the timing of the first evaluation. That is why a warm cache always agreed.
  - Poisoning device buffers moved only which variant appeared.
  - The swapped `_to_rows` GEMM recipe is exact (checked in variant processes).
- **The fix.** The Gaudi model evaluates its host tables (`spline_table`, `hidden_table`, species tables,
  `spline_error`) on one torch thread (`_one_torch_thread`). Load time is unchanged: 0.51 against 0.49 s on a
  shared node.
- **Checks.**
  - 12 of 12 cache-off processes agree with two models each.
  - In `build/gaudi/t_p164.py` (eager and planned, 108 and 864 atoms), 16 of 16 cache-off processes agree.
  - The regression test `test_host_tables_reproducible_across_processes` builds the first table in six fresh
    processes. The old code gave three different tables in six processes at 18 threads.

**Speed** (best of 3 steps after warm-up, energy + forces, fp32 on the card):

| Atoms (edges) | Step | Atom-steps/s | 6 November | A100 fp32, same size (estimate) |
|---|---|---|---|---|
| 108 (8,424), launch plans (fused) | 1.75 ms | 62k | | |
| 864 (67,394), Z path on layer 1, R1 on layer 2, launch plans (fused) | 5.34 ms | 162k | 0.173 s | about 4 ms |
| 10,976 (856,166), Z path on layer 1, R1 on layer 2 (split receiver pass), weights-first symcon (Horner) | 51.5 ms | 213k | 0.813 s | about 30–45 ms |
| 97,556 (7.6M), Z path on layer 1, R1 on layer 2 by tiles (split), weights-first symcon (Horner) | 0.427 s | 229k | 8.50 s | about 0.25–0.37 s |

Rows updated 7 November afternoon (job 685847, gaudi003, module 6, best of 7; medians 1.97, 5.70, 52.47,
431.6 ms) after the weights-first contraction (Horner forward and backward), launch plans fused into
recipes and the start-up caches. MD through the ASE calculator (velocity Verlet, 0.5 Å skin, live
edges), ms per step: 108 atoms 2.39, 864 atoms 7.79, 2,916 atoms 15.6, 97,556 atoms 446–460.
Reproduce with `python bench/gaudi/ef_steps.py` (one JSON line per fixture: errors, radial path
per conv, step times; 7 November, gaudi003, module 6, best of 6; a node shared with other jobs (load
average about 28 on 152 CPUs), so medians are 1–3% higher (3.10, 6.70, 55.9, 462 ms); at the start
of the day the same node gave 3.2 ms, 8.1 ms, 68.7 ms and 0.565 s). Under this load best times
of small systems vary by about 10% between runs (864 atoms: 6.3–7.2 ms), so compare variants by A/B
within one process (alternate them call by call and take medians), as for the sender upload below.

The A100 figures are MACE-OMAT-0 medium on SrTiO3 (`archive/PERF_NOTES-2026-10.md`): 4.86 ms at 1,080 atoms, a
batched-relaxation fit of 3 ms + 3.75 µs/atom, and 2.57 µs/atom for one 400k-atom structure.
**The Gaudi step is about 1.2–1.85× slower than the A100 at 10k–100k atoms** and about 1.6× at
864 atoms (20–35× on 6 November). The A100 figures are estimates from a different model and
structure (see above), so the ratios carry roughly ±30%. At 97,556 atoms (host timeline without extra
syncs) everything is queued 97 ms into the step and the card finishes at about
0.46 s. Before the first launch the host spends about 62–73 ms: neighbour search 40–46 ms (on this
shared node; 32 ms on an idle one), graph prep 9 ms, and the rest of `_graph`/`_upload`; the sender
sort and the R1 strided slots overlap the forward. Launch-synced kernel times (each inflated by about
0.4 ms): layer-2 receiver pass 158 ms (part A 94 ms over 16 tiles, part G 64 ms with the dE/dh3
GEMMs), layer-2 forward 73 ms, Z receiver 36 ms, Z forward 17 ms (carrying two R GEMM parts),
symmetric contractions about 60 ms, segment sum 7 ms, forces 6 ms, R1 hidden layer 10 ms. Note that
timing each launch on its own
(synchronising before and after) adds about 0.4 ms per launch: pipelined, a [10976, 128] × [128,
128] GEMM takes 11 µs, not the 0.48 ms such a profile shows.

How the 10,976-atom step came down (6 November):

| Change | Step |
|---|---|
| Convs on the card, everything else in the host reference executor (stage 1) | 87 s |
| Symmetric contractions on the card (stage 2) | 4.9 s |
| conv → linear → symcon fused on the card, linears on the MME; species-only ops folded; grouped elem_linear | 2.35 s |
| Per-edge dE/dY unpacked with a strided view instead of fancy indexing | 1.52 s |
| Host segments under plain autograd (no chunk recomputation up to 131,072 nodes) | 1.27 s |
| Closed-form spherical harmonics with an analytic gradient (`harmonics.py`) | 1.18 s |
| Per-edge gradients downloaded straight into pinned memory | 0.81–0.90 s |
| Geometry, dE/dvec, forces and virial on the card; host graph prep without sorts (7 November) | 0.41–0.52 s |
| Linears, element linears, adds, activation and readout on the card; device backward, no torch autograd | 0.163 s |
| Threaded neighbour list in the runtime, graph prep from its buffers | 0.123 s |
| Symmetric-contraction kernels under the instruction-cache limit | 0.082 s |
| Element-only tables cached; R1 on the 1280-column layer (`radial_path="auto"`) | 0.078 s |
| Transposes as GEMMs; sender sort during the forward; queued uploads | 0.072 s |
| R1 GEMMs inside conv kernel recipes (MME/TPC overlap); host threads by work | 0.068 s |
| Edge vectors from the neighbour search; weight rows in VLM; uploads on a second stream | 0.067 s |
| First conv element-factorised through the radial hidden layer (Z path) | 0.062 s |
| Layer-2 R1 receiver pass split into its dE/dR+P and dE/dY halves | 0.058 s |
| One queued GEMM per symmetric-contraction kernel (R GEMM parts spread over three kernels) | 0.055 s |
| Receiver part A with vector harmonics | 0.0545 s |
| R1 from 2^15 edges; sender array after the forward's first uploads (97k only) | 0.054 s |
| Weights-first symmetric contraction (job 685847; medians 55.1 → 53.6 ms in an A/B) | 0.0523 s |

Neighbour list at 97,556 atoms (7.6M edges, 18 hyperthreads = 9 cores): native 0.37–0.40 s
(0.60 s on one thread); `tmg_neighbors` 0.6 s on one thread, 0.032 s for the search on 18, 0.051 s
with images, bins and index. Before the per-thread buffers the same search took 0.25–0.35 s at any
thread count.

Geometry kernels at 97,556 atoms (7.6M edges, each timed alone): host graph prep 36 ms (it
replaced about 1.5 s of sorting and gathers), harmonics 0.6 ms, their transpose 1.1 ms, transposes
of both convs' per-edge gradients 22.6 ms, dE/dvec 0.8 ms, forces and virial 5.8 ms.

**Where the 97,556-atom step went on 6 November** (8.9 s, `build/gaudi/prof2.py`-style timers; every
row except the neighbour list and the kernels is gone now):

| Part | Time | What would remove it |
|---|---|---|
| Fused backward: kernels about 0.55 s, plus download, unpacking and float64 conversion of the per-edge dE/dY, dE/dt (1.95 GB per conv) | 2.15 s | dE/dvec on the card (geometry on the device) |
| Neighbour list and graph build (native, host; graph build single-threaded) | 1.90 s | parallel host build (G4) or a device neighbour list |
| Fused forward (kernels about 0.35 s, H upload) | 0.69 s | R1 path; tuned symmetric contraction |
| Host segments forward (linears, adds, readout, float64) | 0.59 s | linears, adds and readout on the card |
| Spherical harmonics forward | 0.56 s | geometry on the card |
| Graph uploads, autograd glue, geometry backward | about 3 s | geometry on the card |

**Gaudi kernel time in that step** (each kernel timed alone, 10,976 atoms, 856,166 edges): **98 ms**.
- conv0: forward 3.9 ms, receiver pass 8.8 ms;
- conv1: forward 11.8 ms, receiver pass 28.4 ms, segment sum 0.8 ms (convs together 53.7 ms,
  62.8 ns/edge as in E3);
- symmetric contraction, layer 1: forward 24.7 ms, backward 19.2 ms (5 parts), about 4 µs per atom;
- symmetric contraction, layer 2: forward 0.2 ms, backward 0.5 ms.

**R1 in the model (7 November).** `GaudiModel(..., radial_path=...)` runs the E4 R1 path: the last
hidden layer h3(r) from a 4096-interval Hermite spline (`hidden_table`,
`gen_conv.generate_radial_hidden`), R = h3 W on the matrix engine, the conv kernels with
precomputed R, dE/dR → dE/dh3 by the transposed GEMM and the hidden backward. That kernel leaves
16 edges' dE/dt per vector in reduction-lane order. With `strided=True` block b holds edges
k·nb + b instead of 16b + k, so a built-in transpose of its [64, nb] output gives contiguous runs of
nb edges that dE/dvec reads with vector loads (edges padded to a multiple of 1024). Its erow/et are
passed permuted (`tmg_strided_slots`), because scalar loads from 16 scattered addresses made the
kernel 70 ms instead of 1.2 ms at 856k edges; a first scalar kernel that reordered dE/dt cost 5 ms
per conv for the same reason.

Kernel times at 10,976 atoms (each launch synchronised): R0 68.7 ms, R1 on both convs 64.6 ms.
Layer 2 R0 = forward 12.0 + receiver pass 28.5; R1 = forward 8.2 + receiver pass 21.0 + GEMMs
2.8 + 3.0 + hidden kernels about 0.9. Layer 1 gains about 1 ms. Steps:

| Atoms | R0 | R1, both convs | R1, layer 2 only (`auto`) |
|---|---|---|---|
| 864 | 9.5–10.1 ms | 10.8–11.2 ms | R0 (under 2^18 edges) |
| 10,976 | 80.6–81.3 ms | 77.0–78.5 ms | 77.1–77.8 ms |
| 97,556 | 0.675–0.686 s | does not fit | R0 (layer 2 needs 78 GB); layer 1 alone 0.687–0.700 s |

R1 accuracy matches R0 (3e-8 eV/atom, 1e-6 eV/Å). The default `radial_path="auto"` takes R1 for
convs with at least 1024 radial columns from `GaudiModel.R1_MIN_EDGES` edges, while R and dE/dR fit
within `r1_budget`. That was 2^18 edges (R1 then won about 4% from roughly 4k to 30k atoms); since
the receiver pass is split (below) R1 wins from about 20k edges, so it is 2^15 (7 November, Z path
on layer 1: 108 atoms 3.02 ms R0 against 3.30 R1, 256 atoms 3.94 / 3.93, 500 atoms 5.45 / 5.13,
864 atoms 7.24 / 6.50). **MME/TPC overlap.** Two Synapse streams do not overlap at all (a 12 ms conv kernel and a 2.9 ms
GEMM: 15.0 ms on one stream or two; the device runs one recipe at a time). Inside one recipe the
graph compiler does overlap them: `tmg_group` builds a recipe of one custom kernel and up to two
independent GEMMs (kernel + GEMM 13.1 ms against 14.9 serial; kernel + 2 GEMMs 14.6 against 17.8,
so 55–60% of the GEMM time hidden, the rest lost to shared HBM bandwidth). Persistent tensors of
one recipe must not overlap in memory (Synapse rejects the launch: "Sections' validation
failure"). `GaudiModel.queue_gemm` / `launch_tpc` use this: R = h3 W of the R1 layer depends on the
geometry only, so it is queued before the forward and runs inside the layer-1 conv forward; its
dE/dh3 GEMM runs inside the layer-1 receiver pass, with the hidden backward queued after it. At
10,976 atoms this takes `auto` from 72 to 68.5 ms (R0: 75.2 ms).

**R1 at 100k atoms: dE/dR by tiles.** R and dE/dR for the 1280-column layer need 78 GB at 97,556
atoms. R is kept for every edge (39 GB) and only dE/dR is tiled: the receiver pass runs over 16
ranges of receiver chunks, writes dE/dR into one of two tile buffers (`gen_conv` `gr_offset`: rows
relative to the tile's first edge, read from an int32 tensor so recipes stay shape-only), and each
tile's dE/dh3 GEMM runs inside the next tile's receiver-pass recipe. Tensor base addresses must be
aligned: views at `chunks + 4 c0` fail Synapse's section validation, so each tile's chunk range
and first edge sit in 128-byte slots. `radial_path="auto"` tiles when R + dE/dR exceed `r1_budget`
(48 GB) but R + two tiles fit. 97,556 atoms: 0.584–0.594 s against 0.64–0.66 s for R0 (−9%);
10,976 atoms with tiles forced: 69.0–69.6 ms against 67.6 untiled.

**Element-factorised first conv (Z path, 7 November, `factorise=True`, the default).** The first
conv's input is the up-projected embedding, one `128x0e` block that depends only on the sender's
element s, and each of its four instructions copies one harmonic block (out[n][l][M] =
Σ_e R_l(r_e) h_s Y_{l²+M}(e), cg = 1). With R = h3 W (the R1 hidden layer, 64 wide) it factorises:

    out[n][l][M][c] = Σ_s Σ_j Z[n][l²+M][s][j] · W'_{s,l}[j][c],   W'_{s,l} = cg_l W[:, block l] ⊙ h_s
    Z[n][m][s][j]   = Σ_{e→n, elem(snd e)=s} Y_m(e) h3_j(r_e)

so per edge one 64-wide spline row and 16 vector MACs build Z (`gen_conv.generate_species_z`), and one
GEMM per out block (K = 64 P for P elements present, W' rebuilt once per element set) gives the conv
output. Backward: dZ = G W'^T (GEMMs), then per edge dE/dY_m = ⟨dZ[n][m][s], h3⟩ and dE/dt =
⟨Σ_m Y_m dZ[n][m][s], dh3/dt⟩ (`generate_species_z_recv`), written in the R0 receiver pass's lanes, so
dE/dvec reads it unchanged. It is exact: the numpy check on the 108-atom fixture gives the direct sum's
error (1e-8, from the spline), and the step agrees with R0 to float32 rounding (3e-8 eV/atom, 1e-6
eV/Å against the CPU engine). `species_z_rows` checks that a conv has this form; up to
`Z_MAX_ELEMENTS` = 12 elements (Z accumulators in VLM), otherwise and on the R1 path the conv stays R0.
Three things made the kernels fast (10,976 atoms, 3 elements, each kernel alone):
- **The sender's element per edge comes from the host.** `lsp[snd[e]]` on the card is a scattered
  scalar load: both kernels took about 15 ns/edge more. The graph prep writes `esp[e]` (the sender's
  local element) next to `snd` (`tmg_graph_prep_last` / `_edges`, `elem=`).
- **Harmonics as one vector load.** 16 scalar loads of Y per edge cost about 2.2 ns/edge (scalar global
  loads issue about one per 6 cycles; without them the forward ran at 2.2 instead of 4.4 ns/edge).
  `y_broadcast` loads the edge's 16 harmonics as one vector and broadcasts each to all lanes with one
  dual-group copy, one group swap and one shuffle per harmonic (`broadcast_patterns`); bitwise the same.
- **The next edge's spline rows are loaded ahead** (forward; the body is about 55 bundles): 4.74 →
  4.40 ns/edge with scalar harmonics.

| Kernel (868k edges) | R0 | Z path |
|---|---|---|
| layer-1 forward | 3.83 ms (4.5 ns/edge) | 1.90 ms (2.2 ns/edge) + GEMMs |
| layer-1 receiver pass | 8.84 ms (10.3 ns/edge) | 4.14 ms (4.8 ns/edge) + GEMMs |

The Z kernels still carry the layer-2 R1 GEMMs (launch_tpc), which they hide almost entirely.

**Instruction-cache limit (7 November).** The layer-1 symmetric contraction above was 26 ms
forward and 20 ms backward, 10× its static bundle count. A TPC kernel whose per-node loop body is
longer than about 2800 bundles (90 KB of code) runs 7–12× slower than its bundles predict, because the
body no longer fits the instruction cache:

| Kernel (10,976 atoms) | Body bundles | Predicted | Measured |
|---|---|---|---|
| backward part 1 | 2,822 | 0.76 ms | 0.77 ms |
| backward part 2 | 3,259 | 0.88 ms | 6.2 ms |
| backward part 3 | 3,895 | 1.05 ms | 12.4 ms |
| forward (both channel blocks unrolled) | 9,293 | 2.5 ms | 26.1 ms |

Every symmetric-contraction kernel now loops over the 64-channel blocks at run time (one copy of
the body) and is split so that each body stays below about 2000 bundles (`gen_symcon.BODY_BUDGET`,
`forward_parts`, `backward_parts`). Layer 1: forward 26.1 → 2.08 ms (3 + 2 parts of 333–1933
bundles), backward 20.0 → 3.22 ms (7 parts); layer 2: 0.31 and 0.64 ms. That is about 0.5 µs per
atom for the whole contraction, against about 0.14 µs on the A100. The conv kernels are below the
limit (the largest, the layer-2 receiver pass, is 1355 bundles). Any new generator must keep its
loop bodies under the limit too. Running the host segments in float32 changes nothing (4.56 s) and
loses an order of magnitude in accuracy (1e-7 eV/atom), so they stay float64. The fix is to keep
values on the card (next stages 1–2). The first
call at a new size compiles recipes (milliseconds each). A cold kernel cache compiles the
layer-1 symmetric-contraction kernels for about 25 s; later loads reuse `build/gaudi/kcache`.

**Second stream for copies.** Compute recipes never overlap across streams, but copies do: a
256 MB upload on stream 1 completely hides a 12 ms kernel on stream 0. From 2^20 edges the graph
arrays go up on stream 1 in the order the kernels need them, with events (`tmg_h2d_on`,
`tmg_record`, `tmg_wait`); smaller graphs keep one stream, where the events cost about 0.3 ms.
**Never free a device buffer that queued work may still use.** `Buffers.get` freed a buffer when it
grew; at 97k atoms the R1 tile table grows within the first call (1 tile, then 16) while its first
upload is still queued, the allocator gave its address to the next buffer, and every later copy on
stream 1 was dropped without an error (`sync` returned; the sender arrays on the card stayed zero and
garbage, so the segment sum looped over garbage ranges and never finished: a DFA "signal" dump with
`compute0` stuck on that recipe). It depended on timing, so the same step had passed before. A growing
buffer now waits for the card before it is freed (growth happens on first calls and size changes only).

**Changing graphs.** Recipes are compiled per tensor shape, so an exact edge count recompiled
about 12 of them whenever it changed (every MD step): +13 ms on a 9 ms step at 864 atoms, +4 ms
at 11k. The edge count is now padded to buckets (`GaudiModel.edge_bucket`: a multiple of
max(1024, 2^(floor(log2 E) − 5)), at most about 3% more). Pad edges sit beyond r_max at the last
spline knot with sender 0, and no CSR range or sender list includes them, so they never enter a
conv, segment sum or force sum. A rattled structure now reuses every recipe (9.2 ms against 22 ms
at 864 atoms). The sender sort must cover the real edges only: with the pads in, they joined atom
0's sender list and stale P rows from earlier calls corrupted its neighbours' forces (covered by
`test_padded_edges_do_not_leak_between_calls`).

**Limits.**
- Energy, forces, stress and atomic energies (`node_energy=True`); no per-atom virials in the
  result yet (the kernel computes them). `compute`, `compute_graph` and `compute_torch` (the batched
  drivers and torch-sim); structures without edges get one bucket of pad edges (11 November).
- No joint embeddings (charge, spin), no dispersion.
- MACE-MP-0-medium-class programs only: one radial op without element-dependent transforms,
  channel counts a multiple of 64, harmonics up to l = 3, no ZBL, density, embedding or
  attention ops.
- The fp32 tables need the device memory for `[E, …]` buffers; only R1's gradient buffers are tiled.
  *Measured 11 November (issue #176, `memory_report`, named buffers only):* 10,976 atoms (856k edges)
  17.2 GiB; 97,556 atoms (7.6M edges, R1 with 16 tiles) 84.8 GiB, mostly the layer-2 conv's R
  (36.9 GiB, 5 KB per edge) and P (14.8 GiB). Beyond R1's budget the automatic choice runs R0 (no stored
  R): 195,112 atoms (15.2M edges) take 70.9 GiB and 1.06 s per step (184k atom-steps/s); 390,224 atoms
  fail with `GaudiOutOfMemory`. So R1 serves up to about 110k atoms of this density and R0 up to an
  estimated 250k. A failed allocation now raises `GaudiOutOfMemory` (a `MemoryError`, which the batched
  drivers back off from); the model frees its workspaces (`release_workspace`) and later calls give
  bitwise the same results. Levers for larger systems: R once per undirected pair (K3, #175), P per R1
  tile, receiver tiles for R0's edge-sized buffers, several cards (#178).

**Next stages (towards G2 exit and G3):**
1. The conv receiver passes (the layer-2 one is still about 35% of the device time). Checked 7
   November: `-O3` gives the same schedules as `-O2`; emitting the two channel blocks' independent
   chains interleaved (order `lgroup2`, per-block dE/dY accumulators) spills in the fused layer-2
   pass (1868 bundles against 1013), but **split into two kernels it wins**: part "A" (the A[k][m1]
   chains, dE/dR and P; 490 bundles) and part "G" (dE/dY, which needs no harmonics; 353 bundles)
   have half the live values each. 17.8 against 20.9 ms at 868k edges (843 against 1013 bundles,
   the bundle model holds), 0.514 → 0.486 s at 97,556 atoms. `tune.best_backward_recv_r1` picks
   fused or split by total bundles; the split pass costs a second read of R and the sender rows.
   Each tile's dE/dh3 GEMM is queued after part A and rides in part G's recipe (G's arguments
   leave out gR: tensors of one recipe must not overlap, `gen_conv.recv_args`). Part A takes the
   edge's harmonics as one vector with lane broadcasts (`y_vec`, as the Z kernels): 10.85 → 8.97 ms
   at 868k edges, 444 bundles, bitwise the same (its 16 scalar loads also occupied the scalar unit). Next: the same
   split for the forward (364 bundles, about 196 vector ops: VLM accumulator round trips and MAC
   chains), splitting part A further, software-pipelining the reduction tail. Register
   accumulators for the forward kernels are already at their optimum (layer 1 spline 3.84 ms with
   none, 3.78 with 32; layer 2 R1 best with 4).
2. The host before the first launch (about 62–73 ms of 0.45 s at 97,556 atoms): the neighbour
   search (35–46 ms on a shared node), graph prep (9 ms) and the uploads the forward waits for (vec,
   erow, et, esp, rptr: 186 MB, about 20 ms at 9.4 GB/s). Done: snd (31 MB) goes after the forward's
   event with its own (`wait_snd`; the Z path and the R1 hidden layer do not read it), median
   456.4 → 452.2 ms in an A/B. Ideas: prep and upload in waves of receiver chunks so they overlap
   (needs a chunk range in `tmg_graph_prep_last` and its edge offsets); erow/et formed on the card
   from the edge vectors (62 MB less; with h = 3/2048 exact, t = (r − k h)/h loses nothing beyond
   float32 r, but the R1 backward's strided slots come from the host's float64 values, so both would
   have to move to the card to stay consistent); esp packed into a spare field.
3. The Z receiver kernel (4.8 ns/edge, 36 ms at 97k) is bound by its lane reduction (about 100 of
   150 vector ops); the layer-2 forward (364 bundles) by VLM accumulator round trips and its 16
   scalar harmonic loads (9.6 against 8.7 ns/edge without them; its CG·Y products are scalars, so the
   lane broadcast does not carry over directly).
   Tried 7 November and not kept: splitting the forward by output blocks (8% fewer bundles, but every
   part reloads the harmonics); splitting receiver part A further by harmonic block (529–588 bundles
   against 490); atoms ordered spatially within each element for the neighbour search (A/B in one
   process: 35.7 against 35.2 ms median at 97k; the fixtures are already in lattice order within an
   element).
4. Recipe disk cache; device-resident MD/relax drivers and torch-sim (G3).
5. The ranked list in [gaudi-ideas.md](gaudi-ideas.md) (7 November survey): launch plans in
   `compute()` first, then device-resident MD with live-edge lists.

**Weights-first symmetric contraction (7 November, round 5).** The per-term kernels accumulate each
term (M, m, k) with its scalar U value into one accumulator per (M, k) and contract with W[s][k] at
the end: layer 1's L = 1 block has 1616 terms and 159 accumulators per node and channel block against
316 (M, m) pairs (L = 0: 293 terms, 94 pairs). `gen_symcon.wf_table` folds the weights in on the host
(cw[s][(M, m)] = Σ_k U W[s][k], float64, every element of the model), so each pair is one vector MAC
into at most 2L+1 outputs held in four independent chains each. A part's coefficient rows for one
channel block sit in VLM and are reloaded when the element changes (the channel-block loop is
outermost). The backward forms T_m = Σ_M g[M] cw[(M, m)] and updates dE/dx with explicit MACs in an
order that spreads consecutive monomials over different components (`spread_order`; without it and
the explicit MACs 5211 of 8751 bundles were stall NOPs). Layer 1: forward 3701 → 1652 bundles, 2.02 →
1.01 ms at 10,976 atoms; backward 6122 → 3927 bundles, 3.36 → 2.27 ms; layer 2 0.79 → 0.72 ms. Steps:
median 55.1 → 53.6 ms at 10,976 atoms (A/B in one process), 0.459/0.464 → 0.444/0.447 s at 97,556
(separate processes, best 0.451 → 0.437 s). Accuracy unchanged (3.2e-8 eV/atom, 1.3e-6 eV/Å; 7e-7
eV/Å from the per-term kernels). `GaudiModel(..., symcon_wf=False)` runs the per-term kernels.
The forward emits degree-3 monomials in Horner form (`gen_symcon.WF_HORNER`): per degree-2 prefix
(a, b), o[M] += x_a x_b (Σ_c cw[(M, abc)] x_c), one MAC per pair instead of a product and a MAC. That
is 1652 → 1523 bundles for layer 1 and 352 → 281 for layer 2; at 10,976 atoms the forward takes
1.010 → 0.945 ms and 0.245 → 0.209 ms. More chains per output do not help (1600–1670 bundles from 1 to
4 chains; 8 spill out of VLM): the remaining stalls are spills and product latency. The backward follows the Horner form in reverse. Per prefix and output M it recomputes
s_M = Σ_c cw x_c, then forms dE/dpp = Σ_M g_M s_M with dx_a += dE/dpp x_b and dx_b += dE/dpp x_a, and per
pair dx_c += (g_M pp) cw. That is about 2 operations per pair plus 2|M| + 3 per prefix, against about 6
per monomial; the product rule over pp and s covers repeated components. Layer 1: 3927 → 2909 bundles,
2.269 → 1.757 ms at 10,976 atoms; layer 2: 723 → 643 bundles, 0.474 → 0.432 ms.

**Launch plans (7 November, `GaudiModel(plans=True)`, the default below `PLAN_MAX_EDGES` = 2^17
edges).** A step issues about 120 device commands. From Python each costs 12–18 µs (ctypes, a name
lookup in `synTensorRetrieveIds`, `synLaunch`), so steps of a few hundred atoms were bound by the host.
The runtime records the commands a step queues (launches with their bound tensors, copies, events,
synchronisations: `Runtime.record_start` / `record_stop`, C `tmg_rec_*`) and issues them again from C
(`Runtime.replay`, 7.6–8.8 µs per command; staged copies cannot be recorded, so the small per-step
uploads and the force/virial downloads are queued copies through pinned memory now).
- **Plan key** (`_plan_key`): the runtime's allocation generation (any allocation or free changes
  addresses), the graph sizes and chunk counts, the element ranges, the radial paths and R1 tiles, and
  the element set whose tables are on the card.
- **Recording:** the first step for a key records two segments: A (uploads, geometry, forward) and B
  (late uploads, backward, forces), split where the host does its late work (sender sort, R1 strided
  slots).
- **Replay:** later steps run the host path with the device commands dropped (`Runtime.dry`; staged
  copies still run, because they fill constant buffers on first use), replay A, do the late host work
  while the card runs A, then replay B. A different sender chunk count (rare) falls back to the normal
  path.
- **Correctness:** results are bitwise those of the normal path (`test_launch_plans_bitwise`: rattled
  geometries, element-set and size changes, the ASE skin list).
- **Speed:** A/B medians 108 atoms 3.49 → 2.60 ms, 864 atoms 7.5 → 6.5 ms; 2,916 atoms +1.5% and 6,912
  +1%, where the card bounds the step, hence the threshold.

**Fused plan segments (7 November, `GaudiModel.fuse_plans`, default on).** `tmg_plan_fuse` rebuilds a
run of recorded launches as one Synapse graph:
- **Nodes:** every launch's nodes (each `Graph` records its tensors and nodes) are added in recorded
  order, each control-dependent on the previous one.
- **Tensors:** they are bound to their recorded addresses through one persistent section per buffer
  (tensors at offsets), with a new tensor per write, because a graph tensor has one producer. A read of
  memory written earlier in another shape of the same size gets a logical `reshape` from the producer,
  because the compiler's memory-coherence check counts only data edges.
- **Copies:** uploads move before the recipe and downloads after it when no launch in between touches
  their memory.

The compiler refuses some runs: in segment B several GEMMs write row blocks of one buffer that a kernel
then reads whole, and joining them with reshape/concat/slice nodes ran into overlapping partial writes.
`Runtime.plan_fuse_greedy` therefore fuses greedily, taking from each launch the longest run that
compiles (binary search on the run's end). Segment A becomes one recipe (about 50 launches) and segment
B three (53–56 launches), in about 0.3 s, so a key is fused only once it has been replayed `FUSE_AFTER`
= 2 times. Results are bitwise those of the normal path (the plan and skin tests run with it). A/B
medians: 108 atoms 2.47 → 1.81 ms, 864 atoms 6.52 → 6.06 ms.

**Batches of small structures (7 November).** `compute([a, b, ...])` was bound by its host graph build:
`build_graph` ran the native neighbour list of each structure in turn (11.8 of 23.3 ms for 16 structures
of 108 atoms). The native list releases the GIL, so batches of structures up to 4096 atoms now build
their lists on a thread pool (`neighbors._batch_lists`; shared by every backend): 9.4 → 1.6 ms for the
lists, a batch of 16 in 15.2 ms, that is 0.94 ms per 108-atom structure (1.78 ms one at a time with
fused plans, 2.49 before).

**Atom-count buckets for batches (7 November, `GaudiModel.node_buckets`, default "batch").** Recipes are
compiled per shape, so every batch with new atom counts compiled about 60 recipes. Batched graphs now
pad each element's block to `node_bucket` atoms (a multiple of 2^(floor(log2 n) − 2), at most 25% more)
with isolated nodes: no edges, removed from the results (`_pad_nodes`, `_node_sel`). Results are
bitwise the same. For 6 new random mixed batches of 230–490 atoms without the disk cache, a new batch
takes 24.6 ms against 78–92 ms, compiling 54 recipes in all against 318–358. `node_buckets=True` pads
single graphs from given edges too; single structures and skin lists are never padded, since their
size is fixed.

**Pipelined batches (7 November, `GaudiModel.compute_pipelined(batches)`).** A batch of small structures
is bound by its host work, so a second copy of the model (own buffers, same program) takes every other
batch on a second thread, and one batch's host work overlaps the other's card time. The runtime keeps
dry mode (Python, thread-local) and command recording (C, `thread_local`) per thread, and serialises
node creation (a lock, and a mutex around the C registries). Results are bitwise those of `compute`, in
order (`test_compute_pipelined`). 24 batches of 16 structures of 108 atoms: 0.90 → 0.65 ms per
structure.

**Skin lists: stored grouping and live edges (7 November).** The ASE calculator keeps a Verlet-skin list
whose graph `version` changes only on a rebuild. `_graph_edges_host` groups a new version once (receiver
CSR, sender grouping, element order) into private arrays (`_topo`). Every call then computes the
geometry in that order:
- **Live edges (`live_edges`, the default).** `tmg_graph_live` (threaded) keeps only the edges inside
  r_max, filters the stored receiver CSR and sender grouping (relative order kept, as a stable sort of
  the live edges would give) and writes them to the pinned graph arrays. The skin's outer edges
  contribute nothing but cost kernel time: about 27% more edges at a 0.5 Å skin and MP-0's 6 Å cutoff.
  Forces agree with keeping every edge to 5e-7 eV/Å; the last spline knot's float32 values are not
  exactly zero (`test_skin_live_edges`).
- **All edges (`live_edges = False`).** `tmg_graph_vec` recomputes only vectors and spline locations.
  The trajectory is bitwise that of a full graph prep every step (`test_skin_topology_reuse_bitwise`).

ASE velocity Verlet, ms per step, with launch plans where they apply:

| Atoms | Live edges | All edges, grouping reused | Grouped every step |
|---|---|---|---|
| 864 | 7.63 | 8.06 | 8.85 |
| 2,916 | 17.92 | 20.45 | 22.23 |

At 97,556 atoms (8.4M listed, 7.6M live edges) an MD step took 645–773 ms at first: the skin builder
rebuilt its int32 index arrays and Cartesian shifts every call (80 ms; now made once per list,
`SkinGraphBuilder`, all backends) and `tmg_graph_live` read the shifts, receivers and senders through the
stored permutation (random 24-byte gathers: 48 + 95 ms). With them stored in the grouped order (the
shifts re-permuted only when their array changes, that is with the cell) the two phases take 8 + 29 ms.
The MD step is now 458–463 ms (`_step` 381 ms, host graph 56 ms, skin check 3 ms), against 437 ms for
a fresh `compute()` that pays its 62–73 ms neighbour search every call. The next gain at this size is
the geometry on the card: the per-step uploads of vectors and spline locations (152 MB) and the host
pass would become a positions upload (2.3 MB).

`GaudiModel.reuse_topology = False` regroups every step.

**Start-up caches (7 November).** A new process used to spend 22 s building a `GaudiModel`, 17 s of it
in the tuner compiling about 32 receiver-pass variants with `tpc-clang -S` only to count their bundles.
Those counts are now cached by a hash of the compiler version, flags and source next to the kernel
objects (`TM_GAUDI_KCACHE`, default `build/gaudi/kcache`): model load 22 → 5.1 s, mostly device
acquisition (3 s).

The first step at each new graph shape compiles about 60–70 recipes (1.3–2.7 ms each; 88–188 ms per
call at 108–864 atoms). The runtime keeps a recipe disk cache (`TM_GAUDI_RCACHE`, a directory, default
`build/gaudi/rcache`; `0` turns it off): each recipe is stored under a hash of its creation parameters
and the driver version, and later processes read it back with `synRecipeDeSerialize` (0.7 ms against
about 2 ms to compile; kernel binaries travel inside recipes). For the 864-atom fixture in a fresh
process the first step is 102 ms warm against 181 ms without the cache, with bitwise the same results.
Writing a recipe to scratch costs about 18 ms, so files are written by a background thread (drained
before recipes are destroyed); a cold cache costs the first call 292 ms instead of 1.46 s when the
writes were inline. `Runtime.rcache_stats()` reports hits, misses and times. The key holds parameter values, not their meaning, so it is salted with the bytes of the glue library and of the runtime library (FNV-1a of each file, #152): any rebuild that changes either starts a new cache, and old entries can be deleted. A fixed tag (`tmg-rcache-3`) remains for format changes.

**Recipe prefetch (11 November, #166).** The fourth call of a plan key fuses its two segments into recipes; with a
warm cache that meant reading four recipe files at that call (0.9-3.8 ms each, up to 25 ms when the scratch file
system is busy: call 4 at 864 atoms took 14-177 ms against a 5.8 ms step). Each plan memo (`plan-<hash>-2.json`)
now also lists the cache files of its fused recipes, and recording a new key starts reading them
(`Runtime.plan_prefetch`: the memos on a Python thread, the recipes with `synRecipeDeSerialize` on a runtime
thread, `tmg_rcache_prefetch`); `rcache_load` takes a prefetched handle, waiting for one in flight. Fresh process,
warm cache: 864 atoms call 4 8.3 ms (1.45x the step, all calls after the first within 2x); 108 atoms call 4 4.6-5.0
ms (was 7.5) and call 2 4.2 ms, still 3.6-4x the 1.26 ms step: there the rest is Python work of plan recording and
fusion (about 2 ms each), not file reads.

**Fuse on ready (12 November, #166).** On a slow day for scratch (BeeGFS 95% full, about 80 ms per recipe file) the
prefetch started at call 2 had not landed by call 4, which then waited 326 ms at 108 atoms. A key now replays its
unfused plan (under 2x the fused step) until its prefetch has landed (`Runtime.prefetch_ready`: memos read, and
`tmg_rcache_pending()` is 0), then fuses; after `FUSE_WAIT_MAX` = 64 replays it fuses anyway, and without a memo
(cold cache) it fuses at call 4 as before. Memos are kept in memory once read: re-reading the memo at fusion cost
another 1 ms. Fresh process, warm cache (gaudi003): 864 atoms fuses at call 4, 6.9-7.9 ms (1.3-1.5x the 5.5 ms step);
108 atoms fuses at call 6, 2.6 ms (2.0x the 1.28 ms step; it was 4.1 ms with the memo re-read). The one call left above 2x
was call 2 at 108 atoms (4.2-4.7 ms), the eager step that records the plan: 106 separate launches. Call 1 recorded too,
but its plan was discarded because of the first uploads' staged copies (fixed on 16 November, below).

**First call recorded, background fusion (16 November, #166, gaudi002).** Call 1's plan was discarded for
two reasons:

- **Constant uploads.** `Buffers.put` fills constants on first use with staged copies. They now go through
  `tmg_h2d_const`, which does not mark the recording bad. A replay needs no copy: the contents stay on the
  card, and the host repeats the upload, even in dry mode, whenever they change. The plan key holds the
  element set that decides them.
- **Buffers growing mid-step.** Linear and segment-sum outputs are sized per block. A growth while recording
  now keeps the old allocation (`Runtime.defer_free`, owned by the plan key, freed with it and without
  advancing `gen`). Any other free while recording spoils the plan. Before, a growth during a call-2 recording
  went unnoticed and left recorded launches pointing at freed memory.

The fusion itself took about 1.3 ms of host work at 108 atoms with prefetched recipes (0.73 + 0.59 ms), more
than segment B runs on the card, so it could not hide behind the step. It now runs on a thread
(`fuse_async`). Fresh process, warm cache:

- 108 atoms: calls 2–5 take 2.0–2.5 ms, all within 1.92–1.95× the 1.28 ms step. Before, call 2 was 4.2–4.7 ms
  (3.3–3.7×) and the fusing call 2.6–3.0 ms.
- 864 atoms: within 1.10–1.18×.

With a cold cache the fusion compile (about 0.3 s) runs in the background, and the key replays unfused until
it lands.

A background fusion also no longer waits for the recipe prefetch before it starts. Its thread waits for the
reads, so the main thread loses nothing, while the in-place path keeps the wait.

- **Why.** Benchmark cases of about 40 calls (warm-up 4, then 7 × 5) sometimes never reached the 64-replay limit
  while scratch was slow. molecule-e2e then measured 1.28–1.38 ms unfused, against 0.60–0.67 ms fused, in 3 of 6
  full runs.
- **Result at 108 atoms.** Fusion starts at call 3 instead of 5–6. The worst call after the first is 1.75–1.80×
  the step, against 2.09–2.45× with sync fusion in the same window.

**3% gate** (`bench/configs/gaudi2.json`, gaudi002, shared node; base 7d37598 against `gaudi_dev` at 49dc446,
built and run alternately). The archived baseline is incomparable since the `main` merge changed the runner.

- Second full run: six cases within ±3%, five of them equal or faster (batch16 −5.4%).
- The two cases flagged in single runs did not hold up in alternating A/B:
  - bulk-10648-graph: base 44.5 and 44.0 ms, candidate 44.3 and 40.5 ms;
  - bulk-1728-e2e: 8 processes of the base gave 7.49–7.88 ms and 12 of the candidate 7.40–7.90 ms.
- Per-process spread on the shared node is about 13% (6.8 or 7.6 ms for the same code), so single runs mislead.
- A plan recorded in call 1 has the same commands as one recorded later (64 + 63).

**Model coverage (11 November, #187-#189, #158-#162).** The generators and `GaudiModel` now take the
program features of MACE-MH-1 and MACE-OFF23: correlation orders 2-4 (`gen_symcon` reads the width from the
block), hidden irreps up to l = 2, any number of layers, agnostic contractions (per-element copies of the
shared weights), hidden widths below 64 (zero-padded), mixed multiplicities (blocks laid back to back),
NonLinear gate blocks (`gen_node.generate_gate`), linear biases, element-pair radial functions (Agnesi and
Soft transforms; one spline table per ordered element pair, stacked, each edge's row offset by its pair; R0
path only), and on the host in float64 the density normalisation (rho per node; the device scales rows by
1/(a rho + b) and returns per-row sums for dE/drho) and ZBL. All host terms meet in one dE/dr per edge.
Channel counts that are not a multiple of 64 are zero-padded at load (`pad_channels`, exact: the CPU engine
gives bitwise the same results on the padded program). Padding covers every value the kernels read in 64-lane
blocks (conv and symcon inputs and outputs) and every value a GEMM addresses at an offset (per-element rows of an
element-dependent linear, blocks after the first): Synapse rejects a tensor base that is not 128-byte aligned
("Sections' validation failure"), so a 16-channel skip connection failed at its third element's rows (11 x 16 x 4
bytes) while 96 channels happen to stay aligned. The test matrix (`tests/backends/gaudi/test_gaudi_variants.py`)
runs every synthetic variant at its own width and at 64 channels against the fp64 CPU engine, with a gate of
3x the CPU fp32 engine's error for random-weight models that are themselves float32-sensitive.

Joint (charge/spin) embeddings (`node_input`): the host evaluates `turbomace.embedding.joint_embedding` per call
in `_upload` into a pinned buffer that the forward pass copies to the card (so replayed plans see new features),
padded nodes and channels zero. Wide convs: the receiver pass keeps one U vector (256 B) per term and 64-channel
block in VLM: 16 terms for l = 0 inputs, 187 for l <= 2 inputs up to lmax 3. A 1024-channel conv (MACE-OMOL-0
extra large, first layer) needs 256 of them (64 KB) and fails to compile ("Too many vector spills"), and its
128-channel l <= 2 convs need 374. `split_wide_convs` runs such a conv as channel groups (the budget is 192
vectors): the producing linear is sliced by output columns, each group's radial columns are made contiguous by
permuting the radial group's last layer, and the consuming linear is sliced by input rows and summed with an
add. Exact up to summation order (1e-15 on the CPU engine). MACE-OMOL-0 extra large then runs on the card:
2e-7 eV/atom and 3e-6 eV/Å on neutral, charged and open-shell molecules. It is slow: water boxes of 192, 1,536 and 12,288
atoms take 15, 107 and 928 ms per call (13-14k atom-steps/s). At 1,536 atoms about 80 ms is the card (three
layers of 1024-channel contractions with L <= 2 outputs, and l <= 2 convs in 64-channel groups) and the rest is
host work: the density columns (now evaluated once per call and shared by rho and dE/drho, with the per-pair spline
rows cached per element set) and the joint embedding (cached by feature values) took 48 ms per call before.

MACE-OFF23 small speed (water boxes, warm calls): 192 atoms 1.35 ms, 1,536 atoms 5.05 ms, 12,288 atoms 21.0 ms,
98,304 atoms 150 ms (655k atom-steps/s; r_max 4.5 Å, so fewer neighbours than MP-0 at 6 Å).

MACE-MH-1 (omat_pbe): 2e-7 eV/atom and 3e-6 eV/Å; 404 atoms 8.1 ms, 1,812 atoms 28.2 ms, 7,212 atoms 110 ms
per call (66k atom-steps/s, against 306k for MP-0 medium; 117 ms before the density columns were shared within a
call). The host terms are the rest of the gap: rho, the per-pair spline gathers and ZBL. MACE-OFF23 small (96 channels run as 128):
4e-8 eV/atom and 4e-6 eV/Å.

Two launch-plan rules came out of this:

- Host work whose result a recorded command reads must run in `_upload`, which a replayed call reruns in
  dry mode. `_run` (the forward pass) does not run on replay. The density scale 1/den was computed in the
  node_div forward, so replayed calls copied the recorded call's scale. MH-1 forces were off by 4e-3 to
  1e-2 eV/Å from the third call of a new geometry on, though correct when the same frame repeated
  (`_node_div_host` now does it in `_upload`).
- No kernel may update a tensor in place. The graph compiler sees an in-place tensor only as an input, and
  fused plan segments drop the write. The linear bias add made results 0.66 eV/atom off from the fourth call
  (the first fused one). It now writes a separate output. The same holds for the input/output split
  (`n_in`) of every launch: the gate backward had declared one input as an output.

**Speed-up ideas.** [gaudi-ideas.md](gaudi-ideas.md) ranks the next ideas (launch plans,
device-resident MD with live-edge lists, one recipe per step, symmetric-contraction DAGs, pair
symmetry, amortised lane reductions, opt-in mixed precision, multiple time stepping) with the probes
and literature behind them.

## Environment (ASU Sol)

- **Nodes:** `gaudi` partition. Each node is Rocky Linux 9.8 with 8× HL-225 (Gaudi2, 96 GB HBM2E).
- **Habana stack:** driver and SDK 1.24.2. The SDK provides
  `/usr/include/habanalabs/synapse_api.h` and `tpc_kernel_lib_interface.h`, `libSynapse.so`,
  `libtpc_kernels.so`, and `tpc-clang` 2.7.33 from the `habanalabs-tools` rpm.
- **No PyTorch-HPU bridge on the host.** The backend uses only the native Synapse C API and
  custom TPC kernels.
- **Requesting a card:** `salloc -p gaudi -q public -N1 -n1 --gpus=1 -c 18 -t 4:00:00`, then
  `source scripts/cluster/sol_gaudi_env.sh`. That script:
  - sets `LD_LIBRARY_PATH` so the environment's libstdc++ comes first;
  - moves `HABANA_LOGS` to scratch;
  - reports the assigned card.
- **Selecting the card.** Slurm's `SLURM_JOB_GPUS` lists `/dev/accel/accelK` minors, while the
  runtime acquires cards by module id (`/sys/class/accel/accelK/device/module_id`). The two
  numberings differ (accel6 is module 1 on gaudi002), and so does the hl-smi index. All 8 cards
  are visible to every job, so a process must never assume module 0.
- **Python environment.** `module load mamba/latest` fails on the Gaudi nodes. Build the
  environment with `PATH=/packages/apps/mamba/2.9.0/bin:$PATH bash build_tools/create_env.sh`.
  It takes 11 min with 18 cores.
- **libstdc++ load order.** Without `LD_LIBRARY_PATH`, importing torch before turbomace loads
  the system libstdc++ (GCC 11). `_core` then fails with `GLIBCXX_3.4.31 not found`.
- **Batch runs.** `sbatch scripts/cluster/sol_gaudi.slurm` runs the experiments below as stages
  (`GAUDI_STAGES=build,smoke,e1py,e3,e4`, 1 h, one card). It writes JSON to `build/gaudi/results/` with
  the job, node, card module id and SDK version, so a run needs no interactive allocation.

## Experiments

Sources are in `bench/gaudi/`; build them with `bench/gaudi/build.sh` (it uses the system compilers
even with the environment sourced). E0 to the E3 forward are from job 326463 on gaudi002, module 1;
the E3 backward and E4 are from job 592775 on gaudi001, module 4.

### E0: runtime and MME

- **GEMM accuracy.** fp32 GEMMs with `syn_type_single` are IEEE: the relative error against
  float64 is 3e-7 to 9e-7.
- **GEMM throughput:**

  | Shape | TFLOPS |
  |---|---|
  | `[262144,128]×[128,128]` | 67.6 |
  | `[393216,64]×[64,1280]` | 50.3 |
  | `[393216,1280]×[1280,64]` | 53.7 |

- **Other data types.** `syn_type_tf32` is 2.7e-4 off and barely faster. Both `tf32` and
  `hb_float` give wrong results (relative error 1.36) for `[E,64]×[64,1280]`, so they are not
  used.
- **Compile and launch.** Single-node graphs compile in milliseconds. Launch plus sync is 31 µs;
  pipelined launches cost 7 µs each.
- **Host transfers.** Pinned H2D is 9.4 GB/s and D2H 10.6 GB/s. A 4 KiB copy plus sync takes
  16 µs. This makes O(E) per-step transfers costly at millions of edges: `[E,4]` up and `[E,3]`
  down cost about 17 ms per step at 6M edges.
- **Determinism.** Repeated launches are bitwise identical.

### E1: custom TPC kernels

- **Basic route works.** A glue library that exports `GetKernelGuids`, `InstantiateTpcKernel`,
  `GetShapeInference` and `GetLibVersion` is prepended to `GC_KERNEL_PATH`. Its kernel runs
  inside a GEMM → custom → GEMM graph with relative error 3.6e-7 against float64.
- **Load order.** The host process `dlopen`s the glue library before `synInitialize`, so the
  graph compiler and the host share one instance and one ELF registry.
- **Runtime-registered kernels.** An ELF registered at run time and selected by a variant key in
  the node's user params gives bitwise the same results as the embedded one. This is the route
  for model-specialised kernels compiled at load time with tpc-clang.
- **Recipe serialisation.** A recipe written with `synRecipeSerialize` replays in a fresh process
  with no glue library: kernel binaries travel inside the recipe, so a disk cache works.
- **No C++ runtime in the glue.** The glue libraries depend only on libc, so they cannot clash
  with whichever libstdc++ the process has loaded.
- **Inside Python with torch loaded** (`bench/gaudi/e1_python.py PROGRAM`). `run_node.cpp` built as a
  shared library with the conda toolchain runs the E3 conv forward graph in a Python process that
  has already imported torch and turbomace. The output is bitwise identical to the standalone run
  and only conda's libstdc++ (6.0.36) is mapped. The conda linker needs
  `-Wl,-rpath-link,/usr/lib/habanalabs:/usr/lib64:/lib64` to resolve libSynapse's own
  dependencies; with that, a `_gaudi` extension can be built like `_core`.

### E2: TPC memory access

| Pattern | Result |
|---|---|
| Contiguous copy, 1 GiB each way | 1.29 TB/s read+write |
| Row gather by scalar index (`s_i32_ld_g`), 256 B / 512 B / 1 KB / 2 KB rows | 0.53 / 0.67 / 0.98 / 1.92 ns per row (up to 2.1 TB/s) |
| Spline rows, 1280 columns × 4 coefficients per edge, one 64-column block per index-space member | 24 ns/edge (0.85 TB/s), latency bound |
| Same, interleaved `[row][block][4][64]` layout | 24 ns/edge (layout is not the limit) |
| Same, one member covers all 20 blocks of its edges (block count a compile-time constant) | **9.0 ns/edge (2.27 TB/s)** |
| Row and t formed from r on the scalar unit, one block per member | 36 ns/edge (longer dependency chain) |

**Decisions:**
- **Kernel shape.** An index-space member owns a chunk of edges and loops over all channel and
  radial-column blocks with compile-time trip counts. That keeps enough independent loads in
  flight to reach near-peak HBM bandwidth. Model-specialised kernels are the main path.
- **Per-edge interval data.** Spline row and t are computed once per edge per step by a small
  edge kernel and read with scalar loads.
- **Float-to-int conversion.** `(int)x` rounds to nearest on TPC. Interval location must correct
  it to floor.
- **Radial path.** The fused spline path (R0) evaluates 1280 columns in about 9 ns/edge. That is
  close to the estimate for the low-rank MME path (R1: GEMM at 3.3 ns/edge plus writing and
  re-reading R), and R0 needs no `[E, n_out]` buffers. R0 is the default candidate; E4 compares
  them inside the real conv kernels.

### E3: conv forward kernel

**Tools:**
- `python/turbomace/gaudi/gen_conv.py` (in `bench/gaudi/` until 6 November) generates a model-specialised TPC-C conv forward kernel from an
  exported `conv` op. It implements the design that won the sweep below:
  - CG coefficients, block offsets and trip counts are compile-time constants;
  - one index-space member per receiver chunk covers every instruction and both 64-channel
    blocks;
  - output accumulators live in VLM, optionally the first few in registers (`--reg-acc`);
  - per edge, the sender, spline interval, t and harmonics are loaded once and the `CG·Y`
    products formed per instruction; each pair is one explicit vector-scalar MAC;
  - every coordinate is a loop-variant base plus an immediate;
  - the next edge's scalars are prefetched; with precomputed R also its sender rows and first R
    rows (`--no-prefetch` turns this off).
- `bench/gaudi/e3_conv.py PROGRAM --radial spline|input` builds the graph (`--graph
  random|lattice`), runs the kernel through `bench/gaudi/run_node` and checks it against a float64
  numpy reference. It writes into a temporary directory unless `--keep` is given.
- The variants that lost (the groups design, ablation switches, SRAM auxiliary table, several
  edges per iteration) are in the history: `git show 6b3dd07:bench/gaudi/gen_conv.py`. The steps
  in the sweep table refer to that version.

**Results, MACE-MP-0 medium layer 2** (10 instructions, 86 triples, 40 output rows, C=128):
- **Correct:** maximum relative error 4.0e-7 to 5.9e-7 against float64, in every variant.
- **Current generator,** 10k atoms × 60 neighbours (600k edges):
  - `--radial spline`: **13.9 ns/edge** (15.1 without prefetch);
  - `--radial input --reg-acc 4`: **9.6 ns/edge** (10.2 with `--reg-acc 8 --no-prefetch`).
- **Groups design, register budget** (historical, step 0): with 2 groups × 2 channel blocks the
  budget of 21 is best. 16 gives 29.1 ns/edge, 28 gives 22.0, and a single spilling group 29.0.
  The number of receiver chunks (96–1536) makes no difference in either design.

**TPC calibration.** `bench/gaudi/tpc/e2_clock.c` runs independent vector MACs on every TPC.
Exactly 24 TPCs run in parallel (a 25th index-space member doubles the time), and each issues
about **1.07 G MACs/s** in this loop. (This was first read as bundles per second. The E3 backward
section shows the real rate is about 1.7 G bundles/s per TPC, so 1 ns/edge is about 41 bundles. The
floors below that use 25.7 G bundles/s are about 1.6× too high.)

**Compiler findings:**
- tpc-clang does not contract `a*b + c` into `mac`, even with `-ffp-contract=fast`. The
  generators emit `v_f32_mac_b(x, scalar, acc, 0, 1, 0)` explicitly.
- `-O3` takes over 150 s to compile, which is too slow for load-time specialisation. `-O2` takes
  0.3–0.5 s.
- `-mllvm -enable-loop-swp-pass`, `-enable-pipeliner` and `-enable-tpc-machine-unroll-and-jam` do
  not change these loops.
- Local-memory (VLM) arrays need file scope (`__local__ float64 acc[n];` outside `main`).
- If a load coordinate has a constant part per load (for example `ct[0] = col; ct[1] = j`), the
  compiler hoists each one out of the loop, runs out of index registers and reloads them from
  scalar local memory on every iteration. Writing every coordinate as a loop-variant base plus an
  immediate avoids this.
- Straight-line bodies with more than about 40 live vectors spill heavily. Interleaving two or
  more edges per iteration is therefore slower in every design tried.

**Speed-up sweep, systematic** (flags as in commit 6b3dd07). MACE-MP-0 medium layer 2, 10k atoms ×
60 neighbours (600k edges), random senders. Every variant is checked against float64 on a 2k-atom
graph (relative error 4.7e-7 to 5.1e-7).

| Step | Variant | ns/edge |
|---|---|---|
| 0 | groups design, register budget 21, compiler `mul` + `add` | 22.3 |
| 1 | explicit vector-scalar MACs | 20.4 |
| 2 | TPC software-pipelining and unroll-and-jam compiler options | 20.5 |
| 3 | rotate next-edge scalars (groups design) | 20.4 |
| 4 | **one member per receiver chunk over all instructions and both channel blocks, output accumulators in VLM** (`--design vlm`) | 15.0 |
| 5 | `CG·Y` products formed per instruction | 16.3 |
| 6 | **2D table `[64, n_int·n_blocks·4]`**: coordinates are base plus immediate, removing 80 scalar reloads per edge (`--table2d`) | 14.1 |
| 7 | + rotate next-edge sender, interval and t | 13.8 |
| 8 | table as an SRAM, or HBM, glue auxiliary tensor; table half the size | 14.2 |
| 9 | **precomputed R** (the R1 path; 20 instead of 80 global loads per edge, `--radial-input`) | 10.5 |
| 10 | + 2, 3 or 4 edges per iteration (`--design vlm2 --edges-per-iter`) | 14.3–33.9 (spline: 29.9–287) |
| 11 | + prefetch the next edge's sender rows and first R rows across the loop (`--prefetch`) | 10.1 |
| 12 | precomputed R, first 8 accumulator vectors in registers (`--reg-acc 8`; 16 gives 10.1, 22 gives 12.1) | 9.7 |
| 13 | precomputed R, 4 register accumulators + prefetch | **9.6** |
| – | spline kernel with register accumulators (8 or 16) | 14.8 |
| – | spatially sorted lattice graph (`--graph lattice`, 9261 atoms) instead of random senders | unchanged (10.5 / 14.2) |

**Ablations** (groups design, step 1; each removes one access class, so results are wrong):

| Removed | Saving (ns/edge) |
|---|---|
| Y scalar loads | 7.0 |
| spline loads | 8.5 |
| sender index | 3.8 |
| interval and t (rows spread over the table) | 4.8 |
| sender rows | 0.8 |
| all loads (pure compute) | down to 3.7 |

A constant spline row instead makes every TPC hit the same addresses and costs 120 ns/edge.

**Where it stands.** Best so far: **13.8 ns/edge for the fused spline kernel and 9.6 ns/edge with
precomputed R**, against 22.3 at the start (1.6× and 2.3×). Sender locality makes no difference,
so random graphs are representative.
- **Spline kernel (step 7):** 260 bundles per edge, a 10.1 ns/edge issue floor at 25.7 G bundles/s,
  against 13.8 measured. It moves 22 KB per edge, about 1.6 TB/s.
- **Precomputed-R kernel (step 11):** 144 bundles per edge, a 5.6 ns/edge floor, against 10.1
  measured. Its load slot is saturated: 98 VLM loads (80 accumulators plus spills), 28 tensor
  loads and 17 scalar loads in 144 bundles. The vector unit holds 152 pair MACs and 44
  sender×R products; the scalar unit holds the `CG·Y` products, index set-up and addresses.
- **R1 is not cheaper in total yet.** It also needs the matrix-engine GEMM (`[E,64]×[64,1280]`,
  3.3 ns/edge from E0) and an `[E,1280]` R buffer (5 KB/edge). Counting the GEMM, the two paths
  are close, unless the graph compiler overlaps the R GEMMs with other layers' TPC work (E4: it does).

**Edge-block staging (tried 6 November, loses about 2×).** Per block of B edges of a receiver, the
sender rows are gathered into VLM once. Each (instruction, channel block) then loops over the
block with its output rows in register accumulators, which are added into VLM once per block
(`generate_forward_blocked`, `e3_conv.py --block B [--unroll 2]`, in the history:
`git show e6f19e0:bench/gaudi/gen_conv.py`). Correct to 2e-7.

| Variant (600k edges) | Spline | Precomputed R |
|---|---|---|
| per-edge kernel (current) | 13.9 | 9.6 |
| blocked, edge scalars re-read from HBM in every inner loop | 131–245 | 187–198 |
| blocked, edge scalars staged in SLM, B = 4 / 8 | 31.5 / 30.6 | 17.6 / 16.4 |
| same, two edges per inner iteration, B = 8 / 16 | 38.2 / 38.4 | 19.0 / 18.7 |

Global scalar loads inside short inner loops expose their full latency: the per-edge kernel hides
them with the next-edge prefetch. Even with SLM staging, the 20 inner loops (20–55 bundles each)
cost about 700 bundles per edge, against 364 for the fused per-edge body. Their accumulator chains
and per-iteration set-up no longer overlap, and that costs more than the 80 VLM accumulator loads
and stores they save.

**Next structural options:**
1. Some output accumulators held in registers.
2. Y formed from the unit vector on the scalar unit (fewer scalar loads; the scalar unit is busy).
3. Measure on spatially sorted graphs (real structures) rather than random senders.

### E3: conv backward kernels

**Design.** Two kernels, both generated from the exported op (`gen_conv.generate_backward_recv`,
`generate_segment_sum`), checked by `bench/gaudi/e3_conv_bwd.py` (same options as `e3_conv.py`
plus `--no-sender-grad` and `--order`).
- **Receiver pass,** one index-space member per receiver chunk as in the forward. With g = dE/dout
  of the receiver, `U[k][m1][m] = Σ_M cg · g[M]` depends only on the receiver, so it is formed once
  per receiver into VLM (76 terms × 2 channel blocks for layer 2, 38 KB). Per edge,
  `A[k][m1] = Σ_m Y[m] U[k][m1][m]`, then dE/dY[m] += ⟨R_k h[m1], U[k][m1][m]⟩,
  dE/dR_k = Σ_m1 h[m1] A[k][m1] and the edge's share of dE/dH, `P[m1] = Σ_k R_k A[k][m1]`. That is
  two vector MACs per (k, m1, m) term instead of a product, a MAC and a lane reduction per CG pair.
  The spline path chains dE/dR_k to dE/dt with the cubic's slope; the R1 path stores dE/dR
  (`[64, E·20]`) for the matrix engine instead. The 17 per-edge lane sums (16 harmonics and dE/dt)
  leave as one vector per edge.
- **Segment sum,** one member per chunk of senders: dE/dH[s] = Σ P[e] over the sender's edges
  (transpose CSR, fixed order, no atomics). P is `[64, E·8]` with an edge's 8 vectors contiguous
  (2 KB per edge, 1.2 GB at 600k edges).
- Layer 1's input depends only on species, so it runs the receiver pass without P or a segment sum.

**Results, MACE-MP-0 medium** (10k atoms × 60 neighbours, random senders, 600k edges):

| Kernel | ns/edge |
|---|---|
| Layer-2 receiver pass, fused spline, `--order chain` | 46.7 |
| Layer-2 receiver pass, fused spline, `--order ilp` | 37.2 |
| Layer-2 receiver pass, precomputed R (stores dE/dR), `chain` / `ilp` | 30.8 / 32.5 |
| Same without P (`--no-sender-grad`), spline / precomputed R | 38.6 / 24.7 |
| Layer-2 segment sum (2 KB per edge, about 2.1 TB/s) | **0.96** |
| Layer-1 receiver pass, fused spline, no P | 14.8 |
| **Tuned** (`--order auto`, see below): layer-2 receiver pass, spline / precomputed R | **33.06 / 24.32** |
| **Tuned**: layer-1 receiver pass, spline / precomputed R | **10.31 / 6.87** |

**Tuned by static bundle count** (`--order auto`, `bundles.best_backward_recv`). The best emission
differs by layer and radial path, so the harness compiles every order (`chain`, `ilp`, `lgroup`)
in both reduction styles (six compiles, about 6 s) and keeps the fewest bundles:

| Kernel | chain | ilp | lgroup | Chosen | Measured |
|---|---|---|---|---|---|
| layer 2, spline | 1804 / 1946 | **1355** / 1532 | 1829 / 1775 | ilp, interleaved | 33.06 |
| layer 2, precomputed R | 1343 / 1297 | 1345 / 1369 | **1016** / 1114 | lgroup, interleaved | 24.32 |
| layer 1, spline | 668 / 613 | 675 / 611 | 330 / **327** | lgroup, by quad | 10.31 |
| layer 1, precomputed R | 255 / **251** | 255 / 251 | 309 / 299 | chain, by quad | 6.87 |

(bundles with the reduction interleaved / by quad)

- **`lgroup`:** every instruction reads one harmonic block, so dE/dY[m] only receives terms from
  instructions of m's block. Working through the blocks one at a time keeps at most 7 dE/dY
  accumulators live instead of 16. Sender rows are staged in VLM and P is flushed to VLM per block.
  It needs `volatile` on the U table: otherwise tpc-clang hoists the U loads, spills a second copy
  of U and runs out of VLM.
- **Interleaved reduction:** emitting the four quads' reduction chains level by level, rather than
  quad by quad, removes about 180 bundles in layer 2. The quad-by-quad tail was about 330
  bundles, two thirds of them NOPs. In layer 1 the extra live values cost spills, so it is a
  choice, not a default.
- The bundle model holds for the tuned layer-2 kernels (32.9 and 24.7 predicted). It undershoots
  the small layer-1 spline kernel (7.9 predicted, 10.3 measured), where the per-receiver U set-up
  outside the edge loop weighs more.

- **Correct:** dE/dY, dE/dt, dE/dR, P and dE/dH are within 1.1e-7 to 2.2e-7 (relative to the
  largest value) of float64 in every variant, layer 1 included. A spatially sorted lattice graph
  gives the same times.
- Layer 2 forward plus backward on the spline path is about 13.9 + 37.2 + 1.0 = **52 ns/edge**
  (48 after the tuning below), so 6M edges (100k atoms) cost about 0.3 s per step for this conv
  alone.
- **Where the time goes.** In `chain` order, 1047 of the 1946 bundles in the edge loop are stall
  NOPs behind MAC dependency chains: tpc-clang does not interleave the independent A chains.
  Emitting them round-robin (`ilp`) removes about a fifth of the time. The vector work (about
  520 vector ops per edge with the reductions) would take about 13 ns/edge if the vector unit
  issued in every bundle.

**Cross-lane findings (used by the receiver pass):**
- `v_f32_reduce_add` broadcasts the sum to every lane and costs about 8 bundles at full
  throughput, but it reads its shuffle patterns through `lookup` instructions. That forces the
  compiler's **16 KB small-VLM mode**, so a 38 KB table does not compile. With
  `-mllvm --enable-small-vlm-opt` it compiles, but the results are wrong as soon as spills reach
  the lookup tables' area. Do not use it in kernels with large VLM data.
- `v_f32_mov_dual_group_all_b(a, mask, s0, s1, s2, s3, write, income, 1, 0)` sets destination dual
  group (DG, 16 lanes) j to `a`'s DG s_j where `write` (`SW_WR_LOWER_GROUPj|SW_WR_UPPER_GROUPj`)
  enables it, else `income`. `v_f32_mov_group_b` with `SW_GROUP0_EN|SW_GROUP1_EN|SW_DUAL_GROUPj_EN`
  swaps the two 8-lane groups of each DG.
- `v_f32_shuffle_b(a, p, 0, income, 1, 0)` gives lane i the lane `p[4i] & 7` of the **lower** group
  of i's DG (bit 7 marks it valid). That suffices for an in-group butterfly once both groups of a
  DG hold the same values.
- `gen_conv.transposing_reduction` folds quads of vectors together at the two DG levels, then runs
  one group swap and three shuffles per quad: about 80 vector ops for 16 sums instead of 16
  reductions (136 bundles), and no lookup tables. Output lane of input i: `16·(i%4) + i//4`.

**Static bundles predict the time.** Over six receiver-pass variants (both radial paths, with
and without P, `chain`/`ilp`), the bundle count of the edge loop predicts the measured time
within 3% at **0.0243 ns/edge per bundle**. The count is the largest basic block of
`tpc-clang -O2 -S`, stall NOPs included. At 24 TPCs that is about **1.7 G bundles/s per TPC**.
The forward kernel fits too (526 bundles: 12.8 ns/edge predicted, 13.9 measured). The E2 clock
kernel's 1.07 G per TPC counts MACs per second, and that loop schedules 16 MACs in 30 bundles.
So the issue floors quoted above with 25.7 G bundles/s are about 1.6× too high: 1 ns/edge is
about 41 bundles, not 26. This gives a compile-only loop for kernel tuning: generate, compile
with `-S`, count bundles (`python bench/gaudi/bundles.py kernel.c`).

**Schedule of the receiver pass** (layer 2, bundles per edge; vector ops are about 520):

| Variant | Bundles | Stall NOPs | VLM loads | Note |
|---|---|---|---|---|
| spline + P, `chain` | 1946 | 1047 | 126 | A chains finish one at a time |
| spline + P, `ilp` | 1532 | 586 | 147 | |
| R1 + P, `chain` / `ilp` | 1297 / 1369 | 500 / 558 | 286 | R rows loaded early and spilled to VLM |
| `skew`: instruction k+1's A chains before k's consumers | R1: 1346 | 530 | 285 | spline: runs out of VLM spill space |

- tpc-clang hoists the loop-invariant U loads out of the edge loop. It cannot keep them in
  registers, so it spills them to VLM and reloads them. The load count does not grow, but the
  spill area takes another copy of U. That is why the spline `skew` variant overflows the 80 KB
  of VLM.
- With the vector unit busy in about 35–40% of bundles, the receiver pass is latency- and
  register-bound. Reordering the source alone does not fix this.

**Next options for the receiver pass:**
1. ~~Two edges of the same receiver per iteration.~~ Tried on top of `lgroup` (each U load serves
   both edges, 2×7 dE/dY accumulators, an odd last edge computed twice). It is correct, but there
   is no gain: R1 1053 bundles per edge (25.42 ns/edge measured) against 1016 (24.32); spline 1621
   against 1355 for `ilp`. The doubled live state costs what the shared U loads save. Not kept.
2. Software-pipeline the per-edge reduction tail into the next edge.
3. Fold dY/dvec into the kernel (3 sums instead of 16), if the dE/dvec kernel is merged in.
4. ~~Tune the forward kernel by bundle count.~~ Tried: the spline forward is partly bandwidth bound
   (22 KB of table rows per edge, about 1.6 TB/s), so the bundle model misleads there. Layer 2
   with `--reg-acc 8 --no-prefetch` (507 bundles against 526) measures 14.58 ns/edge against
   13.94. Only layer-1 R1 gains: `--reg-acc 16` 3.14 against 3.39 with `--reg-acc 4`.

### E4: radial path R0 against R1

`bench/gaudi/e4_radial.py PROGRAM` times both paths' conv kernels (the same kernels and inputs as
E3) and the R1 matrix-engine GEMMs alone. It also runs each R1 kernel with its GEMM as two
independent nodes of one graph. R1 evaluates the 64-wide last hidden layer from a spline and forms
R = h3 × W on the MME; the backward maps dE/dR back with the transposed GEMM.

**MME and TPC run at the same time.** The layer-2 R1 forward kernel takes 9.65 ns/edge alone and
9.84 with an independent `[E,64]×[64,1280]` GEMM (3.24 ns/edge alone) in the same graph. The
receiver pass takes 32.49 alone and 32.52 with the `[E,1280]×[1280,64]` GEMM (3.05). The graph
compiler overlaps them without being asked, and the HBM traffic of the GEMM (5 KB per edge) does
not slow the TPC kernel.

**Per conv, forward + receiver pass + segment sum** (MP-0 medium, 600k edges, ns/edge):

| Layer | R0 (fused spline) | R1, GEMMs serial | R1, GEMMs overlapped |
|---|---|---|---|
| 2 (1280 columns) | 13.9 + 37.2 + 1.0 = **52.1** | 49.4 | **43.3** |
| 1 (512 columns, no sender pass) | 4.5 + 14.8 = **19.3** | 12.7 | **10.2** |
| Both | 71.4 | 62.1 | **53.5** |
| Both, receiver passes tuned (`--order auto`) | 13.9 + 33.1 + 1.0 + 4.5 + 10.3 = **62.8** | 54.0 | 9.8 + 24.3 + 1.0 + 3.4 + 6.9 = **45.4** |
| Same, with R1's hidden-layer kernels (2 × (0.67 + 0.55)) | 62.8 | 56.4 | **47.8** |

**R1's own TPC kernels** (`gen_conv.generate_radial_hidden`, `bench/gaudi/e4_r1_radial.py`; both
correct to 1.2e-7). The forward evaluates the 64-wide hidden layer h3 from a spline and writes it as
the GEMM's `[E, 64]` input. The backward forms dE/dt = ⟨dE/dh3, dh3/dt⟩, lane-reduced 16 edges at a
time. Both are memory-latency bound, not issue bound (10–17 bundles per edge). Without prefetching
the next 16-edge block's interval and t they took 2.82 and 1.70 ns/edge; with it, **0.67 and 0.55**.
Per step that adds about 2.4 ns/edge over both layers.

**Decision.** R1 is the default radial path: about 25% less conv time than R0 when its GEMMs overlap
other TPC work. The real graph allows this, because the layer-2 R GEMM depends only on r and can run
during layer 1, and the dE/dR GEMMs can run during the segment sums and layer-1 backward. Its cost
is an `[E, n_cols]` buffer for R and dE/dR (5 KB per edge for layer 2, 30 GB at 6M edges). R0
stays as the switch for systems whose R buffers do not fit (the CONTRIBUTING §1 two-implementation
rule), and as the reference.

## Throughput target (G1 exit)

**Target:** MACE-MP-0 medium, one Gaudi2 card, fp32, energy + forces + stress, **300k atom-steps/s
at 100k atoms** (A100 class; the A100 runs MACE-OMAT-0 medium at 200–245k atom-steps/s fp32,
`archive/PERF_NOTES-2026-10.md`).

**Projection from the measured kernels** (conv kernels only). The neighbour count matters as much
as the kernels: within MP-0's 6 Å cutoff the fcc Cu/Ni/Al fixtures have **78 edges per atom**, so
60 is optimistic for dense metals.

| Radial path | Conv ns/edge | atom-steps/s at 60 edges/atom | at 78 edges/atom |
|---|---|---|---|
| R0 | 71.4 | 233k | 180k |
| R1, overlapped (hidden-layer kernels estimated) | 53.5 + ~1 | ~305k | ~235k |
| R0, receiver passes tuned | 62.8 | 265k | 204k |
| R1, overlapped, tuned, with its hidden-layer kernels | 47.8 | 350k | 268k |

**Real graphs.** On the neighbour graph of the 10976-atom fixture (`--graph
fixture:build/gaudi/fixtures/mp0_10976.npz`, 856k edges), every conv kernel runs at the same time
per edge as on random senders. Layer-2 forward: 13.86 (spline) and 9.58 (R1). Receiver pass: 37.21
and 32.44. Segment sum: 0.94. Layer 1: forward 4.48, receiver pass 15.30. Random graphs are
representative for timing.

The symmetric contraction, linears, geometry and dE/dvec still add to this, so for dense metals the
target needs about 1.3–1.6× more from the conv kernels (after the receiver-pass tuning). The
receiver pass is still the largest kernel: the tuned layer-2 R1 pass has 1016 bundles per edge for
about 470 vector ops, so dependency stalls still take about half of it. Edge-block staging of the
forward did not pay (see E3).

## Fixtures for the engine checks (G0)

`python -m bench.gaudi_fixtures` writes portable fixtures into `build/gaudi/fixtures/`
(git-ignored; regenerate them rather than committing them). The full set takes about 2 min with
18 threads, needs about 26 GB of host memory (the 100k-atom case has 7.6M edges) and 420 MB of disk. Each case is one `.npz`, and
`manifest.json` lists the cases, their files, each program's sha256, versions, commit and host. A
Gaudi run needs only numpy and these files.

| Case | Structure | Per-op values |
|---|---|---|
| `residual_ops` | synthetic `residual` architecture (`tests/helpers.make_model()`, saved as `residual.tmace`) on the test suite's 3 sample structures (22 atoms) | yes |
| `mp0_ops_108` | MACE-MP-0 medium, rattled fcc Cu/Ni/Al, 108 atoms, 8424 edges | yes |
| `mp0_864`, `mp0_10976`, `mp0_97556` | same structure type at about 1k, 10k and 100k atoms | no |

- **Every case:** positions, numbers, model species, system, cells, pbc. The graph is stored as the
  engine builds it (sender, receiver, Cartesian shifts, unit image shifts). CPU references cover
  fp64 spline, fp32 spline and (up to 20k atoms) fp64 exact radial, each with energy, forces,
  stress and atomic energies, under `ref/<mode>/<quantity>`.
- **Per-op cases:** from the float64 reference executor, every op output (`val/<name>`) and
  dE/d(output) (`grad/<name>`), plus `vec`, `r` and `Y`. Node features are stored per irreps block
  as `val/<name>/<block>`, shape `[N, 2l+1, C]`. The device layout is `[C, N·rows]`, with block b,
  node n, component m at row `N·roff_b + n(2l+1) + m`. Edge-sized radial outputs (`R`,
  `E × n_cols`) are left out; rebuild them from `val/r` with the reference executor.
- **Consistency** (`mp0_ops_108`):
  - reference executor against the exact CPU engine: 1.1e-13 eV in energy, 2.8e-15 eV/Å in
    forces (rebuilt from `grad/vec`);
  - spline against exact: 2e-11 eV/atom and 1.3e-7 eV/Å;
  - fp32 against fp64: 1e-7 eV/atom and 5.8e-7 eV/Å.

## MACE-MP-0 medium inventory

`python -m bench.op_inventory model.tmace` prints this for any exported program.

- **Checkpoint:** `2023-12-03-mace-128-L1_epoch-199.model`, sha256 `01bfe221…35845`.
- **Op kinds:** 9, the same as the `residual` synthetic case: embed, radial, elem_linear, linear,
  conv, symcon, add, act, energy.
- **Radial:** Bessel ×10 basis, polynomial cutoff p=5, r_max 6 Å. Two MLP groups `[10,64,64,64,n]`
  with n = 512 and 1280. The last layers are affine, so both groups are eligible for R1.
- **Conv layer 1:** `128x0e` → 16 output rows; 4 instructions, 16 CG triples. Its input depends
  only on species, so it has no sender-gradient pass.
- **Conv layer 2:** `128x0e+128x1o` → 40 output rows; 10 instructions, 86 triples, 76 (M, m1) pairs.
- **Symmetric contraction:** 16 input components, correlation 3. L=0 has 165 monomials; L=1 has
  416 monomials (layer 1 only).
