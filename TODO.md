## CUDA inference

- Measure whether a device-side filter for wide CUDA neighbour lists
  pays for itself on short trajectories. Include graph replay costs.

- Measure the break-even length of per-atom pruning when fixed-cell
  trajectories switch between confined and diffusive motion.

- Measure first-layer basis setup on short sequences with changing species
  before extending the dense binary window beyond 80–128 edges per atom.

- Measure how often a centred 0.48 Å list expires early in long
  diffusive trajectories after an initially bounded interval. Record the
  extra edges, list lifetime and time spent fitting or rebuilding
  before extending the fixed-cell rule to other sizes.

- Before extending automatic reuse beyond 32,768 atoms, measure native
  device allocation peaks on dense, strained systems as well as the
  process RSS and device snapshots in the boundary benchmarks.

- Measure how often the initial motion probe misses short trajectories
  with light atoms at high temperature. Report unrelated frames separately.

- Extend the joint radial sum checks to short contacts and irregular
  cells on both medium models. Repeat the 4,096-atom moving-frame
  comparison in both worker orders when measuring sub-percent changes.

- Profile the strain check on variable-cell trajectories above 1,728
  atoms. Keep the full motion check and measure list expiry separately.

- Measure four-wide harmonic loads on other receiver shapes before
  extending the SM80 joint kernel. Check register use and short rows.

- Measure dense binary fp32 spline graphs beyond 128 edges per atom and
  across more lattice types before extending the A100 and B200 thresholds.

- Check the joint angular receiver on additional trained exports and
  moving cells as the neighbour count crosses 32 edges per atom.

- Measure fp32 spline alignment with more trained 1,794-column exports
  and different numbers of element pairs. Check tight budgets separately.

- Check short single-species fp32 lists on other SM86 cards and measure
  skin lists above 48 edges per atom before extending the RTX 3060 result.

- Check the B200 paired fp32 schedule on moving cells with skin lists near
  64 edges per atom before considering a wider mean degree range.

## CPU inference

- Measure direct angular reads on non-AVX-512 machines before extending
  the shortcut to other convolution schedules.

- Compare the AVX-512 convolution backward kernels on AMD Zen 4 and Zen 5
  and on larger multi-socket workloads. Use the same thread placement for both widths.

## Export optimisation

- Measure two-element exact radial inference for additional trained models.
  Recheck the cost of the species masks before extending to wider subsets.

- Benchmark more first-layer widths and element types before extending
  single-element factorisation. Keep CUDA spline and mixed graphs unchanged
  unless a shared rewrite improves their full inference time.

- Compare shared cubic products on additional CPU workloads and on devices
  using the monomial walk. Keep factoring optional while full-call gains
  remain within measurement noise.

- Check both column merge modes on GPU backends and investigate exact
  dependencies beyond equal or sign-reversed coupling columns.

- Measure compact and original symmetric contractions on accelerator backends,
  including both CUDA coupling trees and monomial walks. Compare energy,
  forces and stress before drawing throughput conclusions.

## CUDA spline measurements

- Measure the SM80 fp32 linear schedule on more model widths before extending the 1,024–2,048 atom window.

- Test the 1,024-atom SM80 fp32 forward crossover on other channel counts before extending it.

- Include the first four eager calls and capture cost when timing short A100 ASE trajectories.

- Check sustained fp32 timings near 1,024 atoms when tuning the small SM80 angular receiver.

- Keep the SM80 single-pair fp32 grid paired with `TM_GRID_STEPS=1` in A100 checks.
  Check both median call time and mean time including list rebuilds for hot silicon.

- Compare filtering the outer list with a fresh GPU search at call 128,
  including motion just after the [switch](bench/baselines/ase-inner-reuse.md).

- Measure the cost of filtering an existing ASE neighbour list on A100 at both automatic skins
  when motion invalidates the shorter list just after it was built.

- Measure the SM80 fp64 forward tile crossover on more trajectories, particularly
  near-crystalline cells where the 128-row tile can still be faster.

- Measure the crossover between compact and fp32 forward rows on other SM86 GPUs.
- Profile the ordered SM86 receiver in fp32 and mixed precision on other three-species models and cards.
- Check compressed SM86 thermal cells near the three-species limits of 116, 104 and 100 edges per atom.
- Check the SM86 half-warp forward schedule and 32- and 64-channel
  backward groups on other cards and additional single-element melts.

- Repeat the RTX 3060 single-pair fp32 timing on other SM86 devices and
  on compressed and disordered cells before expanding the grid policy.

## Domain decomposition

- Measure the four-rank cost heuristic across nodes and qualify larger grids before extending automatic selection (#515).

## Relaxation

- Measure compact Hessian storage on longer variable-cell runs before expanding automatic selection beyond large CUDA batches or increasing the dense admission budget (#961).

## Classical MD

- Check overlap and sampling efficiency on longer molecular distance
  profiles using the batched umbrella workflow (#962).

## B200 single-call inference

- Repeat the mapped input tests on PCIe and NUMA configurations with higher host-memory latency (#929).

- Check the independent force rows on smaller GPUs and irregular graphs near the 4,096-edge limit (#929).

- Measure the cost of storing six-pair grid hints on slow network
  filesystems and compare against the saved search time (#929).

- Recheck the [moving CUDA changes](bench/baselines/cuda-round44-929.md)
  on another GPU and with long runs alternating pure species. Continue
  measuring MPA-0 receiver time and stress errors on short contacts
  against the original checkpoint (#807, #929). Recheck the mixed
  Cartesian receiver on other GPUs and compiler versions.

- Check small CUDA projection throughput and short-list reuse on other
  devices. Investigate MP-0 mixed BaTiO₃ stress and the remaining errors
  on compressed Al and strongly displaced Si. Include a fresh set of
  frames and repeat the original oracle before changing grid policy (#929).

- Track SM100 basis register use across CUDA compiler releases. Check
  single-element and grouped multi-element views separately (#929).
- Recheck wide neighbour lists on small MPA-0 cells under sustained motion.
  Track the cost of the transition to a shorter list separately (#929).

- Measure host-output replay on other GPU architectures before extending
  the SM100 asynchronous image-cell path (#929).

- #929 remains open. [Packing](bench/baselines/b200-packing-929.md) helps
  large MP-0 fp32 and mixed calls. Profile the remaining convolution work for MPA-0,
  OMAT-0 and liquid aluminium. Repeat the screening on an idle B200.

- Extend the [zero projection study](bench/baselines/b200-projection-929.md)
  to additional checkpoints. The [exact radial reduction](bench/baselines/cuda-radial-prefix.md)
  covers MP-0 medium. The [spline layout](bench/baselines/cuda-spline-prefix.md)
  retains full grid selection. Measure direct compact construction to
  avoid holding a second table during preparation.
  Measure the [shared angular projection](bench/baselines/cuda-edge-pullback.md)
  on two-species graphs and larger cells before widening its selection.
  MPA-0 has live angular paths and still needs
  faster forward and reverse convolutions.

- #929 remains open for the 50% moving-structure target. Check the
  [tensor-core results](bench/baselines/b200-tensor-929.md) before
  extending the fp32 option to other architectures or model families.

## Collective motion in CUDA MD

Measure the selective stretch check on larger periodic batches and real
variable-cell trajectories before expanding its eligibility (#960).

## Fixed-cell NVT

- Measure other thermostats and timesteps before expanding the SM100
  schedule. Check replay, logged stress and the final state for each bath (#893).

## Sparse-output NVE

- Benchmark other timesteps and SM architectures before extending
  automatic NVE scheduling beyond the SM100 1 fs path (#893).

## Single-system NVE on B200

- Measure the remaining MPA-0 first-trajectory costs in fp32 and
  mixed on B200 and check cold compilation separately. The 500-step
  [fresh-process study](bench/baselines/b200-overlap-896.md) reached
  a 48.71 ms median across MP-0 and MPA-0. A separate single-model
  import change reached 41.51 ms with uncached Python bytecode. Check
  the installed-wheel results, peak host memory and loading time on other
  architectures before expanding module preloading (#896).

## Multiple time stepping

- Validate other cell sizes and potentials independently. Liquid and water
  controls for #780 remain separate from the diamond-crystal driver.

## CUDA startup

- Measure first native MD runs in fresh processes separately from later
  model instances. Investigate lazy library costs and shared filesystem
  stalls before extending the SM100 setup paths to other GPUs (#896).

## Repeated crystal environments

- Separate cold process startup from the first evaluation at a new size on
  other GPU architectures before widening the B200 dispatch (#882).

- Measure mixed precision and larger structures before extending automatic
  list reuse beyond the fp32 spline ranges for MP-0 and MPA-0 layouts (#880).

- Measure verification overhead on longer sequences of combined internal
  and homogeneous motion, including transitions between motifs (#877).

- Measure symmetry overhead when the defect moves from site to site and
  when a trajectory alternates between different surface structures (#877).
- Investigate timing spikes on multi-element rebuilds and retest the
  SM100 results on more devices (#880).
- Validate omitted-pair checks on diffusion, image crossings and long
  trajectories before considering automatic activation (#796).

- Qualify direct periodic basis strain preparation on additional cell
  layouts and GPU models before broadening the SM100 check (#877).

- Measure preparation break-even for local updates on other GPU models
  and for different mobile-site distributions (#877).

- Qualify homogeneous strain on SM80 and measure whether sparse-motion
  geometry updates repay their bookkeeping in full inference (#877).

- Measure first-call grouping on SM80 before extending automatic admission
  beyond SM100. Include disordered species on a regular lattice, moving
  coordinates and host and device inputs (#788).

## MPA-0 convolution

- Repeat the [five archived inputs](bench/baselines/a100-fixtures-b200-2026-12-15.md)
  on an A100 80 GB with both initial orders. Compare the standard and split exports
  against the same Symmetrix version before enabling any SM80 grid changes (#807).

- Check the [B200 fp64 density scaling](bench/baselines/b200-reciprocal-2026-12-15.md)
  on an idle GPU before expanding the choice of matrix shapes (#807).

- Repeat the [single-element basis and split-grid study](bench/baselines/b200-independent-2026-12-15.md)
  on idle hardware. Check changed element sets and small systems before
  considering an automatic split of the standard MPA-0 export (#807).

- Check how long the shorter [B200 calculator list](bench/baselines/b200-ase-medium-2026-12-15.md)
  pays off on SM80 before extending the 64 to 1,023 atom trial (#807).

- Separate spline and density costs in future A100 profiles. The [fp64 density
  results](bench/baselines/b200-density-fp64-2026-12-15.md) cover B200 only.

- Measure the remaining MP-0 to MPA-0 time difference on A100 with identical
  moving frames and a matched Symmetrix run (#807). The [B200 mixed forward
  change](bench/baselines/b200-mixed-forward-2026-12-15.md) only affects SM100.

## CUDA first calls

- Check the [mixed compilation retry](bench/baselines/b200-mixed-startup-2026-12-15.md)
  on A100 before changing the CUDA 12.6 launch bounds (#807).

- Compare the [B200 first-call changes](bench/baselines/b200-prepare-2026-12-15.md)
  on A100. Check host thread counts and PCIe transfer times before enabling
  the partial basis copy or shared knot lookup on SM80 (#807).

## Single-pair spline grids

- Recheck [fixed grids](bench/baselines/b200-fixed-grid-2026-12-15.md) on
  isolated devices, particularly small mixed calls, before considering a default (#807).

- Check the [B200 fp64 search](bench/baselines/b200-grid-2026-12-15.md)
  on A100 before extending it to SM80. For fp32 and mixed, include the
  stored-coefficient error and small-graph timing in any extension (#807).

## Small CUDA graphs

- Check the 48–96 atom A100 forward schedule on more irregular small graphs.
  Measure cold NVRTC compilation separately from warm calls (#810).

- Measure [mixed 128-column linears](bench/baselines/a100-mixed-linear-2026-12-15.md)
  on an idle A100 near 1,536 atoms and at the layer-specific tile thresholds.

- Repeat the [mixed basis measurements](bench/baselines/a100-mixed-basis-2026-12-15.md)
  with disordered multielement cells and partial species ranges on an idle A100.

- Extend the [compressed-cell checks](bench/baselines/mixed-crossover-2026-12-15.md)
  to mixed-density batches and large compressed systems. At 1,000 atoms the
  earlier and current schedules give the same elevated energy error.

- Remeasure B200 density scheduling near four rows per SM on other SM100 configurations (#807).

- Repeat the [fp32 tile and host transfer measurements](bench/baselines/cuda-small-fp32-2026-12-15.md) on idle A100 and B200
  nodes. Check uneven species counts, especially partial 64-row ranges near 512 atoms (#808).

## CUDA ASE neighbour lists

- Repeat the [dense-cell tests](bench/baselines/b200-ase-inner-2026-12-15.md) with
  longer trajectories and compare the extra list memory across workloads.

## A100 forward convolution

- Check the 2,048 and 32,768 cutoffs on idle hardware with longer liquid and slab
  trajectories. Collect cache counters where available before extending the schedule.

## A100 single calls

- Recheck the [native comparison](bench/baselines/a100-native-2026-12-15.md) on an idle GPU.
  Include MPA-0 at 512 atoms, high-density oxides and both sides of the 1,536- and 4,096-atom density thresholds. Measure compile and capture costs separately.

- Recheck mixed precision near 256 atoms on an idle A100 with uneven species counts.
  Compare changing coordinates in MP-0 and MPA-0 against Symmetrix. Profile the
  remaining Si512 gap separately in each precision (#808, #810).

## Follow-up after the B200 experiments

- Recheck 128-column mixed linear timings with other CUDA compilers. Monitor register spills on 128-channel layers with multiple terms (#810).

- Recheck the B200 basis speedup on an idle GPU with uneven species counts. Include the 2,000-row grouping threshold and a single-element control (#809).

- Repeat the [mapped output checks](bench/baselines/b200-host-2026-12-15.md) with different CPU and GPU affinities on B200. Check other interconnects before broadening the dispatch.

- Recheck the fp32 matrix crossover at 1,024 atoms and small disordered cells on an idle B200. Include the four, five and six rows per SM boundaries, peak GPU use and changing species counts. Recheck the A100 fallback on idle hardware.

- Measure grouping setup for new crystal sizes on other GPUs and confirm the SM100 receiver and projection results on an idle node. Check irregular species ranges near 8,192 rows.

- Recheck small fp32 matrix products, grouped fp64 products and fp64 forward staging on an idle B200. Verify fallback performance on A100. Recheck B200 mixed receiver alignment and paired fp32 channels against moving MPA-0 inputs on an idle GPU (#807).

- Profile peak temporary storage during the first-layer fit, including species changes and Gram-Schmidt fallback (#776).
- A [CPU option](bench/baselines/cpu-reachable-splines-2026-12-15.md) prepares spline segments on demand (#789). The [CUDA experiment](bench/baselines/b200-reachable-splines-2026-12-15.md) still needs a way to check coverage without synchronising the host on each frame.

- Recheck the paired fp32 kernels on partial species ranges across model widths. Compare ordered spline reads on held-out liquids and measure cache hits where hardware counters are available.

- Validate ordinary and grouped wall times on exclusive hardware before treating small differences as release results. Check A100 separately before enabling SM100 dispatch elsewhere.
- Measure compression on decimal lattice constants with unequal floating-point edge vectors. Check how often real workflows satisfy the unchanged-geometry rule.
- Confirm [packed density timings](bench/baselines/b200-packed-2026-12-15.md)
  and [ZBL pair-table timings](bench/baselines/b200-pair-table-2026-12-15.md)
  alongside the [location reuse results](bench/baselines/b200-density-locations-2026-12-15.md)
  on an idle B200, including multi-element cells and long neighbour lists (#807).
- Repeat the [B200 density and repulsion checks](bench/baselines/b200-density-pair-2026-12-15.md)
  on an idle device. Qualify the split export in all three precisions on A100 before extending dispatch (#807).
- Recheck the [single-element density timings](bench/baselines/b200-single-density-2026-12-15.md)
  on isolated B200 and A100 devices before extending the schedule (#807).
- Check the [B200 column packing](bench/baselines/b200-density-columns-2026-12-15.md) crossover on A100 before extending the dispatch (#807).
- Retest [B200 density fusion for wider lists](bench/baselines/b200-wide-807.md) on additional alloys and longer trajectories before extending the mean degree range (#807).
- Measure the [extra MPA-0 cost](bench/baselines/b200-density-2026-12-15.md) on the same GPU as MP-0. Track the forward convolution and the density and repulsion pass separately from symmetric contraction (#807).
- Retest the SM100 spline, linear, convolution and mixed replay schedules on an idle B200. Track the moving Si 4,096 fp32 gap separately from fixed-geometry grouping. Keep [A100 qualification](bench/baselines/a100-native-2026-12-15.md) separate from B200 timings.
- Recheck the [A100 grouped fp64 results](bench/baselines/a100-large-2026-12-15.md) on idle hardware. The four-stage kernel targets SM100 only.

- Qualify [local relaxation](bench/baselines/b200-qualification-2026-12-15.md) on more models. Compare new caching proposals with the current local path at the same convergence threshold.
- Track transient peaks when preparing projection matrices. Measure basis cache turnover on workflows with more than four element sets.
- Extend the [80 GB A100 offload tests](bench/baselines/capacity-2026-12-15.md) to disordered systems, chunked registrations and other models. The backward gradient remains a full allocation. Check whole-process peak memory before increasing advertised limits.
- Evaluate grouped sender traffic with hardware counters where permitted. Keep the tested implementation experimental while full calls and dynamics regress.

## CUDA spline preparation

- Repeat the host fp32 upload comparison on A100 and B200 with large element sets (#972).

- Check incremental device build time and old plus new peak VRAM on A100 and B200 (#971).

- Compare CUDA quintic fallback with the exact MLP and direct cubic readers on A100 and B200, including tiled peak VRAM (#970).
