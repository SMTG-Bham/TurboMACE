## Small CUDA graphs

- Repeat the [fp32 tile and host transfer measurements](bench/baselines/cuda-small-fp32-2026-12-15.md) on idle A100 and B200
  nodes. Check uneven species counts, especially partial 64-row ranges near 512 atoms (#808).

## A100 single calls

- Recheck the [native comparison](bench/baselines/a100-native-2026-12-15.md) on an idle GPU.
  Include MPA-0 at 512 atoms, high-density oxides and the 64-neighbour mean boundary for ZBL fusion. Measure compile and capture costs separately.

- Recheck mixed precision near 256 atoms on an idle A100 with uneven species counts.
  Compare changing coordinates in MP-0 and MPA-0 against Symmetrix. Profile the
  remaining Si512 gap separately in each precision (#808, #810).

## Follow-up after the B200 experiments

- Recheck the B200 basis speedup on an idle GPU with uneven species counts. Include the 2,000-row grouping threshold and a single-element control (#809).

- Measure mapped output latency with different CPU and GPU affinities on B200. Check other interconnects before broadening the dispatch.

- Recheck the fp32 matrix crossover at 1,024 atoms and small disordered cells on an idle B200. Include the four, five and six rows per SM boundaries, peak GPU use and changing species counts. Confirm the A100 fallback independently.

- Measure grouping setup for new crystal sizes on other GPUs and confirm the SM100 receiver and projection results on an idle node. Check irregular species ranges near 8,192 rows.

- Recheck small fp32 matrix products, grouped fp64 products and fp64 forward staging on an idle B200. Verify fallback performance on A100. Recheck B200 mixed receiver alignment and paired fp32 channels against moving MPA-0 inputs on an idle GPU (#807).

- Profile peak temporary storage during the first-layer fit, including species changes and Gram-Schmidt fallback (#776).
- Rerun the large mixed and oxide matrices on A100. Check whether partial spline construction can avoid a host synchronisation on every new frame before enabling it (#789).

- Recheck the paired fp32 kernels on partial species ranges across model widths. Compare ordered spline reads on held-out liquids and measure cache hits where hardware counters are available.

- Validate ordinary and grouped wall times on exclusive hardware before treating small differences as release results. Check A100 separately before enabling SM100 dispatch elsewhere.
- Measure compression on decimal lattice constants with unequal floating-point edge vectors. Check how often real workflows satisfy the unchanged-geometry rule.
- Retest the SM100 spline, linear, convolution and mixed replay schedules on an idle B200. Track the moving Si 4,096 fp32 gap separately from fixed-geometry grouping. Test A100 with its own defaults before changing its dispatch.
- Repeat the grouped fp64 comparison on A100. The four-stage kernel targets SM100 only.

- Measure local relaxation with cached frozen features and pruned reverse work at the same convergence threshold. Qualify additional models separately.
- Track transient peaks when preparing projection matrices. Measure basis cache turnover on workflows with more than four element sets.
- Test streamed host offload on 80 GB GPUs. The backward gradient remains a full allocation. Check disordered systems and whole-process peak memory before increasing advertised limits.
- Evaluate grouped sender traffic with hardware counters where permitted. Keep the tested implementation experimental while full calls and dynamics regress.
