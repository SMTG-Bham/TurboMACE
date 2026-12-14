## Follow-up after the B200 experiments

- Validate ordinary and grouped wall times on exclusive hardware before treating small differences as release results. Check A100 separately before enabling SM100 dispatch elsewhere.
- Compare additional standard lattice constants and evaluate ways to recognize exact translations without rounding physical coordinates. Check how often real workflows satisfy the unchanged-geometry rule.
- Profile the moving Si case against the public Symmetrix evaluator. Convolution still dominates the MPA-0 gap. Ordinary MD remains faster than the tested two-list pruning method.
- Compare grouped fp64 linear throughput to cuBLAS directly on the target GPUs. The measured end-to-end improvement alone does not establish cuBLAS parity.

- Measure local relaxation with cached frozen features and pruned reverse work at the same convergence threshold. Qualify additional models separately.
- Track transient peaks when preparing projection matrices. Compare first-layer basis dimensions on more models and report composition history.
- Test streamed host offload on 80 GB GPUs. The backward gradient remains a full allocation. Check disordered systems and whole-process peak memory before increasing advertised limits.
- Evaluate grouped sender traffic with hardware counters where permitted. Keep the tested implementation experimental while full calls and dynamics regress.
