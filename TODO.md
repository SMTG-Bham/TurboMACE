## Follow-up after the B200 experiments

- Validate ordinary and grouped wall times on exclusive hardware before treating small differences as release results. Check A100 separately before enabling SM100 dispatch elsewhere.
- Compare additional standard lattice constants and evaluate ways to recognize exact translations without rounding physical coordinates. Check how often real workflows satisfy the unchanged-geometry rule.
- Profile the moving Si case against the public Symmetrix evaluator. Convolution still dominates the MPA-0 gap. Ordinary MD remains faster than the tested two-list pruning method.
- Compare grouped fp64 linear throughput to cuBLAS directly on the target GPUs. The measured end-to-end improvement alone does not establish cuBLAS parity.
