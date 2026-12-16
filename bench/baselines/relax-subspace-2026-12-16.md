# Batched relaxation and peak memory

Four 64-atom Si structures were relaxed with OMAT to 0.01 eV/Å on an A100-SXM4-80GB. Median times over three runs were 0.293 s dense and 0.092 s projected for RFO, and 0.432 s dense and 0.315 s projected for trust-region. Dense and projected steps and final energies agreed for each method. Both required 24 batched force evaluations. Sampled GPU process peaks were 878 MiB dense and 858 MiB projected. L-BFGS took 0.044 s and 13 evaluations.

```sh
python bench/relax_subspace_convergence.py cuda rfo 1 MODEL.tmace
```
