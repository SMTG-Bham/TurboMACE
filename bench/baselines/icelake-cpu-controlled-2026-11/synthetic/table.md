| case | prec | thr | atoms | base ms | spread | cand ms | spread | change | verdict | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| graph-8-exact | fp64 | 1 | 8 | 1.243 | 1.3% | 1.262 | 3.7% | +1.6% | pass | noisy,uncontrolled |
| graph-8-spline | fp64 | 1 | 8 | 0.990 | 1.5% | 0.991 | 2.5% | +0.1% | pass |  |
| graph-64-spline | fp64 | 1 | 64 | 7.200 | 2.3% | 7.103 | 4.1% | -1.4% | pass | noisy,uncontrolled |
| graph-216-spline | fp64 | 1 | 216 | 22.591 | 3.0% | 22.879 | 3.3% | +1.3% | pass | noisy,uncontrolled |
| graph-512-spline | fp64 | 1 | 512 | 53.799 | 4.1% | 53.761 | 3.2% | -0.1% | pass | noisy |
| graph-64-energy | fp64 | 1 | 64 | 2.008 | 3.7% | 2.021 | 3.3% | +0.7% | pass | noisy,uncontrolled |
| graph-64-forces | fp64 | 1 | 64 | 7.133 | 2.3% | 7.012 | 2.0% | -1.7% | pass | uncontrolled |
| graph-64-rebuild | fp64 | 1 | 64 | 7.133 | 2.6% | 6.994 | 2.4% | -2.0% | pass |  |
| graph-64-4threads | fp64 | 4 | 64 | 2.177 | 2.4% | 2.113 | 0.8% | -3.0% | pass |  |
| graph-64-batch4 | fp64 | 1 | 256 | 26.178 | 5.7% | 26.527 | 3.2% | +1.3% | pass | noisy |
| graph-8-batch8 | fp64 | 1 | 64 | 7.052 | 0.4% | 6.913 | 1.7% | -2.0% | pass |  |
| graph-triclinic | fp64 | 1 | 2 | 0.482 | 0.4% | 0.497 | 3.2% | +3.0% | pass | noisy |
| graph-molecule | fp64 | 1 | 4 | 0.129 | 1.6% | 0.128 | 9.7% | -0.8% | pass | noisy,uncontrolled |
| density-64 | fp64 | 1 | 64 | 7.517 | 1.7% | 7.483 | 3.9% | -0.5% | pass | noisy |
| att-64 | fp64 | 1 | 64 | 47.731 | 1.8% | 47.190 | 0.7% | -1.1% | pass |  |
| zbl-64 | fp64 | 1 | 64 | 7.303 | 2.5% | 7.253 | 3.5% | -0.7% | pass | noisy |
| wide-64 | fp64 | 1 | 64 | 8.155 | 5.2% | 7.940 | 6.8% | -2.6% | pass | noisy,uncontrolled |
| three-layers-64 | fp64 | 1 | 64 | 12.515 | 2.3% | 12.703 | 2.1% | +1.5% | pass |  |
| e2e-64 | fp64 | 1 | 64 | 7.537 | 1.3% | 7.520 | 4.9% | -0.2% | pass | noisy,uncontrolled |
| ase-64 | fp64 | 1 | 64 | 7.366 | 3.4% | 7.375 | 4.1% | +0.1% | pass | noisy,uncontrolled |
| native-neighbors-512 | fp64 | 1 | 512 | 1.533 | 4.5% | 1.521 | 1.7% | -0.8% | pass | noisy,uncontrolled |
| vesin-neighbors-512 | fp64 | 1 | 512 | 1.586 | 2.8% | 1.587 | 3.9% | +0.0% | pass | noisy |
| graph-1000-spline | fp64 | 1 | 1000 | 103.534 | 4.5% | 105.196 | 4.0% | +1.6% | pass | noisy |
| graph-8-spline-fp32 | fp32 | 1 | 8 | 0.756 | 2.3% | 0.760 | 1.9% | +0.5% | pass |  |
| graph-64-spline-fp32 | fp32 | 1 | 64 | 5.594 | 3.8% | 5.645 | 2.6% | +0.9% | pass | noisy |
| graph-216-spline-fp32 | fp32 | 1 | 216 | 17.241 | 4.1% | 17.055 | 2.9% | -1.1% | pass | noisy |
| graph-512-spline-fp32 | fp32 | 1 | 512 | 41.420 | 3.8% | 41.287 | 3.2% | -0.3% | pass | noisy |
| graph-1000-spline-fp32 | fp32 | 1 | 1000 | 79.846 | 3.2% | 80.345 | 3.1% | +0.6% | pass | noisy |
| graph-64-t16-fp64 | fp64 | 16 | 64 | 0.829 | 1.3% | 0.814 | 3.2% | -1.8% | pass | noisy |
| graph-64-t16-fp32 | fp32 | 16 | 64 | 0.692 | 3.5% | 0.689 | 2.0% | -0.4% | pass | noisy |
| graph-216-t16-fp64 | fp64 | 16 | 216 | 2.053 | 0.2% | 2.113 | 0.6% | +2.9% | pass |  |
| graph-216-t16-fp32 | fp32 | 16 | 216 | 1.665 | 2.3% | 1.659 | 1.9% | -0.4% | pass |  |
| graph-512-t16-fp64 | fp64 | 16 | 512 | 4.558 | 4.1% | 4.542 | 2.0% | -0.4% | pass | noisy |
| graph-512-t16-fp32 | fp32 | 16 | 512 | 3.395 | 0.4% | 3.481 | 2.2% | +2.5% | pass | uncontrolled |
| graph-1000-t16-fp64 | fp64 | 16 | 1000 | 7.968 | 3.5% | 8.024 | 4.5% | +0.7% | pass | noisy,uncontrolled |
| graph-1000-t16-fp32 | fp32 | 16 | 1000 | 6.327 | 0.2% | 6.318 | 1.2% | -0.2% | pass |  |
| graph-10648-t16-fp64 | fp64 | 16 | 10648 | 78.941 | 2.0% | 78.514 | 1.4% | -0.5% | pass | uncontrolled |
| graph-10648-t16-fp32 | fp32 | 16 | 10648 | 59.066 | 1.7% | 59.158 | 0.8% | +0.2% | pass |  |
| sweep-1000-t1-fp64 | fp64 | 1 | 1000 | 106.607 | 4.3% | 102.752 | 1.5% | -3.6% | pass | noisy,uncontrolled |
| sweep-1000-t2-fp64 | fp64 | 2 | 1000 | 55.537 | 3.4% | 54.374 | 0.4% | -2.1% | pass | noisy |
| sweep-1000-t4-fp64 | fp64 | 4 | 1000 | 27.843 | 5.5% | 27.748 | 2.9% | -0.3% | pass | noisy |
| sweep-1000-t8-fp64 | fp64 | 8 | 1000 | 14.719 | 2.5% | 14.474 | 2.7% | -1.7% | pass | uncontrolled |
| sweep-1000-t16-fp64 | fp64 | 16 | 1000 | 7.947 | 0.7% | 8.108 | 2.4% | +2.0% | pass | uncontrolled |
| sweep-1000-t32-fp64 | fp64 | 32 | 1000 | 4.789 | 1.4% | 4.997 | 3.9% | +4.3% | inconclusive | noisy,uncontrolled |
| sweep-1000-t64-fp64 | fp64 | 64 | 1000 | 4.011 | 5.4% | 3.976 | 1.9% | -0.9% | pass | noisy,uncontrolled |
| sweep-1000-t1-fp32 | fp32 | 1 | 1000 | 78.947 | 2.7% | 80.518 | 1.5% | +2.0% | pass |  |
| sweep-1000-t2-fp32 | fp32 | 2 | 1000 | 42.308 | 1.5% | 41.698 | 2.2% | -1.4% | pass |  |
| sweep-1000-t4-fp32 | fp32 | 4 | 1000 | 21.064 | 2.5% | 21.173 | 1.2% | +0.5% | pass |  |
| sweep-1000-t8-fp32 | fp32 | 8 | 1000 | 11.321 | 2.2% | 11.341 | 2.4% | +0.2% | pass |  |
| sweep-1000-t16-fp32 | fp32 | 16 | 1000 | 6.269 | 1.6% | 6.256 | 2.9% | -0.2% | pass |  |
| sweep-1000-t32-fp32 | fp32 | 32 | 1000 | 3.964 | 4.7% | 3.845 | 0.3% | -3.0% | pass | noisy,uncontrolled |
| sweep-1000-t64-fp32 | fp32 | 64 | 1000 | 3.385 | 3.5% | 3.264 | 1.9% | -3.6% | pass | noisy,uncontrolled |
| graph-97336-t16-fp32 | fp32 | 16 | 97336 | 548.882 | 1.3% | 547.172 | 0.3% | -0.3% | pass | uncontrolled |
