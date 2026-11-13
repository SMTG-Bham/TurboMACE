| case | prec | thr | atoms | base ms | spread | cand ms | spread | change | verdict | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| graph-8-exact | fp64 | 1 | 8 | 1.267 | 2.2% | 1.256 | 2.7% | -0.9% | pass |  |
| graph-8-spline | fp64 | 1 | 8 | 0.960 | 2.1% | 0.976 | 1.5% | +1.6% | pass |  |
| graph-64-spline | fp64 | 1 | 64 | 6.982 | 2.1% | 7.253 | 3.5% | +3.9% | inconclusive | noisy |
| graph-216-spline | fp64 | 1 | 216 | 22.645 | 5.0% | 23.283 | 6.4% | +2.8% | pass | noisy |
| graph-512-spline | fp64 | 1 | 512 | 53.810 | 2.0% | 53.287 | 1.0% | -1.0% | pass | uncontrolled |
| graph-64-energy | fp64 | 1 | 64 | 2.134 | 6.5% | 2.030 | 5.0% | -4.9% | pass | noisy |
| graph-64-forces | fp64 | 1 | 64 | 7.080 | 3.6% | 7.035 | 2.4% | -0.6% | pass | noisy |
| graph-64-rebuild | fp64 | 1 | 64 | 7.053 | 1.6% | 7.107 | 1.9% | +0.8% | pass |  |
| graph-64-4threads | fp64 | 4 | 64 | 2.135 | 4.9% | 2.143 | 3.9% | +0.4% | pass | noisy |
| graph-64-batch4 | fp64 | 1 | 256 | 26.859 | 1.1% | 26.789 | 3.9% | -0.3% | pass | noisy,uncontrolled |
| graph-8-batch8 | fp64 | 1 | 64 | 7.154 | 4.4% | 7.037 | 3.4% | -1.6% | pass | noisy |
| graph-triclinic | fp64 | 1 | 2 | 0.481 | 0.2% | 0.487 | 2.0% | +1.2% | pass | uncontrolled |
| graph-molecule | fp64 | 1 | 4 | 0.128 | 3.0% | 0.124 | 3.6% | -2.8% | pass | noisy,uncontrolled |
| density-64 | fp64 | 1 | 64 | 7.476 | 0.8% | 7.443 | 0.2% | -0.4% | pass | uncontrolled |
| att-64 | fp64 | 1 | 64 | 47.115 | 0.2% | 46.817 | 1.0% | -0.6% | pass |  |
| zbl-64 | fp64 | 1 | 64 | 7.359 | 5.0% | 7.323 | 1.8% | -0.5% | pass | noisy |
| wide-64 | fp64 | 1 | 64 | 8.384 | 7.3% | 8.072 | 2.6% | -3.7% | pass | noisy |
| three-layers-64 | fp64 | 1 | 64 | 12.617 | 2.9% | 12.535 | 0.4% | -0.7% | pass |  |
| e2e-64 | fp64 | 1 | 64 | 7.609 | 4.2% | 7.603 | 5.6% | -0.1% | pass | noisy,uncontrolled |
| ase-64 | fp64 | 1 | 64 | 7.409 | 4.3% | 7.335 | 2.3% | -1.0% | pass | noisy |
| native-neighbors-512 | fp64 | 1 | 512 | 1.610 | 0.4% | 1.564 | 1.4% | -2.8% | pass |  |
| vesin-neighbors-512 | fp64 | 1 | 512 | 1.643 | 4.9% | 1.640 | 3.2% | -0.2% | pass | noisy |
| graph-1000-spline | fp64 | 1 | 1000 | 102.880 | 0.3% | 107.278 | 1.9% | +4.3% | regression |  |
| graph-8-spline-fp32 | fp32 | 1 | 8 | 0.755 | 3.8% | 0.759 | 3.1% | +0.5% | pass | noisy |
| graph-64-spline-fp32 | fp32 | 1 | 64 | 5.710 | 0.5% | 5.632 | 1.4% | -1.4% | pass |  |
| graph-216-spline-fp32 | fp32 | 1 | 216 | 17.359 | 3.0% | 17.348 | 1.8% | -0.1% | pass | noisy |
| graph-512-spline-fp32 | fp32 | 1 | 512 | 40.901 | 3.9% | 41.697 | 3.1% | +1.9% | pass | noisy,uncontrolled |
| graph-1000-spline-fp32 | fp32 | 1 | 1000 | 79.387 | 0.8% | 78.915 | 1.4% | -0.6% | pass |  |
| graph-64-t16-fp64 | fp64 | 16 | 64 | 0.841 | 5.2% | 0.833 | 3.4% | -0.9% | pass | noisy |
| graph-64-t16-fp32 | fp32 | 16 | 64 | 0.678 | 1.0% | 0.674 | 3.6% | -0.5% | pass | noisy |
| graph-216-t16-fp64 | fp64 | 16 | 216 | 2.075 | 4.8% | 2.054 | 3.0% | -1.0% | pass | noisy |
| graph-216-t16-fp32 | fp32 | 16 | 216 | 1.626 | 3.2% | 1.620 | 2.6% | -0.3% | pass | noisy |
| graph-512-t16-fp64 | fp64 | 16 | 512 | 4.617 | 2.5% | 4.561 | 2.6% | -1.2% | pass |  |
| graph-512-t16-fp32 | fp32 | 16 | 512 | 3.507 | 3.8% | 3.512 | 3.3% | +0.1% | pass | noisy |
| graph-1000-t16-fp64 | fp64 | 16 | 1000 | 8.241 | 3.9% | 7.914 | 1.9% | -4.0% | pass | noisy |
| graph-1000-t16-fp32 | fp32 | 16 | 1000 | 6.311 | 0.7% | 6.285 | 1.0% | -0.4% | pass | uncontrolled |
| graph-10648-t16-fp64 | fp64 | 16 | 10648 | 78.916 | 1.6% | 78.296 | 0.9% | -0.8% | pass |  |
| graph-10648-t16-fp32 | fp32 | 16 | 10648 | 58.884 | 1.2% | 58.707 | 1.6% | -0.3% | pass |  |
| sweep-1000-t1-fp64 | fp64 | 1 | 1000 | 105.227 | 3.9% | 105.475 | 3.4% | +0.2% | pass | noisy |
| sweep-1000-t2-fp64 | fp64 | 2 | 1000 | 53.794 | 2.1% | 53.303 | 1.3% | -0.9% | pass |  |
| sweep-1000-t4-fp64 | fp64 | 4 | 1000 | 27.666 | 2.3% | 27.721 | 3.2% | +0.2% | pass | noisy |
| sweep-1000-t8-fp64 | fp64 | 8 | 1000 | 14.791 | 3.8% | 14.468 | 1.2% | -2.2% | pass | noisy |
| sweep-1000-t16-fp64 | fp64 | 16 | 1000 | 8.047 | 2.4% | 7.952 | 0.7% | -1.2% | pass | uncontrolled |
| sweep-1000-t32-fp64 | fp64 | 32 | 1000 | 4.916 | 2.0% | 4.881 | 1.0% | -0.7% | pass | uncontrolled |
| sweep-1000-t64-fp64 | fp64 | 64 | 1000 | 3.951 | 1.6% | 3.916 | 1.4% | -0.9% | pass | uncontrolled |
| sweep-1000-t1-fp32 | fp32 | 1 | 1000 | 79.490 | 2.6% | 79.174 | 0.4% | -0.4% | pass | uncontrolled |
| sweep-1000-t2-fp32 | fp32 | 2 | 1000 | 41.426 | 1.5% | 40.736 | 1.6% | -1.7% | pass |  |
| sweep-1000-t4-fp32 | fp32 | 4 | 1000 | 21.340 | 2.1% | 21.100 | 1.8% | -1.1% | pass |  |
| sweep-1000-t8-fp32 | fp32 | 8 | 1000 | 11.462 | 2.0% | 11.229 | 1.7% | -2.0% | pass |  |
| sweep-1000-t16-fp32 | fp32 | 16 | 1000 | 6.315 | 1.4% | 6.336 | 1.0% | +0.3% | pass |  |
| sweep-1000-t32-fp32 | fp32 | 32 | 1000 | 3.796 | 3.2% | 3.802 | 6.9% | +0.2% | pass | noisy,uncontrolled |
| sweep-1000-t64-fp32 | fp32 | 64 | 1000 | 3.240 | 3.3% | 3.277 | 5.8% | +1.2% | pass | noisy,uncontrolled |
| graph-97336-t16-fp32 | fp32 | 16 | 97336 | 548.938 | 0.4% | 545.983 | 1.2% | -0.5% | pass |  |
