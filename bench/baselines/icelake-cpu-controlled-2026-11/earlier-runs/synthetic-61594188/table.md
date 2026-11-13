| case | prec | thr | atoms | base ms | spread | cand ms | spread | change | verdict | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| graph-8-exact | fp64 | 1 | 8 | 1.250 | 3.5% | 1.283 | 2.1% | +2.6% | pass | noisy,uncontrolled |
| graph-8-spline | fp64 | 1 | 8 | 0.986 | 2.2% | 0.980 | 2.7% | -0.6% | pass |  |
| graph-64-spline | fp64 | 1 | 64 | 7.133 | 5.8% | 7.187 | 3.8% | +0.8% | pass | noisy |
| graph-216-spline | fp64 | 1 | 216 | 22.976 | 3.1% | 23.298 | 3.0% | +1.4% | pass | noisy,uncontrolled |
| graph-512-spline | fp64 | 1 | 512 | 53.542 | 1.4% | 53.642 | 1.5% | +0.2% | pass |  |
| graph-64-energy | fp64 | 1 | 64 | 2.080 | 3.0% | 2.021 | 1.9% | -2.8% | pass |  |
| graph-64-forces | fp64 | 1 | 64 | 7.052 | 2.3% | 7.119 | 2.7% | +0.9% | pass |  |
| graph-64-rebuild | fp64 | 1 | 64 | 7.002 | 5.3% | 6.981 | 1.4% | -0.3% | pass | noisy |
| graph-64-4threads | fp64 | 4 | 64 | 2.183 | 3.1% | 2.116 | 5.9% | -3.1% | pass | noisy,uncontrolled |
| graph-64-batch4 | fp64 | 1 | 256 | 27.007 | 3.6% | 26.795 | 2.4% | -0.8% | pass | noisy |
| graph-8-batch8 | fp64 | 1 | 64 | 7.031 | 1.8% | 7.162 | 3.3% | +1.9% | pass | noisy,uncontrolled |
| graph-triclinic | fp64 | 1 | 2 | 0.483 | 1.2% | 0.490 | 2.6% | +1.6% | pass |  |
| graph-molecule | fp64 | 1 | 4 | 0.127 | 1.2% | 0.127 | 0.5% | +0.4% | pass |  |
| density-64 | fp64 | 1 | 64 | 7.647 | 2.8% | 7.583 | 1.1% | -0.8% | pass |  |
| att-64 | fp64 | 1 | 64 | 46.956 | 0.9% | 47.115 | 0.3% | +0.3% | pass |  |
| zbl-64 | fp64 | 1 | 64 | 7.223 | 3.3% | 7.161 | 0.9% | -0.9% | pass | noisy |
| wide-64 | fp64 | 1 | 64 | 8.078 | 3.5% | 8.237 | 3.7% | +2.0% | pass | noisy |
| three-layers-64 | fp64 | 1 | 64 | 12.326 | 1.4% | 12.421 | 1.7% | +0.8% | pass | uncontrolled |
| e2e-64 | fp64 | 1 | 64 | 7.632 | 3.5% | 7.517 | 3.8% | -1.5% | pass | noisy |
| ase-64 | fp64 | 1 | 64 | 7.425 | 0.7% | 7.412 | 4.5% | -0.2% | pass | noisy |
| native-neighbors-512 | fp64 | 1 | 512 | 1.581 | 4.5% | 1.549 | 3.4% | -2.0% | pass | noisy,uncontrolled |
| vesin-neighbors-512 | fp64 | 1 | 512 | 1.657 | 7.7% | 1.622 | 5.0% | -2.1% | pass | noisy |
| graph-1000-spline | fp64 | 1 | 1000 | 103.872 | 4.1% | 103.923 | 3.8% | +0.0% | pass | noisy,uncontrolled |
| graph-8-spline-fp32 | fp32 | 1 | 8 | 0.757 | 2.0% | 0.764 | 0.5% | +1.0% | pass |  |
| graph-64-spline-fp32 | fp32 | 1 | 64 | 5.637 | 2.3% | 5.728 | 2.8% | +1.6% | pass |  |
| graph-216-spline-fp32 | fp32 | 1 | 216 | 17.364 | 1.6% | 17.359 | 2.2% | -0.0% | pass |  |
| graph-512-spline-fp32 | fp32 | 1 | 512 | 40.782 | 3.2% | 41.966 | 1.8% | +2.9% | pass | noisy,uncontrolled |
| graph-1000-spline-fp32 | fp32 | 1 | 1000 | 79.366 | 1.4% | 79.520 | 0.6% | +0.2% | pass |  |
| graph-64-t16-fp64 | fp64 | 16 | 64 | 0.816 | 1.7% | 0.832 | 1.9% | +1.9% | pass | uncontrolled |
| graph-64-t16-fp32 | fp32 | 16 | 64 | 0.689 | 4.2% | 0.679 | 2.4% | -1.5% | pass | noisy,uncontrolled |
| graph-216-t16-fp64 | fp64 | 16 | 216 | 2.111 | 2.8% | 2.128 | 0.7% | +0.8% | pass | uncontrolled |
| graph-216-t16-fp32 | fp32 | 16 | 216 | 1.634 | 2.5% | 1.639 | 0.9% | +0.3% | pass | uncontrolled |
| graph-512-t16-fp64 | fp64 | 16 | 512 | 4.688 | 4.1% | 4.619 | 3.9% | -1.5% | pass | noisy,uncontrolled |
| graph-512-t16-fp32 | fp32 | 16 | 512 | 3.462 | 2.1% | 3.435 | 0.8% | -0.8% | pass | uncontrolled |
| graph-1000-t16-fp64 | fp64 | 16 | 1000 | 7.967 | 4.7% | 7.986 | 1.2% | +0.2% | pass | noisy,uncontrolled |
| graph-1000-t16-fp32 | fp32 | 16 | 1000 | 6.328 | 1.0% | 6.293 | 2.4% | -0.6% | pass | uncontrolled |
| graph-10648-t16-fp64 | fp64 | 16 | 10648 | 78.737 | 0.5% | 78.896 | 1.0% | +0.2% | pass | uncontrolled |
| graph-10648-t16-fp32 | fp32 | 16 | 10648 | 59.461 | 1.4% | 58.984 | 0.9% | -0.8% | pass | uncontrolled |
| sweep-1000-t1-fp64 | fp64 | 1 | 1000 | 106.982 | 1.1% | 103.931 | 3.5% | -2.9% | pass | noisy |
| sweep-1000-t2-fp64 | fp64 | 2 | 1000 | 54.236 | 3.5% | 53.978 | 1.1% | -0.5% | pass | noisy,uncontrolled |
| sweep-1000-t4-fp64 | fp64 | 4 | 1000 | 27.367 | 2.4% | 28.062 | 3.0% | +2.5% | pass | uncontrolled |
| sweep-1000-t8-fp64 | fp64 | 8 | 1000 | 14.587 | 1.9% | 14.917 | 4.0% | +2.3% | pass | noisy,uncontrolled |
| sweep-1000-t16-fp64 | fp64 | 16 | 1000 | 8.045 | 1.1% | 7.946 | 2.6% | -1.2% | pass | uncontrolled |
| sweep-1000-t32-fp64 | fp64 | 32 | 1000 | 4.853 | 1.3% | 4.887 | 2.8% | +0.7% | pass | uncontrolled |
| sweep-1000-t64-fp64 | fp64 | 64 | 1000 | 3.924 | 1.8% | 3.982 | 3.0% | +1.5% | pass | noisy,uncontrolled |
| sweep-1000-t1-fp32 | fp32 | 1 | 1000 | 81.096 | 3.9% | 78.990 | 4.2% | -2.6% | pass | noisy |
| sweep-1000-t2-fp32 | fp32 | 2 | 1000 | 41.813 | 4.2% | 41.758 | 3.4% | -0.1% | pass | noisy,uncontrolled |
| sweep-1000-t4-fp32 | fp32 | 4 | 1000 | 21.019 | 3.4% | 21.569 | 1.2% | +2.6% | pass | noisy,uncontrolled |
| sweep-1000-t8-fp32 | fp32 | 8 | 1000 | 11.274 | 1.2% | 11.309 | 0.8% | +0.3% | pass | uncontrolled |
| sweep-1000-t16-fp32 | fp32 | 16 | 1000 | 6.336 | 1.5% | 6.289 | 0.6% | -0.7% | pass | uncontrolled |
| sweep-1000-t32-fp32 | fp32 | 32 | 1000 | 3.862 | 2.1% | 3.905 | 5.3% | +1.1% | pass | noisy,uncontrolled |
| sweep-1000-t64-fp32 | fp32 | 64 | 1000 | 3.289 | 5.8% | 3.278 | 4.5% | -0.3% | pass | noisy,uncontrolled |
| graph-97336-t16-fp32 | fp32 | 16 | 97336 | 548.956 | 1.3% | 551.031 | 1.1% | +0.4% | pass | uncontrolled |
