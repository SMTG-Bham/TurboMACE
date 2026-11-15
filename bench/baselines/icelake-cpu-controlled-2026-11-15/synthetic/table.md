| case | prec | thr | atoms | base ms | spread | cand ms | spread | change | verdict | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| graph-8-exact | fp64 | 1 | 8 | 0.797 | 1.8% | 0.800 | 1.4% | +0.4% | pass |  |
| graph-8-spline | fp64 | 1 | 8 | 0.578 | 4.5% | 0.578 | 0.7% | +0.0% | pass | noisy,uncontrolled |
| graph-64-spline | fp64 | 1 | 64 | 4.312 | 0.7% | 4.277 | 2.3% | -0.8% | pass | uncontrolled |
| graph-216-spline | fp64 | 1 | 216 | 13.895 | 2.4% | 13.998 | 1.0% | +0.7% | pass | uncontrolled |
| graph-512-spline | fp64 | 1 | 512 | 32.841 | 1.3% | 32.514 | 1.5% | -1.0% | pass |  |
| graph-64-energy | fp64 | 1 | 64 | 1.046 | 2.8% | 1.047 | 1.9% | +0.1% | pass |  |
| graph-64-forces | fp64 | 1 | 64 | 4.247 | 1.6% | 4.295 | 1.5% | +1.1% | pass |  |
| graph-64-rebuild | fp64 | 1 | 64 | 4.273 | 2.4% | 4.332 | 2.8% | +1.4% | pass |  |
| graph-64-4threads | fp64 | 4 | 64 | 1.379 | 0.8% | 1.375 | 1.3% | -0.3% | pass | uncontrolled |
| graph-64-batch4 | fp64 | 1 | 256 | 15.992 | 2.4% | 16.278 | 1.8% | +1.8% | pass |  |
| graph-8-batch8 | fp64 | 1 | 64 | 4.179 | 1.5% | 4.226 | 5.1% | +1.1% | pass | noisy,uncontrolled |
| graph-triclinic | fp64 | 1 | 2 | 0.286 | 5.0% | 0.287 | 0.9% | +0.6% | pass | noisy,uncontrolled |
| graph-molecule | fp64 | 1 | 4 | 0.112 | 5.5% | 0.114 | 2.9% | +1.6% | pass | noisy,uncontrolled |
| density-64 | fp64 | 1 | 64 | 4.856 | 8.0% | 4.715 | 3.7% | -2.9% | pass | noisy,uncontrolled |
| att-64 | fp64 | 1 | 64 | 33.066 | 0.5% | 33.089 | 0.9% | +0.1% | pass |  |
| zbl-64 | fp64 | 1 | 64 | 4.417 | 4.1% | 4.393 | 3.2% | -0.5% | pass | noisy |
| wide-64 | fp64 | 1 | 64 | 6.398 | 1.3% | 6.476 | 2.0% | +1.2% | pass |  |
| three-layers-64 | fp64 | 1 | 64 | 7.618 | 0.6% | 7.666 | 3.7% | +0.6% | pass | noisy |
| e2e-64 | fp64 | 1 | 64 | 4.647 | 4.1% | 4.656 | 2.4% | +0.2% | pass | noisy |
| ase-64 | fp64 | 1 | 64 | 4.715 | 0.6% | 4.736 | 1.0% | +0.5% | pass |  |
| native-neighbors-512 | fp64 | 1 | 512 | 0.971 | 4.6% | 0.998 | 10.8% | +2.7% | pass | noisy,uncontrolled |
| vesin-neighbors-512 | fp64 | 1 | 512 | 1.566 | 6.6% | 1.670 | 3.8% | +6.6% | inconclusive | noisy |
| graph-1000-spline | fp64 | 1 | 1000 | 62.378 | 2.9% | 63.404 | 2.9% | +1.6% | pass |  |
| graph-8-spline-fp32 | fp32 | 1 | 8 | 0.499 | 2.8% | 0.495 | 0.8% | -0.7% | pass |  |
| graph-64-spline-fp32 | fp32 | 1 | 64 | 3.577 | 1.3% | 3.602 | 1.0% | +0.7% | pass | uncontrolled |
| graph-216-spline-fp32 | fp32 | 1 | 216 | 11.851 | 1.6% | 11.772 | 0.6% | -0.7% | pass |  |
| graph-512-spline-fp32 | fp32 | 1 | 512 | 27.407 | 2.1% | 27.135 | 0.3% | -1.0% | pass |  |
| graph-1000-spline-fp32 | fp32 | 1 | 1000 | 51.817 | 4.0% | 51.769 | 1.5% | -0.1% | pass | noisy |
| graph-64-t16-fp64 | fp64 | 16 | 64 | 0.607 | 1.2% | 0.602 | 0.8% | -0.9% | pass |  |
| graph-64-t16-fp32 | fp32 | 16 | 64 | 0.531 | 0.5% | 0.529 | 0.4% | -0.5% | pass |  |
| graph-216-t16-fp64 | fp64 | 16 | 216 | 1.414 | 2.1% | 1.396 | 1.4% | -1.3% | pass | uncontrolled |
| graph-216-t16-fp32 | fp32 | 16 | 216 | 1.197 | 1.4% | 1.179 | 1.0% | -1.5% | pass | uncontrolled |
| graph-512-t16-fp64 | fp64 | 16 | 512 | 2.900 | 2.0% | 2.864 | 0.5% | -1.2% | pass | uncontrolled |
| graph-512-t16-fp32 | fp32 | 16 | 512 | 2.410 | 1.0% | 2.428 | 1.6% | +0.7% | pass |  |
| graph-1000-t16-fp64 | fp64 | 16 | 1000 | 5.317 | 0.9% | 5.356 | 0.9% | +0.7% | pass | uncontrolled |
| graph-1000-t16-fp32 | fp32 | 16 | 1000 | 4.540 | 0.1% | 4.531 | 0.6% | -0.2% | pass | uncontrolled |
| graph-10648-t16-fp64 | fp64 | 16 | 10648 | 48.526 | 0.8% | 48.552 | 1.4% | +0.1% | pass |  |
| graph-10648-t16-fp32 | fp32 | 16 | 10648 | 39.180 | 0.9% | 39.172 | 1.1% | -0.0% | pass |  |
| sweep-1000-t1-fp64 | fp64 | 1 | 1000 | 62.175 | 0.3% | 62.166 | 0.9% | -0.0% | pass |  |
| sweep-1000-t2-fp64 | fp64 | 2 | 1000 | 33.680 | 0.3% | 33.424 | 0.7% | -0.8% | pass |  |
| sweep-1000-t4-fp64 | fp64 | 4 | 1000 | 17.593 | 3.8% | 17.451 | 2.6% | -0.8% | pass | noisy |
| sweep-1000-t8-fp64 | fp64 | 8 | 1000 | 9.437 | 0.5% | 9.305 | 1.6% | -1.4% | pass | uncontrolled |
| sweep-1000-t16-fp64 | fp64 | 16 | 1000 | 5.311 | 0.6% | 5.336 | 1.4% | +0.5% | pass |  |
| sweep-1000-t32-fp64 | fp64 | 32 | 1000 | 3.290 | 2.0% | 3.306 | 0.5% | +0.5% | pass |  |
| sweep-1000-t64-fp64 | fp64 | 64 | 1000 | 3.124 | 2.3% | 3.137 | 1.2% | +0.4% | pass | uncontrolled |
| sweep-1000-t1-fp32 | fp32 | 1 | 1000 | 51.961 | 1.9% | 51.724 | 1.4% | -0.5% | pass |  |
| sweep-1000-t2-fp32 | fp32 | 2 | 1000 | 27.815 | 1.3% | 28.082 | 0.3% | +1.0% | pass |  |
| sweep-1000-t4-fp32 | fp32 | 4 | 1000 | 14.582 | 1.0% | 14.593 | 0.3% | +0.1% | pass |  |
| sweep-1000-t8-fp32 | fp32 | 8 | 1000 | 7.717 | 0.3% | 7.737 | 1.1% | +0.3% | pass | uncontrolled |
| sweep-1000-t16-fp32 | fp32 | 16 | 1000 | 4.533 | 1.6% | 4.555 | 0.8% | +0.5% | pass | uncontrolled |
| sweep-1000-t32-fp32 | fp32 | 32 | 1000 | 2.754 | 1.2% | 2.766 | 2.3% | +0.4% | pass | uncontrolled |
| sweep-1000-t64-fp32 | fp32 | 64 | 1000 | 2.739 | 2.2% | 2.807 | 3.8% | +2.5% | pass | noisy,uncontrolled |
| graph-97336-t16-fp32 | fp32 | 16 | 97336 | 359.292 | 1.2% | 358.542 | 0.5% | -0.2% | pass |  |
