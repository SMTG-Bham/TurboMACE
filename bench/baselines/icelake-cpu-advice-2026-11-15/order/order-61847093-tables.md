## Wall time per call, graph mode: median of the round medians (ms), [min-max of round medians]
| atoms | prec | thr | shuffled | block | natural | morton | morton vs natural | shuffled vs morton | block vs natural |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10985 | fp32 | 1 | 7018.4 [7008.6-7057.5] n3 | 5846.6 [5833.7-5918.1] n3 | 5736.6 [5725.5-5756.5] n3 | 5796.5 [5790.5-5817.2] n3 | +1.0% | +21.1% | +1.9% |
| 10985 | fp32 | 16 | 485.5 [485.3-485.9] n3 | 387.8 [387.6-388.0] n3 | 378.3 [378.0-378.3] n3 | 380.6 [379.9-381.5] n3 | +0.6% | +27.5% | +2.5% |
| 10985 | fp64 | 1 | 11722.9 [11659.7-11750.8] n3 | 10029.9 [10022.9-10075.2] n3 | 10052.4 [10025.9-10055.3] n3 | 9999.2 [9953.3-10019.8] n3 | -0.5% | +17.2% | -0.2% |
| 10985 | fp64 | 16 | 823.3 [821.8-823.3] n3 | 672.0 [670.4-672.0] n3 | 666.8 [666.2-669.1] n3 | 660.8 [660.5-661.9] n3 | -0.9% | +24.6% | +0.8% |
| 98415 | fp32 | 1 | 67920.4 [67567.5-68106.0] n3 | 53500.3 [53424.3-53592.1] n3 | 52174.9 [52144.0-52179.1] n3 | 52001.9 [51946.0-52325.4] n3 | -0.3% | +30.6% | +2.5% |
| 98415 | fp32 | 16 | 4771.5 [4721.5-4779.3] n3 | 3506.0 [3497.5-3514.1] n3 | 3435.1 [3427.8-3436.4] n3 | 3412.1 [3405.4-3418.7] n3 | -0.7% | +39.8% | +2.1% |
| 98415 | fp64 | 1 | 111153.0 [111132.7-111166.2] n3 | 90447.1 [90303.2-90528.0] n3 | 91980.8 [91928.0-91992.8] n3 | 89817.4 [89435.4-89864.2] n3 | -2.4% | +23.8% | -1.7% |
| 98415 | fp64 | 16 | 7849.2 [7837.3-7862.3] n3 | 6034.3 [6034.0-6038.9] n3 | 6162.6 [6145.8-6183.8] n3 | 5919.7 [5918.2-5922.2] n3 | -3.9% | +32.6% | -2.1% |

## Atom-steps/s (median), peak RSS (GB), edges
(10985, 'fp32', 1, 'block'): 1879 atom-steps/s, rss 1.10 GB, edges 812890, in-process spread max 0.0%, nl 60 ms
(10985, 'fp32', 1, 'morton'): 1895 atom-steps/s, rss 1.10 GB, edges 812890, in-process spread max 0.1%, nl 56 ms
(10985, 'fp32', 1, 'natural'): 1915 atom-steps/s, rss 1.10 GB, edges 812890, in-process spread max 0.1%, nl 58 ms
(10985, 'fp32', 1, 'shuffled'): 1565 atom-steps/s, rss 1.10 GB, edges 812890, in-process spread max 0.1%, nl 63 ms
(10985, 'fp32', 16, 'block'): 28327 atom-steps/s, rss 1.49 GB, edges 812890, in-process spread max 0.1%, nl 29 ms
(10985, 'fp32', 16, 'morton'): 28859 atom-steps/s, rss 1.53 GB, edges 812890, in-process spread max 0.2%, nl 28 ms
(10985, 'fp32', 16, 'natural'): 29040 atom-steps/s, rss 1.54 GB, edges 812890, in-process spread max 0.2%, nl 30 ms
(10985, 'fp32', 16, 'shuffled'): 22628 atom-steps/s, rss 1.51 GB, edges 812890, in-process spread max 0.1%, nl 30 ms
(10985, 'fp64', 1, 'block'): 1095 atom-steps/s, rss 1.82 GB, edges 812890, in-process spread max 0.0%, nl 61 ms
(10985, 'fp64', 1, 'morton'): 1099 atom-steps/s, rss 1.82 GB, edges 812890, in-process spread max 0.1%, nl 57 ms
(10985, 'fp64', 1, 'natural'): 1093 atom-steps/s, rss 1.82 GB, edges 812890, in-process spread max 0.1%, nl 59 ms
(10985, 'fp64', 1, 'shuffled'): 937 atom-steps/s, rss 1.82 GB, edges 812890, in-process spread max 0.0%, nl 63 ms
(10985, 'fp64', 16, 'block'): 16346 atom-steps/s, rss 2.26 GB, edges 812890, in-process spread max 0.1%, nl 29 ms
(10985, 'fp64', 16, 'morton'): 16625 atom-steps/s, rss 2.26 GB, edges 812890, in-process spread max 0.1%, nl 29 ms
(10985, 'fp64', 16, 'natural'): 16474 atom-steps/s, rss 2.26 GB, edges 812890, in-process spread max 0.1%, nl 30 ms
(10985, 'fp64', 16, 'shuffled'): 13343 atom-steps/s, rss 2.23 GB, edges 812890, in-process spread max 0.1%, nl 30 ms
(98415, 'fp32', 1, 'block'): 1840 atom-steps/s, rss 6.61 GB, edges 7282710, in-process spread max 0.0%, nl 602 ms
(98415, 'fp32', 1, 'morton'): 1893 atom-steps/s, rss 6.61 GB, edges 7282710, in-process spread max 0.0%, nl 575 ms
(98415, 'fp32', 1, 'natural'): 1886 atom-steps/s, rss 6.61 GB, edges 7282710, in-process spread max 0.0%, nl 555 ms
(98415, 'fp32', 1, 'shuffled'): 1449 atom-steps/s, rss 6.61 GB, edges 7282710, in-process spread max 0.2%, nl 695 ms
(98415, 'fp32', 16, 'block'): 28070 atom-steps/s, rss 7.04 GB, edges 7282710, in-process spread max 0.0%, nl 256 ms
(98415, 'fp32', 16, 'morton'): 28843 atom-steps/s, rss 7.09 GB, edges 7282710, in-process spread max 0.0%, nl 253 ms
(98415, 'fp32', 16, 'natural'): 28650 atom-steps/s, rss 7.03 GB, edges 7282710, in-process spread max 0.0%, nl 253 ms
(98415, 'fp32', 16, 'shuffled'): 20626 atom-steps/s, rss 7.04 GB, edges 7282710, in-process spread max 0.0%, nl 259 ms
(98415, 'fp64', 1, 'block'): 1088 atom-steps/s, rss 11.89 GB, edges 7282710, in-process spread max 0.0%, nl 603 ms
(98415, 'fp64', 1, 'morton'): 1096 atom-steps/s, rss 11.89 GB, edges 7282710, in-process spread max 0.0%, nl 575 ms
(98415, 'fp64', 1, 'natural'): 1070 atom-steps/s, rss 11.89 GB, edges 7282710, in-process spread max 0.0%, nl 557 ms
(98415, 'fp64', 1, 'shuffled'): 885 atom-steps/s, rss 11.89 GB, edges 7282710, in-process spread max 0.0%, nl 695 ms
(98415, 'fp64', 16, 'block'): 16309 atom-steps/s, rss 12.30 GB, edges 7282710, in-process spread max 0.0%, nl 255 ms
(98415, 'fp64', 16, 'morton'): 16625 atom-steps/s, rss 12.32 GB, edges 7282710, in-process spread max 0.0%, nl 252 ms
(98415, 'fp64', 16, 'natural'): 15970 atom-steps/s, rss 12.34 GB, edges 7282710, in-process spread max 0.0%, nl 252 ms
(98415, 'fp64', 16, 'shuffled'): 12538 atom-steps/s, rss 12.32 GB, edges 7282710, in-process spread max 0.1%, nl 259 ms

## Energy per order (eV) and difference from natural
(10985, 'fp32', 1): shuffled -87687.6358432962 (-6.93e-05, rel 7.9e-10), block -87687.6357536602 (+2.03e-05, rel 2.3e-10), natural -87687.6357739487 (+0.00e+00, rel 0.0e+00), morton -87687.6358115735 (-3.76e-05, rel 4.3e-10)
(10985, 'fp32', 16): shuffled -87687.6358432962 (-6.93e-05, rel 7.9e-10), block -87687.6357536602 (+2.03e-05, rel 2.3e-10), natural -87687.6357739487 (+0.00e+00, rel 0.0e+00), morton -87687.6358115735 (-3.76e-05, rel 4.3e-10)
(10985, 'fp64', 1): shuffled -87687.6360838319 (+7.28e-11, rel 8.3e-16), block -87687.6360838320 (+0.00e+00, rel 0.0e+00), natural -87687.6360838320 (+0.00e+00, rel 0.0e+00), morton -87687.6360838319 (+1.60e-10, rel 1.8e-15)
(10985, 'fp64', 16): shuffled -87687.6360838319 (+7.28e-11, rel 8.3e-16), block -87687.6360838320 (+0.00e+00, rel 0.0e+00), natural -87687.6360838320 (+0.00e+00, rel 0.0e+00), morton -87687.6360838319 (+1.60e-10, rel 1.8e-15)
(98415, 'fp32', 1): shuffled -785599.7279241947 (-1.15e-03, rel 1.5e-09), block -785599.7270027437 (-2.31e-04, rel 2.9e-10), natural -785599.7267722059 (+0.00e+00, rel 0.0e+00), morton -785599.7275394615 (-7.67e-04, rel 9.8e-10)
(98415, 'fp32', 16): shuffled -785599.7279241947 (-1.15e-03, rel 1.5e-09), block -785599.7270027437 (-2.31e-04, rel 2.9e-10), natural -785599.7267722059 (+0.00e+00, rel 0.0e+00), morton -785599.7275394615 (-7.67e-04, rel 9.8e-10)
(98415, 'fp64', 1): shuffled -785599.7297429307 (+6.64e-09, rel 8.4e-15), block -785599.7297429350 (+2.33e-09, rel 3.0e-15), natural -785599.7297429374 (+0.00e+00, rel 0.0e+00), morton -785599.7297429353 (+2.10e-09, rel 2.7e-15)
(98415, 'fp64', 16): shuffled -785599.7297429307 (+6.64e-09, rel 8.4e-15), block -785599.7297429350 (+2.33e-09, rel 3.0e-15), natural -785599.7297429374 (+0.00e+00, rel 0.0e+00), morton -785599.7297429353 (+2.10e-09, rel 2.7e-15)

## Forces (mapped back to natural order) and virial against natural, from the saved runs
10985-fp32-shuffled: max|dF| 4.71e-06 eV/A (max|F| 2.01), max|dvirial| 1.40e-04, dE -6.93e-05
10985-fp32-block: max|dF| 4.56e-06 eV/A (max|F| 2.01), max|dvirial| 1.01e-04, dE +2.03e-05
10985-fp32-morton: max|dF| 4.73e-06 eV/A (max|F| 2.01), max|dvirial| 1.13e-04, dE -3.76e-05
10985-fp64-shuffled: max|dF| 1.05e-14 eV/A (max|F| 2.01), max|dvirial| 4.09e-12, dE +7.28e-11
10985-fp64-block: max|dF| 8.16e-15 eV/A (max|F| 2.01), max|dvirial| 7.28e-12, dE +0.00e+00
10985-fp64-morton: max|dF| 9.33e-15 eV/A (max|F| 2.01), max|dvirial| 4.09e-12, dE +1.60e-10
98415-fp32-shuffled: max|dF| 5.27e-06 eV/A (max|F| 2.29), max|dvirial| 1.24e-03, dE -1.15e-03
98415-fp32-block: max|dF| 5.72e-06 eV/A (max|F| 2.29), max|dvirial| 6.20e-04, dE -2.31e-04
98415-fp32-morton: max|dF| 5.14e-06 eV/A (max|F| 2.29), max|dvirial| 1.08e-03, dE -7.67e-04
98415-fp64-shuffled: max|dF| 1.10e-14 eV/A (max|F| 2.29), max|dvirial| 2.04e-10, dE +6.64e-09
98415-fp64-block: max|dF| 1.08e-14 eV/A (max|F| 2.29), max|dvirial| 1.46e-10, dE +2.33e-09
98415-fp64-morton: max|dF| 9.77e-15 eV/A (max|F| 2.29), max|dvirial| 2.40e-10, dE +2.10e-09
