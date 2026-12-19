# Direct static structures on Baskerville B200

Jobs 1014601–1014606 ran ordinary TurboMACE compute and the public
Symmetrix 0.3.1 MACEFoundation evaluator on identical silicon structures.
The four cases are the unequal periods, repeating vacancy, isolated
vacancy and slab used in the symmetry report. The available Symmetrix
exports cover silicon. The Si/C partial order case is excluded.
These are warm static calls on shared nodes. All outputs return to the
host. The arms ran in ABBA order, each block with 30 warmup calls and
40 timed calls synchronised individually. Each pair uses the mean of
the two block medians. The table reports median times and median paired
ratios across MP-0 medium and MPA-0, each in fp32, mixed and fp64.

| Case | Atoms | TurboMACE ms | Symmetrix ms | Speedup | Wins |
|---|---:|---:|---:|---:|---:|
| anisotropic | 6,144 | 0.280 | 2.047 | 7.61× | 6/6 |
| vacancy | 13,230 | 0.363 | 4.157 | 11.69× | 6/6 |
| isolated | 32,767 | 2.480 | 9.978 | 4.07× | 6/6 |
| slab | 6,144 | 0.290 | 1.905 | 6.79× | 6/6 |

The CSV records maximum component differences versus a fresh TurboMACE
evaluation with the crystal switch disabled and skin set to zero. It
also includes throughput, process peak RSS, PyTorch allocation peak
and a device-wide memory snapshot. Both engines shared one process.
