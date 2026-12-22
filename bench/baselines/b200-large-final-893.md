# Large trajectory replay after the neighbour-list changes

The updated build used less time than Symmetrix 0.3.1 in **60/60**
paired comparisons with **42.97% median savings**. On 15 December 2026
jobs 1014773–1014778 replayed all ten inputs on shared Baskerville B200
nodes, using the same frames as the [earlier three passes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-large-893.md).
Each row covers MP-0 medium and MPA-0 in fp32, mixed and fp64.

| System and target | Atoms | TurboMACE ms | Symmetrix ms | Time saved | Wins | No reuse |
|---|---:|---:|---:|---:|---:|---:|
| Si 300 K | 4,096 | 1.467 | 1.929 | 21.81% | 6/6 | 39 |
| Si 300 K | 32,768 | 9.144 | 13.859 | 32.99% | 6/6 | 40 |
| Si 900 K | 4,096 | 1.593 | 3.077 | 48.22% | 6/6 | 65 |
| Si 900 K | 32,768 | 13.193 | 24.391 | 46.89% | 6/6 | 64 |
| Quenched Si 300 K | 4,096 | 1.522 | 2.472 | 26.64% | 6/6 | 40 |
| Quenched Si 300 K | 32,768 | 12.537 | 23.589 | 44.56% | 6/6 | 40 |
| Liquid Al 1,700 K | 4,000 | 1.998 | 3.825 | 46.45% | 6/6 | 94 |
| Liquid Al 1,700 K | 32,000 | 10.957 | 29.912 | 63.37% | 6/6 | 100 |
| CrMnFeCoNi 700 K | 4,000 | 2.427 | 3.979 | 39.02% | 6/6 | 43 |
| CrMnFeCoNi 700 K | 32,000 | 16.543 | 38.552 | 48.64% | 6/6 | 47 |

Both libraries each warmed on 40 frames and then evaluated 120 consecutive
frames in both execution orders. [Per-pair data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-large-final-893.csv)
use the arithmetic mean over all 240 timed host calls, including stalls
and rebuilds. Times in the table are the medians of the six paired means.
Time saved is the median of the six paired percentages. No reuse counts
calls where the same TurboMACE list object was unavailable after the
call, including fresh evaluations and list replacements. The calls
returned energy, forces and stress or virial. Integrator work is outside
the timing. This run compares each library on the same GPU. Results
across separate jobs do not isolate the effect of the code change.

Ten timed frames per pair (600 total) were compared with a separate
fresh TurboMACE evaluation at the same precision. Maximum absolute
differences follow.

| Precision | eV/atom | Force component eV/Å | Stress component eV/Å³ |
|---|---:|---:|---:|
| fp64 | 1.776e-15 | 2.665e-15 | 1.041e-17 |
| mixed | 3.212e-09 | 9.225e-07 | 8.802e-10 |
| fp32 | 7.562e-09 | 9.856e-07 | 9.647e-10 |
