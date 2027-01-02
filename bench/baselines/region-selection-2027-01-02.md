# Host work in regional alloy swaps

[Regional corrections #1099](https://github.com/SMTG-Bham/TurboMACE/issues/1099) ·
[Shell surrogate #794](https://github.com/SMTG-Bham/TurboMACE/issues/794) ·
[Raw data, drivers and checks](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/0d88133c8ee2ade3992a612a1bd82df03656be73/bench/baselines/region-selection-2027-01-02)

The host repeatedly gathers shuffled positions and scores a pair of sites.
Keeping three contiguous coordinate rows reduces the work of each gather.
Two outgoing neighbour rows supply the shell energy change. They retain
their proposal order, including repeated periodic neighbours and the
half-weight terms where both ends belong to the proposal.

## Host timings

One CPU thread on a shared EPYC 9V74. Each row is the median of 32 pairs,
after a warmup, with alternating first worker. A block selects spheres,
tries 16 swaps per sphere, finds the site energies that might change and
groups the corrections. This excludes graph construction and all model
evaluations. The radius is 5.4 Å.

| Sites | Gap (Å) | Selection before / after (ms) | Host block before / after (ms) | Speed ratio |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 14 | 0.574 / 0.386 | 1.821 / 1.520 | 1.20× |
| 2,048 | 17 | 0.515 / 0.330 | 1.290 / 1.003 | 1.29× |
| 2,048 | 0 | 1.590 / 1.036 | 6.049 / 4.909 | 1.23× |
| 5,324 | 14 | 1.090 / 0.634 | 2.511 / 1.914 | 1.31× |
| 5,324 | 17 | 1.100 / 0.596 | 2.540 / 1.849 | 1.37× |
| 5,324 | 0 | 5.695 / 2.992 | 16.727 / 12.936 | 1.29× |
| 10,976 | 14 | 2.846 / 1.382 | 7.141 / 5.479 | 1.30× |
| 10,976 | 17 | 2.105 / 1.081 | 4.636 / 3.305 | 1.40× |
| 10,976 | 0 | 17.509 / 7.330 | 40.711 / 27.909 | 1.46× |

The 10,976-site host block at a gap of 14 Å covered 1.54 to 2.00 million
sites/s. Peak worker RSS across the recording was 1159.0 and 1160.5 MiB.
Every pair agreed on the ordered sites, proposal counts and costs, final
occupation, affected rows and correction groups.

## Complete 256-site chains

Equiatomic FCC CuNi at 3.60 Å, rattled by 0.02 Å with seed 3, MP-0b2-small
fp64, 1200 K. The surrogate uses two shells and unlike-pair energies
−0.007 and +0.002 eV. Twelve blocks with 16 trials per region, a 3 Å radius
and a global block every fifth block. Each chain includes setup, model
evaluations and observations. Both Python trees (`7e66bef15`, `64b7a9f4a`)
used the same Release extension.

The two persistent workers gave noisy whole-chain times. For example, the
median grew from 318 to 346 ms for full evaluation at 14 Å. With stored
sums and a zero gap it fell from 1081 to 819 ms. A second comparison
switched just the three modified methods on the same model in one process.
It alternated ABBA and BAAB for 16 seeds per row. Each entry below is the
median of the two-run means. The site rate counts a site's participation
once per block.

| Evaluation | Gap (Å) | Selection and proposals (ms) | Total (ms) | Site-blocks/s |
| --- | ---: | ---: | ---: | ---: |
| Full | 0 | 34.56 / 25.62 | 410 / 413 | 7486 / 7443 |
| Full | 14 | 14.61 / 10.43 | 348 / 339 | 8815 / 9066 |
| Full | Separated | 15.15 / 12.73 | 339 / 343 | 9063 / 8946 |
| Stored | 0 | 31.07 / 24.26 | 756 / 769 | 4066 / 3996 |
| Stored | 14 | 12.39 / 11.35 | 565 / 503 | 5441 / 6101 |
| Stored | Separated | 14.09 / 13.11 | 525 / 539 | 5852 / 5696 |

The shared process peaked at 620.3 MiB. All recorded occupations, energies,
acceptance counts and model call counts matched, including the common
seeds across experiments. Selection and proposals took less time in
every schedule. For total time the fourth to thirteenth ordered paired
ratios spanned one in every row. These measurements establish a host
saving only. The device comparison needs independent equilibrated starts,
an observable-specific sampling rate, the pilot cost and peak memory.
