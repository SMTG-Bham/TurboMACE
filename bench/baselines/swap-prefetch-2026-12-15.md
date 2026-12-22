# Swap Monte Carlo prefetch on a B200 (15 December 2026, #793)

`python -m bench.swap_prefetch ~/models/omat-0-medium.tmace --device cuda:0 --precision fp32 fp64 --k 1 2 4 8 16 auto
--walkers 1 8 16 --attempts 512 --rounds 4` on one NVIDIA B200 (Baskerville `ncr-gpu06`, shared node, 16 cores of the
job), torch 2.9.1+cu130, MACE-OMAT-0 medium. Raw rows: [`swap-prefetch-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/swap-prefetch-2026-12-15.json).

Median ms per **consumed** swap attempt over 4 rounds of 512 attempts (seeds 342–345, alternating order, after a
warm-up round), including the initial energy, copies, stream bookkeeping and discarded candidates. `p` is the
acceptance. The walker columns run `prefetch=1` with 8 or 16 independent walkers in each call, per attempt over all
walkers.

**fp32**

| Case | T (K) | p | k=1 | k=2 | k=4 | k=8 | k=16 | auto | 8 walkers | 16 walkers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NaCl 8 | 300 | 0.000 | 0.434 | 0.303 | 0.185 | 0.130 | 0.103 | 0.112 | 0.121 | 0.095 |
| NaCl 64, antisite pair | 600 | 0.006 | 0.513 | 0.392 | 0.248 | 0.169 | 0.124 | 0.138 | 0.159 | 0.110 |
| CuNi 32 | 50 | 0.041 | 0.569 | 0.397 | 0.263 | 0.191 | 0.166 | 0.191 | 0.152 | 0.108 |
| CuNi 32 | 2000 | 0.915 | 0.571 | 0.732 | 0.902 | 1.156 | 1.645 | 0.581 | 0.152 | 0.108 |

**fp64**

| Case | T (K) | p | k=1 | k=2 | k=4 | k=8 | k=16 | auto | 8 walkers | 16 walkers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NaCl 8 | 300 | 0.000 | 0.457 | 0.299 | 0.190 | 0.133 | 0.104 | 0.113 | 0.126 | 0.098 |
| NaCl 64, antisite pair | 600 | 0.006 | 0.541 | 0.417 | 0.261 | 0.176 | 0.130 | 0.144 | 0.163 | 0.115 |
| CuNi 32 | 50 | 0.041 | 0.591 | 0.411 | 0.275 | 0.202 | 0.175 | 0.203 | 0.161 | 0.114 |
| CuNi 32 | 2000 | 0.915 | 0.594 | 0.758 | 0.944 | 1.224 | 1.738 | 0.605 | 0.161 | 0.114 |

## Findings

- **Rare acceptance:** prefetching cuts the time per attempt by up to 4.2× (NaCl 8, `k = 16`). The cost per call is
  nearly flat up to 16 candidates of 8–64 atoms.
- **High acceptance:** it loses. At 91.5% acceptance `k = 8` is 2.0× slower than `k = 1`, with 7.3 candidates
  evaluated per consumed attempt.
- **`auto`** is within 2% of `k = 1` at high acceptance (one probe at `k = 4` early in the run), and 3.0–4.0× faster
  than `k = 1` at rare acceptance, short of the best fixed `k` because it starts at `k = 1` and ramps up.
- **The block model holds:** measured mean blocks match `(1 − (1 − p)^k) / p` at the measured `p` to within 1% up to
  `k = 8`, and 9% at `k = 16` for CuNi at 50 K, where `p` falls during the run.
- **Packing walkers** is the better use of a batch when there are independent walkers: 16 walkers at `k = 1` are as
  fast per attempt as one walker at `k = 16` when nothing is accepted, and 5× faster at high acceptance.
  Prefetching is for few walkers.
- **Decisions:** every final configuration and acceptance count matched `k = 1` except one: fp32 CuNi at 2000 K
  with `k = 16`, where a decision within rounding of the threshold flipped. That is why prefetch stays opt-in.
- **Memory:** PyTorch's peak allocation stayed ≤ 1 MiB for every row. The candidates are small structures.

## Other checks

- **`prefetch=1` against main 239c6cc2:** 0.4–0.8% slower (NaCl 8 and CuNi 32 at 2000 K, fp32 and fp64, 256
  attempts, 8 alternating rounds), with identical decisions. The host overhead per attempt is the same with a mock
  model (49.7 against 49.8 µs).
- **Long runs in fp32 (CuNi 32, 64 walkers × 4,096 attempts at 600 K and 50 K; 4 walkers × 2,048 at 50 K and 300 K;
  1 walker × 2,048 at 50 K), `auto` against `k = 1` with the same seeds:** every final configuration and acceptance
  count is identical. Final energies differ by at most 5.2e-6 eV (batch-shape rounding). With 4 walkers at 50 K,
  `auto` is 3.0× faster; with one walker, 4.7×. With 64 walkers it chooses `k ≈ 1`, and the wall time is unchanged.
