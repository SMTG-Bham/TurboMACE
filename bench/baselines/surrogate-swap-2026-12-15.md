# Block surrogate swaps with a corrected model energy (15 December 2026, #794)

`python -m bench.surrogate_swap ~/models/omat-0-medium.tmace --device cuda:0` on Baskerville: one NVIDIA B200 per job
(`ncr-gpu09`), MACE-OMAT-0 medium in fp64. The CuNi cells are cubic fcc Cu at 3.60 Å repeated r times per axis,
with half the sites Ni, rattled 0.02 Å, at 300 K. The surrogate is `ShellSurrogate`: pair counts in the first two
neighbour shells, fitted by least squares to 64 discarded pilot energies (half random occupations, half random swaps
away from the start).

- **Fit cost and error:** 0.42 s at 256 atoms, with an rmse of
  0.33 meV/atom; 3.7 s at 19,652 atoms.
- **The serial chain** is the same sampler with H = 0 and one step per block, which is `SwapMonteCarlo`'s Metropolis
  kernel. `prefetch="auto"` and `local=True` make that chain's decisions, so they share its τ. Their ms per attempt
  comes from `SwapMonteCarlo.run` (at these sizes `local=True` keeps the full path).
- **τ** is the integrated autocorrelation time (Sokal window, c = 5, with its statistical error), from independent
  chains, each started from its own random occupation, with the first quarter discarded.
- **Effective samples per second** = 1 / (τ × time per block).

Raw rows: [`surrogate-swap-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/surrogate-swap-2026-12-15.json).

## 256 atoms, 8 chains (24,000 serial attempts or 6,000 blocks each)

| atoms | method | k | ms/block | model calls/block | correction acceptance | τ energy (blocks) | τ unlike (blocks) | eff. samples/s energy | eff. samples/s unlike | vs serial (E / unlike) | ⟨unlike⟩ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | serial | 1 | 0.818 | 1.00 | 0.38 | 423 ± 103 | 355 ± 79 | 2.9 | 3.4 | 1.00 / 1.00 | 615 ± 1 |
| 256 | prefetch auto | 1 | 0.678 | 1.00 | 0.38 | 423 ± 103 | 355 ± 79 | 3.5 | 4.2 | 1.21 / 1.21 | 615 ± 1 |
| 256 | local | 1 | 0.816 | 1.00 | 0.38 | 423 ± 103 | 355 ± 79 | 2.9 | 3.5 | 1.00 / 1.00 | 615 ± 1 |
| 256 | surrogate | 1 | 0.437 | 0.45 | 0.65 | 239 ± 87 | 238 ± 87 | 9.6 | 9.6 | 3.31 / 2.79 | 617 ± 2 |
| 256 | surrogate | 2 | 0.651 | 0.69 | 0.59 | 271 ± 105 | 224 ± 79 | 5.7 | 6.9 | 1.96 / 1.99 | 620 ± 2 |
| 256 | surrogate | 4 | 0.867 | 0.90 | 0.53 | 148 ± 42 | 150 ± 43 | 7.8 | 7.7 | 2.70 / 2.23 | 621 ± 2 |
| 256 | surrogate | 16 | 1.459 | 1.00 | 0.23 | 159 ± 47 | 127 ± 34 | 4.3 | 5.4 | 1.50 / 1.57 | 616 ± 2 |

## Same-distribution check: 6 chains each from one equilibrated configuration

The random starts above are not equally well relaxed after the burn-in: the k = 4 mean sat 2.5σ above serial. Rerun
from a common configuration, equilibrated by 30,000 serial attempts, the means agree:

| method | blocks per chain | ⟨unlike⟩ | first half | second half | τ (blocks) |
|---|---:|---:|---:|---:|---:|
| serial | 40,000 | 613.9 ± 1.0 | 614.6 ± 1.4 | 613.1 ± 1.5 | 359 |
| surrogate k = 1 | 20,000 | 613.9 ± 1.8 | 613.5 ± 2.4 | 614.3 ± 2.6 | 493 |
| surrogate k = 4 | 12,000 | 616.5 ± 1.6 | 615.6 ± 2.2 | 617.5 ± 2.3 | 249 |
| surrogate k = 16 | 8,000 | 616.3 ± 1.6 | 616.9 ± 2.2 | 615.6 ± 2.3 | 162 |

This run's τ (493 blocks for k = 1, 249 for k = 4, 162 for k = 16, 359 attempts for serial) differs from the table
above by up to a factor of two: τ, and so each speed-up, is known to within about ±50%.

## 2,048 and 19,652 atoms: per-block cost only

At these sizes no chain relaxes from a random start in the time spent: the means still drift and differ by method.
So the τ values below are not equilibrium autocorrelation times. They are kept only for completeness and the
per-block cost.

| atoms | method | k | ms/block | model calls/block | correction acceptance | τ energy (blocks) | τ unlike (blocks) | eff. samples/s energy | eff. samples/s unlike | vs serial (E / unlike) | ⟨unlike⟩ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | serial | 1 | 1.584 | 1.00 | 0.36 | 1647 ± 1365 | 1603 ± 1310 | 0.4 | 0.4 | 1.00 / 1.00 | 4496 |
| 2,048 | prefetch auto | 1 | 1.593 | 1.00 | 0.36 | 1647 ± 1365 | 1603 ± 1310 | 0.4 | 0.4 | 0.99 / 0.99 | 4496 |
| 2,048 | local | 1 | 1.583 | 1.00 | 0.36 | 1647 ± 1365 | 1603 ± 1310 | 0.4 | 0.4 | 1.00 / 1.00 | 4496 |
| 2,048 | surrogate | 1 | 0.982 | 0.52 | 0.67 | 433 ± 369 | 432 ± 367 | 2.4 | 2.4 | 6.13 / 5.99 | 5083 |
| 2,048 | surrogate | 4 | 1.637 | 0.90 | 0.51 | 430 ± 364 | 429 ± 364 | 1.4 | 1.4 | 3.70 / 3.61 | 4628 |
| 2,048 | surrogate | 16 | 2.238 | 1.00 | 0.22 | 419 ± 350 | 408 ± 337 | 1.1 | 1.1 | 2.78 / 2.78 | 4344 |
| 2,048 | surrogate | 64 | 4.293 | 1.00 | 0.05 | 421 ± 352 | 397 ± 323 | 0.6 | 0.6 | 1.44 / 1.49 | 4479 |
| 19,652 | serial | 1 | 8.822 | 1.00 | 0.65 | 328 ± 396 | 328 ± 396 | 0.3 | 0.3 | 1.00 / 1.00 | 56887 |
| 19,652 | prefetch auto | 1 | 8.865 | 1.00 | 0.65 | 328 ± 396 | 328 ± 396 | 0.3 | 0.3 | 1.00 / 1.00 | 56887 |
| 19,652 | local | 1 | 7.393 | 1.00 | 0.65 | 328 ± 396 | 328 ± 396 | 0.4 | 0.4 | 1.19 / 1.19 | 56887 |
| 19,652 | surrogate | 4 | 8.706 | 0.99 | 0.68 | 163 ± 197 | 164 ± 198 | 0.7 | 0.7 | 2.03 / 2.02 | 56084 |
| 19,652 | surrogate | 16 | 9.271 | 1.00 | 0.48 | 165 ± 199 | 164 ± 198 | 0.7 | 0.7 | 1.89 / 1.90 | 53142 |
| 19,652 | surrogate | 64 | 11.374 | 1.00 | 0.26 | 162 ± 195 | 162 ± 194 | 0.5 | 0.5 | 1.57 / 1.57 | 50936 |

At 19,652 atoms the k = 64 blocks lowered the unlike-pair count from its random value (about 58,950) much further than
the serial chain did, in less time: 50,936 against 56,887 on average over the run. That speeds up relaxation, but it
is not an equilibrium measure.

## Findings

- **Exactness:** the exact block-kernel matrix (unit tests) is reversible for exp(−βE) to 1e-12 with an
  anti-correlated surrogate. Long seeded runs reproduce the Boltzmann frequencies of every occupation, and from a
  common start the GPU chains agree with serial within 1.4σ.
- **256 atoms:** one block costs k cheap steps (about 0.05 ms of host work each) plus a model call in 45–100% of
  blocks. For k = 1–4 the effective samples per second for both observables are 1.3–3.3× serial and about 1.1–2.7×
  `prefetch="auto"`; the spread is τ's uncertainty. At k = 16 and above, the surrogate's error in total-energy changes
  (rmse 0.33 meV/atom, about 85 meV per cell against kT = 26 meV) drops the correction's acceptance to 0.23 and below,
  and the gain falls.
- **Larger cells:** the per-block cost is close to one model call, and the correction's acceptance falls with k as the
  surrogate's error adds up over more swaps. The equilibrium gain could not be measured in this budget.
- **Not recommended yet.** The gain is real but modest, observable-dependent and uncertain, and it relies on the
  surrogate's quality. The sampler stays an opt-in study tool next to `SwapMonteCarlo`.
