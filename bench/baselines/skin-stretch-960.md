# Device Verlet reuse under translations and cell motion

17 December 2026 · #960 · MP-0 medium, fp64

## Packaged CUDA MD detector

Baskerville B200 job 1021089 tested the implementation at
`96ce999f828b34550402e4105fe152601d5c396c` with CUDA 13.3,
PyTorch 2.15.0+cu132 and the two Si structures described below.
The fixed-cell case accepts the cached Cartesian reference directly.
Run `python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 12`.
Every pair measures `TM_MD_STRETCH=0` and the default in alternating
order, including setup and capture. Each uses the same initial conditions
for 192 steps. These observations on a shared node measure MD wall time.
They do not establish a speedup for ordinary force calls.

Columns show the original and automatic medians for wall time,
throughput and list builds. Peak PyTorch allocation is the maximum
over runs, excluding native allocations. Time saved is the median of
the 12 paired savings, so its sign may differ from the change between
individual medians. Wins count the pairs in which the default was faster.

| Motion | Wall ms | Atom-steps/s | List builds | Peak MiB | Time saved | Wins |
|---|---:|---:|---:|---:|---:|---:|
| NVE | 73.97 → 74.07 | 830644 → 829500 | 7 → 7 | 0.875 → 0.875 | −0.13% | 4/12 |
| NPT | 101.46 → 101.26 | 605531 → 606729 | 8 → 8 | 32.887 → 32.887 | −0.70% | 5/12 |
| Imposed shear | 106.62 → 106.84 | 576256 → 575049 | 10 → 10 | 32.922 → 32.922 | 0.07% | 6/12 |
| Imposed rotation | 291.80 → 111.27 | 210555 → 552165 | 39 → 8 | 32.888 → 32.888 | 61.80% | 11/12 |
| Imposed translation | 252.92 → 109.83 | 242920 → 559460 | 34 → 8 | 32.887 → 32.888 | 56.63% | 12/12 |
| NVE with drift | 98.62 → 83.10 | 622969 → 739376 | 33 → 9 | 0.856 → 0.856 | 16.02% | 11/12 |

Rollbacks fell from 38 to 2 under rotation and from 33 to 2 under
translation. Both drift runs had zero rollbacks. Separate 48-step
checks compared the final geometries and recomputed the model outputs
with zero skin. Maximum absolute differences were 3.56e-15 Å in positions,
5.69e-14 eV in total energy, 2.74e-14 eV/Å in forces and 2.00e-17 eV/Å³
in stress. The packaged path was tested on B200. The A100 numbers below
are for the standalone prototype only.

## Earlier standalone experiment

Keep the current rule for ordinary simulations. Paying for a tighter test on
every step slowed fixed-cell MD and NPT. Frequent speculative rollbacks can
identify imposed rigid rotation or translation cheaply. For fixed cells with
centre-of-mass projection disabled, observing rebuild intervals works better
than waiting for rollbacks. Neither signal proves that the motion is rigid.
The extra bound still checks every step after switching.

## Method

Run from a checkout at `037fd6185e0aaba7f1dcad7a64285a34969c38af` with
the engine built from `b6dea54937a6a149bf0487e06f95fd1d1d5ca34e`. Only
benchmark files changed. Use CUDA 12.6 and PyTorch 2.7.1 on the A100 and
CUDA 13.3 and PyTorch 2.15.0+cu132 on the B200. MP-0 medium model SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.

```sh
nvcc -O3 -arch=sm_80 -shared -Xcompiler=-fPIC bench/skin_stretch.cu -o stretch.so
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m bench.skin_stretch --model mp0_medium.tmace --count-replays --rounds 6
python -m bench.skin_stretch --model mp0_medium.tmace --count-replays --adaptive --rounds 12
```

Use `sm_100` for the B200. Both runs compare the current driver against
a translation test and a minimum-stretch test, in all six permutations.
The second repeats all permutations twice. These are shared-node
observations. The clocks include setup and capture of each simulation,
all rebuilds and rollbacks, logging and the final synchronisation. They
exclude model load, fixture construction and a warm-up of 16 steps per
case and rule. No entry is a standalone inference time.

- The batch contains two periodic diamond Si cells with 256 and 64 atoms,
  lattice parameter 5.48 Å, 0.035 Å random displacement, a 0.5 Å skin and
  192 steps of 1 fs at initial 350 K. Fixed means NVE. NPT uses Langevin
  with isotropic stochastic cell rescaling. Rotation, translation and
  shear impose an additional post-step motion in NPT (0.01 radians,
  0.04 Å or 0.0008 shear per step). These are artificial workload probes.
- Drift uses fixed-cell NVE with two independent initial velocity boosts
  (+0.04 and −0.03 Å/fs), thermal velocities and `fix_com=False`.
  The boost is applied once. The relaxation cases use 36 L-BFGS updates
  with fixed or exponential cell coordinates and a force target of
  1e-8 eV/Å. This tests a fixed work budget, not time to convergence.
- With row-vector cells, let `F = inv(C0) C`. For each system remove the
  mean of the nonaffine displacements from the affine reference positions.
  Let `d` be the sum of the two largest remaining norms from distinct
  atoms and `R` the list radius. A missing edge stays outside the physical
  cutoff if `s R - d` exceeds it, including a roundoff guard. Translation
  uses `s = 1 - ||F-I||_F`. Stretch uses a lower bound on the smallest
  singular value capped at one. Four Jacobi sweeps on the Gram matrix
  precede a Gershgorin bound, charging the residual off-diagonal terms.
  Fixed cells have unit stretch. One CUDA block scans the packed atoms
  for each system. This prototype does not target large system counts.
- The MD integrator still computes its ordinary bound. The benchmark
  overwrites the device decision before the usual status read. Relaxation
  substitutes the new decision before its existing sync. In selective
  mode the alternate pre-step graph is captured only after two rollbacks
  within 16 steps on a changing cell or two rebuilds within 16 steps with
  fixed cells and retained momentum. Another closely spaced failure
  restores the previous graph. The trigger uses existing host information.
  Selective mode leaves relaxation alone.
- Fully periodic cells only. The explicit partial-periodicity test uses
  the existing rule. Nonfinite and ill-conditioned inputs, an atom moving
  by a lattice period and a self-image entering the cutoff under compression
  all rejected unsafe reuse. Two sets of 64 cell transforms were checked
  against a NumPy reference. Sixteen accepted mixed-batch inputs were
  checked against fresh active atom and image tuples and all three energy,
  force and strain outputs. Forced overlong chunks produced seven undos
  each in the two fixed-cell and two NPT checks. The selective cases also
  compare final positions, cells and fresh outputs with single-step runs.

## Reading the results

Wall times and throughput are medians. Savings are medians of paired
percentages relative to the current rule in that run. Wins count pairs
with shorter wall time. Negative values mean slower. Syncs count
driver-reported host synchronisations. Replays count calls to PyTorch
CUDA graph replay in a separate untimed audit, including integrator and
relaxation graphs but excluding internal C++ engine graphs. Undos count
speculative chunk rollbacks. Peak MiB is the maximum PyTorch allocator
peak across timed runs and excludes the native engine's allocations.

## Prior measurements and checks

The always-on implementation at `e684f939` was compared to the current
rule in jobs 1020347 (B200) and 64982223 (A100-SXM4-80GB). Job 64982223
then ran `4542d24f` with selective activation for variable cells,
also measured on B200 in job 1020388. Both used the identical model
and input protocol above, without the drift case or the additional
untimed replay audit.

| GPU | Policy | Fixed NVE | NPT | Rotation | Translation | Shear | Fixed relaxation | Cell relaxation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | Always stretch | −2.15% | −1.85% | 63.51% | 57.93% | −0.80% | −0.60% | 0.50% |
| A100 | Selective stretch | −0.10% | 0.00% | 61.13% | 55.66% | 0.16% | 0.03% | 0.00% |
| B200 | Always stretch | −3.59% | −1.73% | 64.03% | 58.74% | −1.58% | −1.26% | 0.45% |
| B200 | Selective stretch | −0.06% | 0.03% | 61.66% | 56.47% | −0.72% | 0.01% | 0.03% |

The first BlueBEAR attempt (64982052) imported an unrelated editable
extension and failed before timing. The accepted jobs asserted that
the native extension was loaded from the clean build. The B200
control and candidate came from the same Conda environment.

## BlueBEAR A100-SXM4-80GB

The first job (64982223) ran all the requested simulation types in a single
allocation, before adding the fixed-cell drift control. The table reports
MD pre-step graph launches (including abandoned speculative steps). The
relaxation driver has no MD pre-step graph. No separate replay audit was
used in this first job. Peak absolute deviations across both runs were
2.28e-13 eV for energy, 3.52e-14 eV/Å for forces and 5.16e-14 eV for strain
derivatives. The selective test reduced rollbacks from 38 to two during
rotation and 33 to two during translation.

### Always on, revision e684f939

| Case | Rule | ms | Rebuilds | Syncs | Pre | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 141.77 | 7 | 38 | 192 | 0 | 0.433 | 41.38 | — | — |
| fixed | translation | 144.84 | 7 | 40 | 192 | 0 | 0.424 | 41.38 | -2.07% | 0/6 |
| fixed | stretch | 144.81 | 7 | 40 | 192 | 0 | 0.424 | 41.38 | -2.15% | 0/6 |
| npt | current | 169.04 | 8 | 44 | 192 | 0 | 0.363 | 260.77 | — | — |
| npt | translation | 172.31 | 8 | 47 | 192 | 0 | 0.357 | 252.65 | -1.91% | 0/6 |
| npt | stretch | 172.24 | 8 | 46 | 192 | 0 | 0.357 | 244.53 | -1.85% | 0/6 |
| rotation | current | 474.61 | 39 | 79 | 558 | 38 | 0.129 | 268.90 | — | — |
| rotation | translation | 482.64 | 39 | 79 | 559 | 38 | 0.127 | 268.90 | -1.60% | 0/6 |
| rotation | stretch | 173.36 | 7 | 44 | 192 | 0 | 0.354 | 268.90 | 63.51% | 6/6 |
| translation | current | 409.15 | 34 | 69 | 487 | 33 | 0.150 | 268.90 | — | — |
| translation | translation | 172.37 | 8 | 47 | 192 | 0 | 0.356 | 268.90 | 57.92% | 6/6 |
| translation | stretch | 172.46 | 8 | 46 | 192 | 0 | 0.356 | 268.90 | 57.93% | 6/6 |
| shear | current | 174.80 | 10 | 48 | 192 | 0 | 0.351 | 268.94 | — | — |
| shear | translation | 177.99 | 10 | 50 | 192 | 0 | 0.345 | 268.94 | -1.83% | 1/6 |
| shear | stretch | 176.14 | 9 | 46 | 192 | 0 | 0.349 | 268.94 | -0.80% | 1/6 |
| relax-fixed | current | 103.31 | 1 | 38 | 0 | 0 | 0.110 | 270.14 | — | — |
| relax-fixed | translation | 104.00 | 1 | 38 | 0 | 0 | 0.109 | 270.13 | -0.68% | 0/6 |
| relax-fixed | stretch | 103.95 | 1 | 38 | 0 | 0 | 0.109 | 270.13 | -0.60% | 0/6 |
| relax-cell | current | 133.00 | 1 | 38 | 0 | 0 | 0.087 | 270.97 | — | — |
| relax-cell | translation | 132.19 | 1 | 38 | 0 | 0 | 0.087 | 270.97 | 0.53% | 6/6 |
| relax-cell | stretch | 132.30 | 1 | 38 | 0 | 0 | 0.087 | 270.97 | 0.50% | 6/6 |

### Selective, revision 4542d24f

| Case | Rule | ms | Rebuilds | Syncs | Pre | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 139.23 | 7 | 38 | 192 | 0 | 0.441 | 106.38 | — | — |
| fixed | adaptive-translation | 139.27 | 7 | 38 | 192 | 0 | 0.441 | 106.38 | -0.04% | 4/12 |
| fixed | adaptive-stretch | 139.41 | 7 | 38 | 192 | 0 | 0.441 | 106.38 | -0.10% | 3/12 |
| npt | current | 168.53 | 8 | 44 | 192 | 0 | 0.365 | 268.90 | — | — |
| npt | adaptive-translation | 168.43 | 8 | 44 | 192 | 0 | 0.365 | 268.90 | 0.06% | 8/12 |
| npt | adaptive-stretch | 168.67 | 8 | 44 | 192 | 0 | 0.364 | 268.90 | 0.00% | 6/12 |
| rotation | current | 474.20 | 39 | 79 | 558 | 38 | 0.130 | 268.90 | — | — |
| rotation | adaptive-translation | 475.33 | 39 | 79 | 558 | 38 | 0.129 | 268.90 | -0.13% | 2/12 |
| rotation | adaptive-stretch | 184.26 | 8 | 43 | 207 | 2 | 0.333 | 268.90 | 61.13% | 12/12 |
| translation | current | 408.98 | 34 | 69 | 487 | 33 | 0.150 | 268.90 | — | — |
| translation | adaptive-translation | 181.23 | 8 | 45 | 206 | 2 | 0.339 | 268.90 | 55.66% | 12/12 |
| translation | adaptive-stretch | 181.52 | 8 | 44 | 206 | 2 | 0.338 | 268.90 | 55.66% | 12/12 |
| shear | current | 174.98 | 10 | 48 | 192 | 0 | 0.351 | 268.94 | — | — |
| shear | adaptive-translation | 174.95 | 10 | 48 | 192 | 0 | 0.351 | 268.94 | 0.05% | 7/12 |
| shear | adaptive-stretch | 174.54 | 10 | 48 | 192 | 0 | 0.352 | 268.94 | 0.16% | 10/12 |
| relax-fixed | current | 103.79 | 1 | 38 | 0 | 0 | 0.109 | 270.14 | — | — |
| relax-fixed | adaptive-translation | 103.88 | 1 | 38 | 0 | 0 | 0.109 | 270.14 | -0.10% | 5/12 |
| relax-fixed | adaptive-stretch | 103.94 | 1 | 38 | 0 | 0 | 0.109 | 270.14 | 0.03% | 7/12 |
| relax-cell | current | 133.66 | 1 | 38 | 0 | 0 | 0.086 | 270.97 | — | — |
| relax-cell | adaptive-translation | 133.64 | 1 | 38 | 0 | 0 | 0.086 | 270.97 | -0.05% | 5/12 |
| relax-cell | adaptive-stretch | 133.71 | 1 | 38 | 0 | 0 | 0.086 | 270.97 | 0.00% | 6/12 |

## Baskerville B200

Job 1020429 measured the always-on rules. Job 1020425 measured selective
activation. Both used revision `037fd618`. Across the fresh and rollback
checks in these runs, maximum absolute differences were zero for energy,
2.71e-14 eV/Å for a force component and 3.91e-14 eV for a strain derivative.
The fixed-cell drift trial cut rebuilds from 33 to nine and host syncs from
130 to 48. Translation alone was enough in this case. The selective
translation-only graph fell back on imposed rotation after 15 alternate
pre-step launches. The stretch variant remained active on that workload.

### Always on

| Case | Rule | ms | Rebuilds | Syncs | Replays | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 74.49 | 7 | 38 | 384 | 0 | 0.825 | 0.75 | — | — |
| fixed | translation | 77.17 | 7 | 40 | 384 | 0 | 0.796 | 0.75 | -3.64% | 0/6 |
| fixed | stretch | 77.20 | 7 | 40 | 384 | 0 | 0.796 | 0.75 | -3.46% | 0/6 |
| npt | current | 101.38 | 8 | 44 | 384 | 0 | 0.606 | 32.77 | — | — |
| npt | translation | 103.95 | 8 | 47 | 384 | 0 | 0.591 | 32.78 | -2.55% | 0/6 |
| npt | stretch | 104.10 | 8 | 46 | 384 | 0 | 0.590 | 32.78 | -2.70% | 1/6 |
| rotation | current | 295.41 | 39 | 79 | 1078 | 38 | 0.208 | 32.78 | — | — |
| rotation | translation | 302.18 | 39 | 79 | 1080 | 38 | 0.203 | 32.78 | -2.19% | 0/6 |
| rotation | stretch | 105.97 | 7 | 44 | 384 | 0 | 0.580 | 32.78 | 64.11% | 6/6 |
| translation | current | 253.46 | 34 | 69 | 941 | 33 | 0.242 | 32.78 | — | — |
| translation | translation | 105.53 | 8 | 47 | 384 | 0 | 0.582 | 32.78 | 58.63% | 6/6 |
| translation | stretch | 105.55 | 8 | 46 | 384 | 0 | 0.582 | 32.78 | 58.60% | 6/6 |
| shear | current | 107.59 | 10 | 48 | 384 | 0 | 0.571 | 32.81 | — | — |
| shear | translation | 109.39 | 10 | 50 | 384 | 0 | 0.562 | 32.81 | -1.58% | 0/6 |
| shear | stretch | 109.40 | 9 | 46 | 384 | 0 | 0.562 | 32.81 | -1.16% | 1/6 |
| drift | current | 99.25 | 33 | 130 | 384 | 0 | 0.619 | 0.74 | — | — |
| drift | translation | 80.90 | 7 | 39 | 384 | 0 | 0.759 | 0.74 | 18.50% | 6/6 |
| drift | stretch | 81.01 | 7 | 39 | 384 | 0 | 0.758 | 0.74 | 18.20% | 6/6 |
| relax-fixed | current | 87.69 | 1 | 38 | 37 | 0 | 0.129 | 33.44 | — | — |
| relax-fixed | translation | 88.84 | 1 | 38 | 37 | 0 | 0.128 | 33.44 | -1.34% | 0/6 |
| relax-fixed | stretch | 88.88 | 1 | 38 | 37 | 0 | 0.127 | 33.44 | -1.38% | 0/6 |
| relax-cell | current | 114.22 | 1 | 38 | 113 | 0 | 0.101 | 34.25 | — | — |
| relax-cell | translation | 113.46 | 1 | 38 | 113 | 0 | 0.102 | 34.25 | 0.66% | 6/6 |
| relax-cell | stretch | 113.59 | 1 | 38 | 113 | 0 | 0.101 | 34.25 | 0.60% | 6/6 |

### Selective

| Case | Rule | ms | Rebuilds | Syncs | Replays | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 74.19 | 7 | 38 | 384 | 0 | 0.828 | 0.75 | — | — |
| fixed | translation | 74.34 | 7 | 38 | 384 | 0 | 0.827 | 0.75 | -0.12% | 5/12 |
| fixed | stretch | 74.31 | 7 | 38 | 384 | 0 | 0.827 | 0.75 | -0.10% | 4/12 |
| npt | current | 101.39 | 8 | 44 | 384 | 0 | 0.606 | 32.77 | — | — |
| npt | translation | 101.00 | 8 | 44 | 384 | 0 | 0.608 | 32.77 | -0.05% | 6/12 |
| npt | stretch | 101.57 | 8 | 44 | 384 | 0 | 0.605 | 32.77 | -0.14% | 5/12 |
| rotation | current | 292.26 | 39 | 79 | 1078 | 38 | 0.210 | 32.78 | — | — |
| rotation | translation | 294.85 | 39 | 79 | 1078 | 38 | 0.208 | 32.78 | -0.29% | 2/12 |
| rotation | stretch | 111.95 | 8 | 43 | 412 | 2 | 0.549 | 32.78 | 61.75% | 12/12 |
| translation | current | 251.17 | 34 | 69 | 941 | 33 | 0.245 | 32.78 | — | — |
| translation | translation | 109.95 | 8 | 45 | 410 | 2 | 0.559 | 32.78 | 56.23% | 12/12 |
| translation | stretch | 109.97 | 8 | 44 | 410 | 2 | 0.559 | 32.78 | 56.32% | 12/12 |
| shear | current | 107.18 | 10 | 48 | 384 | 0 | 0.573 | 32.81 | — | — |
| shear | translation | 108.65 | 10 | 48 | 384 | 0 | 0.565 | 32.81 | -1.43% | 2/12 |
| shear | stretch | 107.29 | 10 | 48 | 384 | 0 | 0.573 | 32.81 | -0.10% | 5/12 |
| drift | current | 99.63 | 33 | 130 | 384 | 0 | 0.617 | 0.74 | — | — |
| drift | translation | 83.79 | 9 | 48 | 384 | 0 | 0.733 | 0.74 | 15.90% | 12/12 |
| drift | stretch | 83.76 | 9 | 48 | 384 | 0 | 0.734 | 0.74 | 16.04% | 12/12 |
| relax-fixed | current | 87.65 | 1 | 38 | 37 | 0 | 0.129 | 33.44 | — | — |
| relax-fixed | translation | 87.71 | 1 | 38 | 37 | 0 | 0.129 | 33.44 | -0.06% | 3/12 |
| relax-fixed | stretch | 87.71 | 1 | 38 | 37 | 0 | 0.129 | 33.44 | -0.07% | 5/12 |
| relax-cell | current | 114.30 | 1 | 38 | 113 | 0 | 0.101 | 34.25 | — | — |
| relax-cell | translation | 114.39 | 1 | 38 | 113 | 0 | 0.101 | 34.25 | -0.09% | 4/12 |
| relax-cell | stretch | 114.43 | 1 | 38 | 113 | 0 | 0.101 | 34.25 | -0.16% | 4/12 |

### Longer selective runs

Job 1020454 repeated three cases at 768 steps with `037fd618`,
`--count-replays --adaptive --rounds 6 --steps 768 --cases fixed npt drift`.
The extra graph never ran for ordinary NVE or NPT. Treat the corresponding
variation as noise. The boost was applied only at initialisation. Translation
alone recovered the drift benefit.

| Case | Rule | ms | Rebuilds | Syncs | Replays | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 285.14 | 27 | 149 | 1537 | 1 | 0.862 | 0.75 | — | — |
| fixed | translation | 285.04 | 27 | 149 | 1537 | 1 | 0.862 | 0.75 | 0.00% | 3/6 |
| fixed | stretch | 285.02 | 27 | 149 | 1537 | 1 | 0.862 | 0.75 | 0.07% | 4/6 |
| npt | current | 391.44 | 32 | 178 | 1537 | 1 | 0.628 | 32.78 | — | — |
| npt | translation | 391.24 | 32 | 178 | 1537 | 1 | 0.628 | 32.78 | 0.09% | 3/6 |
| npt | stretch | 388.57 | 32 | 178 | 1537 | 1 | 0.633 | 32.78 | 0.83% | 4/6 |
| drift | current | 372.86 | 129 | 514 | 1536 | 0 | 0.659 | 0.74 | — | — |
| drift | translation | 303.92 | 28 | 168 | 1536 | 0 | 0.809 | 0.74 | 18.51% | 6/6 |
| drift | stretch | 304.03 | 28 | 168 | 1536 | 0 | 0.808 | 0.74 | 18.45% | 6/6 |

### Driver regression checks

Baskerville job 1020453 on the same sources passed all 21 selected checks
(38 deselected).

```sh
python -m pytest -q -W ignore tests/backends/cuda/test_cuda_md_fused.py \
    tests/backends/cuda/test_cuda_rebuild_path.py tests/md/test_md.py \
    -k "fused or step_graph or rebuild_path"
```

## Follow-up on NVIDIA A100-SXM4-80GB

BlueBEAR job 64982370 ran the final revision `037fd618` of both protocols,
including the drift case and separate PyTorch replay counts. Maximum
differences were 2.274e-13 eV for energy, 3.059e-14 eV/Å for a force
component and 6.217e-14 eV for a strain derivative.

### Always on with replay audit

| Case | Rule | ms | Rebuilds | Syncs | Replays | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 140.64 | 7 | 38 | 384 | 0 | 0.437 | 41.38 | — | — |
| fixed | translation | 143.93 | 7 | 40 | 384 | 0 | 0.427 | 41.38 | -2.10% | 0/6 |
| fixed | stretch | 142.71 | 7 | 40 | 384 | 0 | 0.431 | 41.38 | -1.99% | 0/6 |
| npt | current | 170.33 | 8 | 44 | 384 | 0 | 0.361 | 268.90 | — | — |
| npt | translation | 173.17 | 8 | 47 | 384 | 0 | 0.355 | 268.90 | -1.73% | 1/6 |
| npt | stretch | 173.41 | 8 | 46 | 384 | 0 | 0.354 | 268.90 | -2.04% | 1/6 |
| rotation | current | 477.96 | 39 | 79 | 1078 | 38 | 0.129 | 268.90 | — | — |
| rotation | translation | 486.36 | 39 | 79 | 1080 | 38 | 0.126 | 268.90 | -1.70% | 0/6 |
| rotation | stretch | 174.38 | 7 | 44 | 384 | 0 | 0.352 | 268.90 | 63.48% | 6/6 |
| translation | current | 411.71 | 34 | 69 | 941 | 33 | 0.149 | 268.90 | — | — |
| translation | translation | 173.01 | 8 | 47 | 384 | 0 | 0.355 | 268.90 | 57.95% | 6/6 |
| translation | stretch | 173.61 | 8 | 46 | 384 | 0 | 0.354 | 268.90 | 57.85% | 6/6 |
| shear | current | 176.11 | 10 | 48 | 384 | 0 | 0.349 | 268.94 | — | — |
| shear | translation | 179.03 | 10 | 50 | 384 | 0 | 0.343 | 268.94 | -1.66% | 0/6 |
| shear | stretch | 177.69 | 9 | 46 | 384 | 0 | 0.346 | 268.94 | -0.78% | 0/6 |
| drift | current | 173.16 | 33 | 130 | 384 | 0 | 0.355 | 268.87 | — | — |
| drift | translation | 147.40 | 7 | 39 | 384 | 0 | 0.417 | 268.87 | 14.83% | 6/6 |
| drift | stretch | 147.15 | 7 | 39 | 384 | 0 | 0.418 | 268.87 | 15.03% | 6/6 |
| relax-fixed | current | 105.59 | 1 | 38 | 37 | 0 | 0.107 | 270.14 | — | — |
| relax-fixed | translation | 106.15 | 1 | 38 | 37 | 0 | 0.107 | 270.13 | -0.64% | 0/6 |
| relax-fixed | stretch | 106.04 | 1 | 38 | 37 | 0 | 0.107 | 270.13 | -0.54% | 0/6 |
| relax-cell | current | 135.91 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | — | — |
| relax-cell | translation | 135.28 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | 0.47% | 6/6 |
| relax-cell | stretch | 135.42 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | 0.38% | 6/6 |

### Selective with replay audit

| Case | Rule | ms | Rebuilds | Syncs | Replays | Undos | M atom-steps/s | Peak MiB | Time saved | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | current | 139.45 | 7 | 38 | 384 | 0 | 0.441 | 106.38 | — | — |
| fixed | translation | 139.45 | 7 | 38 | 384 | 0 | 0.441 | 106.38 | 0.01% | 6/12 |
| fixed | stretch | 139.32 | 7 | 38 | 384 | 0 | 0.441 | 106.38 | 0.07% | 9/12 |
| npt | current | 169.15 | 8 | 44 | 384 | 0 | 0.363 | 268.90 | — | — |
| npt | translation | 169.18 | 8 | 44 | 384 | 0 | 0.363 | 268.90 | -0.03% | 5/12 |
| npt | stretch | 169.26 | 8 | 44 | 384 | 0 | 0.363 | 268.90 | -0.06% | 5/12 |
| rotation | current | 476.94 | 39 | 79 | 1078 | 38 | 0.129 | 268.90 | — | — |
| rotation | translation | 476.90 | 39 | 79 | 1078 | 38 | 0.129 | 268.90 | -0.02% | 5/12 |
| rotation | stretch | 185.55 | 8 | 43 | 412 | 2 | 0.331 | 268.90 | 61.07% | 12/12 |
| translation | current | 410.60 | 34 | 69 | 941 | 33 | 0.150 | 268.90 | — | — |
| translation | translation | 182.20 | 8 | 45 | 410 | 2 | 0.337 | 268.90 | 55.63% | 12/12 |
| translation | stretch | 182.23 | 8 | 44 | 410 | 2 | 0.337 | 268.90 | 55.68% | 12/12 |
| shear | current | 175.40 | 10 | 48 | 384 | 0 | 0.350 | 268.94 | — | — |
| shear | translation | 175.67 | 10 | 48 | 384 | 0 | 0.350 | 268.94 | -0.05% | 4/12 |
| shear | stretch | 175.57 | 10 | 48 | 384 | 0 | 0.350 | 268.94 | -0.05% | 4/12 |
| drift | current | 172.90 | 33 | 130 | 384 | 0 | 0.355 | 268.87 | — | — |
| drift | translation | 149.90 | 9 | 48 | 384 | 0 | 0.410 | 268.87 | 13.19% | 12/12 |
| drift | stretch | 149.94 | 9 | 48 | 384 | 0 | 0.410 | 268.87 | 13.14% | 12/12 |
| relax-fixed | current | 104.74 | 1 | 38 | 37 | 0 | 0.108 | 270.14 | — | — |
| relax-fixed | translation | 104.75 | 1 | 38 | 37 | 0 | 0.108 | 270.14 | -0.01% | 6/12 |
| relax-fixed | stretch | 104.81 | 1 | 38 | 37 | 0 | 0.108 | 270.14 | -0.04% | 5/12 |
| relax-cell | current | 135.09 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | — | — |
| relax-cell | translation | 135.16 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | -0.08% | 3/12 |
| relax-cell | stretch | 135.15 | 1 | 38 | 113 | 0 | 0.085 | 270.97 | -0.03% | 5/12 |
