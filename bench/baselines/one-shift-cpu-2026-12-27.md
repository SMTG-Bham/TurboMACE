# Exact and OneShift force gradients on CPU, 27 December 2026

[Issue #1073](https://github.com/SMTG-Bham/TurboMACE/issues/1073) asks about
held-out fit errors and replay cost. These checks use MACE-OMAT-0 medium in
fp32 on one AMD EPYC 9V74 CPU thread with PyTorch 2.8.0+cpu. They verify that
the arms use the same inputs. Four updates cannot establish training accuracy
at convergence. CUDA measurements remain open.

## Held-out ethanol errors

Use the rMD17 split 01 files and the [published protocol](hybrid-muon-2026-12-15.md)
with one rate and a shorter search. Train-file rows 512–575 supply 64 examples
for updates and energy calibration. Rows 576–607 supply 32 validation examples.
The test uses 96 examples, rows 384–479 in the test file. The original indices
were disjoint. Each update saw the same eight frames for both estimators and
optimizers. Repeating the exact arms at seed 17 with the previous driver
reproduced all four validation scores and both test MAEs for each optimizer.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
turbomace bench hybrid-muon omat-0-medium.tmace DATA_DIR --device cpu \
    --molecules ethanol --arms adam hybrid --seeds 17 29 51 --rates 3e-5 \
    --checkpoints 1 4 --gradients exact one-shift --json fits.json
```

The CPU checks ran seed 17 separately, then 29 and 51 together. Each row
gives the median over seeds of the selected checkpoint's test MAEs. All
seeds chose the same step for a given optimizer. No system hit the displacement
limit in any of the 24 OneShift updates.

| Optimizer | Gradient | Selected step | Energy (meV/molecule) | Force (meV/Å) |
| --- | --- | ---: | ---: | ---: |
| Adam | Exact | 1 | 58.898 | 164.110 |
| Adam | OneShift | 1 | 58.910 | 164.148 |
| Muon and Adam | Exact | 4 | 62.248 | 206.465 |
| Muon and Adam | OneShift | 4 | 62.239 | 206.440 |

The largest absolute change in test force MAE within any optimizer and seed
was 0.235 meV/Å. The short search chose a boundary in every case. Repeat
the default rate and checkpoint search for all three molecules before
comparing accuracy or time to a target. The first fit also pays process
startup costs.

## Force-only checks for replay

The `--paired` workload gives each arm a fresh optimizer and a fresh copy
of the same weights. It builds the same SrTiO₃ graphs as `training-changing`
and pads to one edge count per size. For example, at 5,000 atoms the ten
graphs had 369,150 to 369,392 edges. A single shape needs 1,120 padding
edges across all ten steps. This is a host count.

```bash
turbomace bench training-changing --paired omat-0-medium.tmace --plan-only --json shapes.json
turbomace bench training-changing --paired omat-0-medium.tmace --device cpu \
    --cases ethanol 1 2 --steps 3 --json eager.json
```

Each of six eager CPU trials ran five updates including the two warm-ups.
Moving the invariant system input preparation outside the timed step left
all 30 force losses unchanged.

| Case | Atoms | Last loss, exact | Last loss, OneShift |
| --- | ---: | ---: | ---: |
| Ethanol | 9 | 4.166083 | 4.155204 |
| SrTiO₃ | 5 | 0.100959 | 0.100530 |
| SrTiO₃, 2×2×2 | 40 | 0.745839 | 0.745900 |

These losses are mean squared forces against zero in (eV/Å)², used only to
exercise the derivatives. On CUDA compare the eager and replayed trajectories
for the **same** estimator first. Inspect the recording cost, allocator peaks
and warm update times separately. Use the held-out run for accuracy.
