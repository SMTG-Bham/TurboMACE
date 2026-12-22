# Training epochs over changing batch shapes: `GraphedSteps` against eager steps (19 December 2026, #802)

`turbomace bench training-graph-buckets` on one NVIDIA B200 (Baskerville `ncr-gpu02`, an otherwise idle allocation;
PyTorch 2.9.1+cu130). Model: MACE-OMAT-0 medium (`TrainableProgram`, projected contraction), fp32.

Protocol:
- **Epochs:** 3 epochs of 200 batches. Each batch is 8 rMD17 molecules drawn at random from the train split 01, and every epoch draws new batches; all runs train on the same ones.
- **Step:** the host-to-device copy of the pinned batch, then energy + force MSE and Adam at 1e-5 (fused eager, capturable replay).
- **Packing:** building the graphs on the host is timed apart (`packing`).
- **Validation:** energy and force MAE on 100 test-split frames per molecule after the last epoch.
- **Recordings:** each `GraphedSteps` recording warms up for 2 steps and trains nothing while recording.

Raw rows: [small molecules](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-graph-buckets-small-2026-12-19-b200.json), [larger molecules](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-graph-buckets-large-2026-12-19-b200.json).

```
python -m bench.training_graph_buckets MODEL.tmace DATA --buckets 64 --max-graphs 4 16
python -m bench.training_graph_buckets MODEL.tmace DATA --molecules aspirin paracetamol naphthalene toluene \
    --buckets 64 256 --max-graphs 16 64
```

## Small molecules: ethanol, malonaldehyde, uracil

Batches of 72–93 atoms in 8 atom counts. The rarest, 90 and 93 atoms, come up in 7 and 4 of 600 batches. These
molecules lie inside the 6 Å cutoff, so the atom count fixes the edge count (576–996). Packing: 0.95–1.21 s per epoch.

| way | pool | edge bucket | max graphs | epochs (s) | total (s) | median step (ms) | hit rate | recordings (evictions) | recording (s) | memory held (GiB) | val MAE meV/atom, meV/Å |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| eager | | | | 7.36 / 6.54 / 6.54 | 20.44 | 32.7 | | | | | 2.355 / 53.015 |
| replay | own | 64 | 4 | 7.52 / 7.28 / 7.31 | 22.11 | 8.5 | 0.76 | 144 (140) | 16.2 | 2.07 | 2.356 / 53.015 |
| replay | own | 64 | 16 | 2.59 / 1.67 / 1.67 | 5.92 | 8.4 | 0.99 | 8 (0) | 0.9 | 4.59 | 2.355 / 53.015 |
| replay | shared | 64 | 4 | 6.91 / 6.74 / 6.86 | 20.52 | 8.5 | 0.76 | 144 (140) | 15.3 | 0.80 | 2.355 / 53.015 |
| replay | shared | 64 | 16 | 2.54 / 1.67 / 1.67 | 5.88 | 8.4 | 0.99 | 8 (0) | 0.9 | 0.78 | 2.356 / 53.015 |

Untrained: 6.077 / 284.36.

## Larger molecules: aspirin, paracetamol, naphthalene, toluene

Batches of 125–165 atoms in 37 atom counts, a quarter of them seen fewer than five times. These molecules reach
past the cutoff, so edge counts (1,772–2,770) change from frame to frame. Packing: 1.35–1.60 s per epoch.

| way | pool | edge bucket | max graphs | epochs (s) | total (s) | median step (ms) | hit rate | recordings (evictions) | recording (s) | memory held (GiB) | padding | val MAE meV/atom, meV/Å |
|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| eager | | | | 6.67 / 6.62 / 6.61 | 19.90 | 33.1 | | | | | | 4.900 / 59.394 |
| replay | own | 64 | 16 | 20.25 / 19.17 / 20.22 | 59.63 | 147.1 | 0.37 | 376 (360) | 48.7 | 17.98 | 1.2% | 4.903 / 59.394 |
| replay | own | 64 | 64 | 9.47 / 4.20 / 3.70 | 17.38 | 11.6 | 0.87 | 79 (15) | 10.2 | 72.69 | 1.2% | 4.902 / 59.394 |
| replay | own | 256 | 16 | 14.05 / 15.07 / 13.64 | 42.76 | 12.6 | 0.59 | 245 (229) | 32.7 | 18.28 | 5.1% | 4.902 / 59.395 |
| replay | own | 256 | 64 | 6.82 / 3.41 / 2.52 | 12.75 | 12.1 | 0.93 | 44 (0) | 5.5 | 50.46 | 5.1% | 4.904 / 59.395 |
| replay | shared | 64 | 16 | 16.45 / 16.89 / 17.71 | 51.05 | 128.0 | 0.37 | 376 (360) | 43.5 | 1.76 | 1.2% | 4.904 / 59.395 |
| replay | shared | 64 | 64 | 9.39 / 4.08 / 4.01 | 17.48 | 11.6 | 0.87 | 79 (15) | 10.3 | 1.80 | 1.2% | 4.903 / 59.395 |
| replay | shared | 256 | 16 | 12.59 / 11.32 / 12.03 | 35.93 | 12.6 | 0.59 | 245 (229) | 28.4 | 1.82 | 5.1% | 4.903 / 59.395 |
| replay | shared | 256 | 64 | 6.44 / 3.37 / 2.51 | 12.32 | 12.1 | 0.93 | 44 (0) | 5.1 | 1.82 | 5.1% | 4.905 / 59.394 |

Untrained: 4.288 / 249.52.

- **Columns.** "Memory held" is `stats["pool_bytes"]`: the growth of the allocator's reserved memory while each recording was made, summed over the recordings held, or the shared pool's size. The median step is over the last epoch, recordings included, which is why it is 128–147 ms in the thrashing rows.
- **Weights.** The largest weight difference from the eager run after 600 steps is 1.6–2.0 × 10⁻⁵ in every replay row. That is fused against capturable Adam rounding in fp32.

## Findings

- **Replay wins when the cache holds the recurring shapes.**
  - Small molecules: an epoch takes 1.67 s against 6.54 s eager, 3.9× faster per step. The first epoch's 8 recordings cost 0.9 s, so three epochs take 5.9 s against 20.4 s (3.5×).
  - Larger molecules: 44 recordings with a 256-edge bucket bring the third epoch to 2.5 s against 6.6 s (2.6×), and three epochs to 12.3 s against 19.9 s (1.6×). The gain grows with every epoch, as fewer new shapes appear.
- **Including packing:** host graph building costs 1.0–1.6 s per epoch either way. With it, the steady-state ratio is 7.5 / 2.7 s (2.8×) for small molecules and 8.0 / 3.9 s (2.1×) for larger ones.
- **Too small a cache is worse than eager.** When the shapes outnumber `max_graphs`, every eviction is recorded again, at 0.11–0.13 s each. The pass then takes 1.0–3.0× the eager time: 4 slots for 8 shapes, or 16 for 44–79.
- **The bucket matters only when edge counts vary.** With larger molecules a 256-edge bucket cuts the shapes from 79 to 44 for 5.1% padded edges, and it is the faster setting. For small molecules every bucket gives the same 8 shapes.
- **A shared pool is what makes many shapes affordable.** Each recording's own pool holds about 0.57 GiB (small) to 1.15 GiB (larger) of working memory: 44 recordings hold 50 GiB, and 79 hold 73 GiB. With one shared pool, all of them hold 0.8 and 1.8 GiB, at the same speed and the same training. `GraphedSteps(share_pool=True)` is therefore the default.
- **Validation quality is unchanged.** Every replay row's validation MAE is within 0.005 meV/atom and 0.001 meV/Å of the eager run's.
