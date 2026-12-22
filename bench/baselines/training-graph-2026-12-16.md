# Training step replayed as a CUDA graph (16 December 2026, #802)

`python -m bench.training_graph ~/models/omat-0-medium.tmace DATA --dtype float32` (and `float64`) on one NVIDIA
B200 (Baskerville `ncr-gpu06`, PyTorch 2.9.1+cu130). The step is #802's: MACE-OMAT-0 medium with the
exact radial MLP; four different batches of 1, 8 or 16 rMD17 ethanol structures (train split 01), cycled; the inputs
and labels are copied from GPU-resident batches; the energy labels are shifted by one fitted offset; energy plus
force MSE; Adam at 1e-6. The three ways are:

- **eager:** `TrainableProgram.energy_forces` as in the training guide, with fused Adam;
- **prepared:** the same with `prepare_inputs` (no host copy per step), with fused Adam;
- **replay:** `GraphedStep`, with capturable Adam.

The times are medians of 20 steps after 4, interleaved in shuffled order. Raw rows:
[`training-graph-2026-12-16.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-graph-2026-12-16.json).

| dtype | ethanols | edges | eager ms | prepared ms | replay ms | speed-up | recording ms | eager peak MiB | allocated by recording MiB | weight diff after 26 steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 72 | 35.06 | 35.02 | 7.19 | 4.88× | 477 | 85 | 249 | 2.0e-07 |
| float32 | 8 | 576 | 35.48 | 35.46 | 9.97 | 3.56× | 53 | 903 | 235 | 1.6e-07 |
| float32 | 16 | 1152 | 35.83 | 35.78 | 13.09 | 2.74× | 60 | 1834 | 232 | 1.2e-07 |
| float64 | 1 | 72 | 34.63 | 34.58 | 7.58 | 4.57× | 479 | 173 | 454 | 2.4e-10 |
| float64 | 8 | 576 | 34.97 | 34.94 | 11.28 | 3.10× | 59 | 1799 | 451 | 2.5e-10 |
| float64 | 16 | 1152 | 35.51 | 35.48 | 15.63 | 2.27× | 68 | 3668 | 441 | 2.7e-10 |

## Findings

- **Speed.** Replay is 4.9× faster than the eager step for one ethanol in fp32 (35.1 → 7.2 ms), 3.6× for 8 and
  2.7× for 16. In fp64 it is 4.6×, 3.1× and 2.3×. The eager step on the B200 is launch-bound: about 35 ms whatever
  the batch size.
- **Preparing the inputs alone gains under 0.3%**, as #802 found on its GPU. The speed-up comes from the replay.
- **Recording** takes 53–71 ms, plus about 0.4 s the first time in a process.
- **Memory.** "Allocated by recording" is what stays allocated after recording: the input buffers, the graph's
  outputs and both models' Adam state. The memory the graph's private pool reserves for the step's intermediates is
  not counted, and it wasn't measured.
- **Weight differences.** The prepared eager model and the replayed one take the same steps on the same batches.
  Their weights then differ by at most 1–2e-7 in fp32 and 2.5e-10 in fp64. Fused and capturable Adam round
  differently, and at a learning rate of 1e-6 the difference is far below a step. The CUDA tests compare replay with
  eager steps that use the same (capturable) Adam, to 1e-10 relative in fp64.

## Long runs

`python -m bench.training_graph_curve ~/models/omat-0-medium.tmace DATA --steps 2000 --dtype float32` (and
`float64`) fine-tunes two copies of the model on rMD17 ethanol, train-file frames [0, 512), for 2,000 updates of 8
frames. One copy takes eager steps with prepared inputs and the other replays `GraphedStep`. Both use capturable Adam
at 1e-4 on the same batches. The test MAE is on test-file frames [0, 256) after a train-only offset fit, in meV per
molecule / meV/Å. Raw curves: [`training-graph-curve-2026-12-16.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-graph-curve-2026-12-16.json).

| dtype | final loss eager / replay | largest relative loss difference (every 50 steps) | largest weight difference (largest weight) | test MAE eager | test MAE replay | seconds eager / replay |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 0.0004595 / 0.0004596 | 9.6e-03 | 1.8e-05 (10.2) | 5.07 / 18.14 | 5.07 / 18.14 | 65.0 / 20.0 |
| float64 | 0.0004591 / 0.0004591 | 8.7e-12 | 2.3e-14 (10.2) | 5.06 / 18.14 | 5.06 / 18.14 | 64.1 / 22.5 |

- **fp64.** Replay follows the eager run to rounding for the whole run: weights within 2e-14 after 2,000 updates.
- **fp32.** CUDA's atomic sums make the two runs differ from the first step. Over 2,000 updates the largest loss
  difference at any logged step is 1%, the final losses agree to four digits, and the test errors are identical.
- **Wall time.** The 2,000 updates take 65 s eager and 20–22 s replayed.

