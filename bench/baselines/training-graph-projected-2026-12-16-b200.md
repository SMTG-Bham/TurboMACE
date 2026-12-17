# Training step replayed as a CUDA graph, with the projected contraction and convolution (16 December 2026, #802)

`python -m bench.training_graph ~/models/omat-0-medium.tmace DATA --dtype {float32,float64} --contraction
{reference,projected}` on one NVIDIA B200 (Baskerville `ncr-gpu08`, otherwise idle; PyTorch 2.9.1+cu130), main
c279f6f3. The protocol is the [16 December baseline](training-graph-2026-12-16.md)'s: four batches of 1, 8 or 16
rMD17 ethanol structures cycled, energy plus force MSE, Adam at 1e-6. That baseline ran before #903 and #904 were
merged, so its steps used the reference contraction. This run measures the combination the issue asked for:
`GraphedStep` (#905) with the projected symmetric contraction (#903) and convolution (#904), which are now the default.
Raw rows: [`training-graph-projected-2026-12-16-b200.json`](training-graph-projected-2026-12-16-b200.json).

Columns: median step times (ms) of the eager step and the replay with each contraction; the speed-up of the projected
replay over the reference eager step; the eager step's CUDA peak above the pre-step allocation; the memory the
recording keeps (buffers, graph pool and both Adam states); and the largest weight difference between the projected
replay and the projected prepared eager steps after the same 26 steps.

| dtype | ethanols | edges | reference eager | reference replay | projected eager | projected replay | speed-up | eager peak MiB | kept MiB | weight diff |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| float32 | 1 | 72 | 34.75 | 7.15 | 31.20 | **5.48** | 6.34× | 85 → 18 | 249 → 250 | 6.3e-07 |
| float32 | 8 | 576 | 35.20 | 9.98 | 31.76 | **7.89** | 4.46× | 903 → 390 | 235 → 233 | 1.2e-07 |
| float32 | 16 | 1152 | 35.58 | 13.08 | 32.07 | **10.23** | 3.48× | 1834 → 820 | 232 → 232 | 6.0e-08 |
| float64 | 1 | 72 | 34.49 | 7.61 | 30.72 | **5.95** | 5.79× | 173 → 43 | 454 → 471 | 2.4e-10 |
| float64 | 8 | 576 | 34.84 | 11.27 | 31.09 | **9.16** | 3.80× | 1799 → 783 | 451 → 459 | 2.5e-10 |
| float64 | 16 | 1152 | 35.55 | 15.63 | 31.65 | **12.93** | 2.75× | 3668 → 1616 | 441 → 438 | 2.7e-10 |

## Findings

- **The two changes compose.** Replay with the projected path takes 17–23% less time than replay with the
  reference contraction (fp32: 7.15 → 5.48, 9.98 → 7.89 and 13.08 → 10.23 ms). The full combination is 3.5–6.3× faster than the
  reference eager step in fp32 and 2.8–5.8× in fp64. The eager step alone gains about 10% from the projections, as in
  the [convolution baseline](training-conv-2026-12-16.md).
- **Memory:** the eager peak falls 55–79% (fp32 16 ethanols: 1834 → 820 MiB). What the recording keeps hardly
  changes (230–470 MiB): the projected plans are cached during the warm-up and are small.
- **Same training:** after the same steps, the replayed and prepared eager weights differ by at most 6e-7 (fp32) and
  2.7e-10 (fp64). That is fused against capturable Adam rounding, as before.
- The 1-ethanol fp64 recording took 0.8 s (the first recording in that process); the others took 46–70 ms.
