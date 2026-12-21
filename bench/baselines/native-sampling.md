# Native sampling on A100 (#730, #731)

BlueBEAR job 65131274 on revision 341c7174 used one A100-SXM4-80GB,
PyTorch 2.13.0+cu130 and local MACE-OFF23 small in fp32.
The SHA-256 of off23-small.tmace was
`4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820`.

Run in separate processes with a CUDA build from the repository root.

```sh
model=/path/to/off23-small.tmace
TM_DETERMINISTIC=1 python -m bench.native_sampling --model "$model"
env -u TM_DETERMINISTIC python -m bench.native_sampling --model "$model" --time-only
```

## Invariance

All 15 comparisons passed byte for byte on 27 periodic waters over 40 steps.
For each row below the reference used TM_MD_SYNC=1 with step graphs off.
We repeated it, then used sync 16 with step graphs off and on.
Sync 1 disables speculation. Each graphed run recorded five graph chunks.
Both Explore variants retried one speculative chunk in each sync 16 run.
We compared every saved position frame, final momenta, all log fields and,
where applicable, bias state, raw history and HILLS or KERNELS file bytes.
There were eight deposits, or seven for Explore after ten adaptive samples.

A preliminary run without deterministic reductions showed differences even
with step graphs off for metadynamics and OPES. Use deterministic mode for
the equality check. The loader reported a sampled fp32 radial spline error
of 1.1e-7 against a tolerance of 1e-7 and retained the tables.
These comparisons cover native execution paths only. They do not establish
PLUMED parity, restart equivalence or long-history scaling.

## Performance

Median milliseconds per step and throughput as a percentage of unbiased MD.
Each box is one structure. Timing uses default engine reductions, sync 16
and verified step graph use. After 32 warm-up steps, each of three samples
is the synchronized wall time difference between fresh 192- and 32-step
runs divided by 160. Only endpoints are logged with no history files.

| Bias | 81 atoms (ms) | Throughput | 1,029 atoms (ms) | Throughput |
|---|---:|---:|---:|---:|
| None | 0.568 | 100% | 1.189 | 100% |
| Well-tempered metadynamics | 0.661 | 86% | 1.333 | 89% |
| OPES | 0.854 | 66% | 1.508 | 79% |
| Adaptive Explore | 0.984 | 58% | 1.563 | 76% |
| Adaptive Explore with compression | 6.522 | 9% | 6.865 | 17% |

All cases use Langevin NVT at 300 K, 0.5 fs steps, hash noise, seed 1
and a 1 Å skin. Biases use the first O–H distance, initial width 0.02 Å,
bias factor 8, pace 5 and capacity 64. Metadynamics uses 0.005 eV hills.
OPES and Explore use a 0.3 eV barrier. Enabling compression at threshold
1 adds about 5.3–5.5 ms per step relative to the same adaptive Explore
setup. At this revision the CUDA compression loop runs all 64 iterations
even when no merge is due.

## Optimized run

BlueBEAR job 65132270 repeated these measurements on an A100-SXM4-80GB
with PyTorch 2.13.0+cu130 and the same model. Use the commands above.
Ordinary graph steps skip deposition. The optional Triton compression
kernel stops the search when no neighbour lies within the threshold.
The second kernel sums the density at active centres for normalization.

| Bias | 81 atoms, ms/step | 1,029 atoms, ms/step |
|---|---:|---:|
| None | 0.537 | 1.186 |
| Well-tempered metadynamics | 0.643 | 1.319 |
| OPES | 0.721 | 1.384 |
| Adaptive Explore | 0.865 | 1.434 |
| Adaptive Explore with compression | 0.834 | 1.412 |

Compressed Explore improved by factors of 7.82 and 4.86 over the earlier
implementation on these two systems. The small timing difference between
the two optimized Explore variants is within the spread of the trials.
All 15 deterministic comparisons passed again, including a rejected chunk
in Explore. Five two-dimensional CPU versus CUDA checks passed at 1e-10
relative and 1e-12 absolute tolerance for bias, forces, strain and history.
The model emitted the same fp32 spline warning as in the earlier run.

### Cost of a single walker update

Run `python -m bench.sampling_deposition` on a CUDA device. The table shows
median CUDA event time over five groups of 100 graph replays. It excludes
CV evaluation and model inference. OPES uses a synthetic history of evenly
spaced uncompressed kernels. The grid has 65 nodes per dimension and uses
the same 0.03 width along each axis. The deposition measurements include
resetting the cursor, writing the record and updating the normalization.
Repeated measurements overwrite one slot to keep the history size fixed.

| Representation | Evaluation, µs | Deposition, µs |
|---|---:|---:|
| OPES, 10 kernels | 71.2 | 229.1 |
| OPES, 100 kernels | 72.3 | 209.3 |
| OPES, 1,000 kernels | 80.8 | 251.2 |
| OPES, 10,000 kernels | 85.4 | 264.6 |
| 1D grid | 92.5 | 189.2 |
| 2D grid | 118.7 | 217.8 |
| 3D grid | 167.0 | 269.8 |
