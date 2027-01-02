# Single-element CPU inference on r2SCAN silicon

18 December 2026. The single-element export retains the same operation
graph for all backends. The Python CPU loader uses a private view in which
the four first-layer angular blocks read the same 64 radial activations.
The previous 512 output columns are absorbed into the four message matrices.
No rank truncation or refitting is involved.

## Revisions

The baseline Python sources were equivalent to
`5225de0bd43e98e7634d1b65e24ee4cdc93ed910` (the tree of `1822ea37`).
The candidate added the following Git blobs to that snapshot.

| File in python/turbomace | Blob |
|---|---|
| export/_single_element.py | `d38f15117980e8f4570ce45f2a0ebee5d49aad04` |
| model.py | `2a58dc56dafce1daf927549878156b4a8f375676` |
| export/cli.py | `7c51133a721cbed79d4757111f0e74fec3c3f3cb` |
| export/__init__.py | `5838c9e110c8510aa8eea34639439e390d07a5a5` |

Baskerville job 1022121 used the same CPU extension on both sides,
native CPU sources at `02e0e9516ac746d9553d48e7e49f03a89ecadf8f`,
SHA-256 `8ed134d14502b811a78f54456a80c46de8a109737d41589510950d3e4ba8eec4`.
GCC 14.4.1, Release x86-64-v4, OpenBLAS, Python 3.12. The ordinarily
compacted r2SCAN program had 72,123,476 bytes and SHA-256
`32ccc23e8156118b5198f9fc5182fefd321e34a80bb3470f3bef6f8522ef5c22`.
Applying `single_element(program, 14)` yielded a 4,536,924-byte file,
SHA-256 `ee8f6cf5735326efc28f86cd8d081c72ee22573d735cacca31db0fae55f2ca67`.
Both CPU builds loaded this same restricted file, isolating the inference
gain from the reduction in file size.

## Controlled CPU results

Exclusive ncr-cpu05, CPUs 0–7, OpenMP close binding with core places.
The [suite](../configs/single_element_cpu.json) measures end-to-end wall
time including neighbour search, energy, forces and stress. Cubic diamond
Si, 5.43 Å lattice parameter, 0.05 Å ASE rattle, seed 13. Five warm-ups,
11 samples of three calls on one thread or five on eight. RSS is the
worker peak including imports and setup before validation.

| Atoms | Threads | Mode | Median ms | Time saved | Atom-steps/s | Peak MiB |
|---:|---:|---|---:|---:|---:|---:|
| 216 | 1 | fp64 exact | 172.754 → 150.368 | 12.96% | 1250 → 1436 | 555.6 → 557.9 |
| 216 | 1 | fp64 spline | 83.702 → 78.355 | 6.39% | 2581 → 2757 | 707.7 → 667.6 |
| 216 | 1 | fp32 exact | 95.202 → 81.436 | 14.46% | 2269 → 2652 | 532.8 → 533.1 |
| 216 | 1 | fp32 spline | 55.941 → 50.755 | 9.27% | 3861 → 4256 | 744.9 → 692.7 |
| 1,000 | 8 | fp64 spline | 50.323 → 46.759 | 7.08% | 19871 → 21386 | 859.3 → 811.8 |
| 1,000 | 8 | fp32 spline | 34.521 → 31.198 | 9.63% | 28968 → 32054 | 833.5 → 769.5 |

All six cases passed the controlled 3% comparison. Job 1022118 was
excluded because affinity was unrestricted for its eight-thread cases.
To reproduce on one idle node, record the native build and run once in
each Python environment with the same absolute model path.

```sh
export OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0-7 python -m bench.suite run --config bench/configs/single_element_cpu.json --model si14.tmace --require-all --output "$tag.json"
python -m bench.suite compare before.json after.json --require-controlled
```

Separate profiles used 15 calls after six warm-ups on 216 atoms.
Median first-convolution time (forward and backward) fell from 9.390
to 3.965 ms for fp64 spline and 8.605 to 3.173 ms for fp32 spline.
Exact fp64 fell from 27.525 to 10.766 ms and fp32 from 17.297 to 5.912 ms.
The second convolution still took 51.7 ms in fp64 spline and 35.5 ms in
fp32 spline. It is the larger remaining cost.

## Numerical checks

Against the original unrestricted fp64 exact model, six frames with
atom 0 shifted by 0 through 0.0005 Å in x gave these maximum absolute
differences for the candidate.

| Mode | Energy eV/atom | Force eV/Å | Stress eV/Å³ |
|---|---:|---:|---:|
| fp64 exact | 2.11e-15 | 2.67e-15 | 3.56e-17 |
| fp64 spline | 3.35e-10 | 3.20e-7 | 7.79e-10 |
| fp32 exact | 8.52e-8 | 3.49e-6 | 7.77e-9 |
| fp32 spline | 5.79e-8 | 1.35e-6 | 5.30e-9 |

The fp32 stored spline diagnostic exceeded the requested 1e-7 in both
layouts (1.25e-7 original, 1.07e-7 narrowed). No tolerance changed.
Job 1022122 passed 144 export, CPU folding and qualification tests with
five skipped and 63 deselected. This includes direct comparisons with a
synthetic mace-torch density model. See the [exact arithmetic proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean).

## Accelerator checks

An early experiment permanently narrowed the saved graph. It slowed
the B200 by 6–12% on 512–4,096 atoms in job 1022112 and was discarded.
The final version uses the original graph on both GPUs. The table gives
the median paired time change for a restricted export against the ordinary
export with the same Python code. Each pair alternates call order, with
32 pairs of 40 resident fp32 spline calls after 72 warm-ups per model,
CUDA events, energy, forces and strain derivatives. The comparison excludes
neighbour search and host copies. GPU memory was not measured.

| Device | 216 atoms | 512 atoms | 1,728 atoms |
|---|---:|---:|---:|
| B200 | +0.10% | +0.19% | −0.08% |
| RTX 3060 | −0.43% | +0.44% | −0.06% |

An earlier separate-process RTX 3060 trial showed up to 3% variation at
216 atoms. The same-process interleaved check above showed no consistent
GPU speedup. Energies matched and force components differed by at most
2.67e-7 eV/Å. Use the ordinary export for CUDA.

B200 job 1022123 used the compacted source above and CUDA 13.3 extension
`e9cc49d821062f167ccb95d30dfedd372f9cfa59a7d10180101d12d117cc580f`
from native sources at `6ae6e4cc40804ad4b557b40ecb32f77a5d50b2b0`.
The WSL2 desktop used the [SM86 candidate](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/sm86-small-si.md) extension
`79b7c9b240eb6d8defad3f7eb3e7e53f2a17d4a9d993f9d6a5be3931321f737a`
and original r2SCAN file
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.
Both used the candidate Python files above and timing script SHA-256
`e4e798794e7743a026c3742a89726548c30cf4934faeb720ebf06ea68b78a771`.
