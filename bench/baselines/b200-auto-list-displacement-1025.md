# The automatic `compute(atoms)` neighbour list under larger displacements (#1025, from #880)

The #1025 entry is: "Measure the automatic list policy on additional GPUs and larger displacements before expanding
the SM100 dispatch (#880)." Only a B200 was available, so this covers larger displacements. Other GPUs remain open.
The earlier gentle-motion results are in [b200-auto-skin-880](b200-auto-skin-880.md).

**Results.**
- **Small steps still pay off.** Up to 0.05 Å RMS per call, the default reuses its list and saves 51–63% at 512
  atoms and 29–76% at 64 atoms. At 4,096 atoms it saves 29–40% for steps up to 0.02 Å.
- **There is a band where it thrashes at 4,096 atoms.**
  - Independent 0.05 Å jitter makes the policy build a padded list on 29 of 64 calls and never reuse one. That is
    13% (fp32) and 14% (mixed) slower than `skin=0`.
  - A 0.05 Å random walk reuses only about half its lists, a net +4.7–4.8% with a slower median call.
  - The cause: sampling every 16th atom admits a 0.32 Å list, but reuse needs every atom within 0.16 Å. Over
    4,096 atoms the largest jump is about 0.18 Å, while the sample sees 0.12 Å. Below 1,024 atoms the policy widens
    lists to 0.64 Å after hits, so 512 atoms reuse.
- **Large steps (0.1–0.5 Å) build no list.**
  - At 512 atoms the screening costs 1.6–3.4%.
  - At 4,096 atoms it costs −1.0% to +0.3%.
  - At 64 atoms the native fresh path (`_fresh_small`) is still 29–37% faster than `skin=0`.
- **Accuracy.** Every arm agrees with `skin=0` to 9.2e-08 eV/atom and 2.3e-05 eV/Å. The force differences
  grow with displacement because the frames do.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software and model:** engine main `d18b9766`, MPA-0 medium in fp32 and mixed.
- **Driver:** `python -m bench.auto_list_displacement`.
- **Structures:** Si 2³, 4³ and 8³ conventional cells (64, 512 and 4,096 atoms), rattled 0.02 Å so that the
  crystal path declines.
- **Sequences,** 64 calls each:
  - *walk:* a cumulative random walk with a Gaussian step of RMS d per atom per call;
  - *jitter:* independent displacements of RMS d around the start.
- **Arms:** one model per arm, warmed with three calls on another geometry, then the automatic list state cleared.
  The default `compute(atoms)` runs against `compute(atoms, skin=0)`.
- **Counters:**
  - *hits:* calls that reused the current list (`_auto_hits` advanced on the same list);
  - *builds:* new automatic lists.
- **Data:** [b200-auto-list-displacement-1025.json](b200-auto-list-displacement-1025.json).

## Results

| Atoms | Sequence | RMS step Å | fp32: hits / builds | fp32: total ms default → `skin=0` | fp32 saved | mixed: hits / builds | mixed saved |
|---:|---|---:|---:|---:|---:|---:|---:|
| 64 | walk | 0.005 | 58 / 5 | 13.6 → 38.2 | +64.5% | 58 / 5 | +65.0% |
| 64 | walk | 0.02 | 53 / 9 | 16.2 → 40.3 | +59.7% | 53 / 9 | +62.3% |
| 64 | walk | 0.05 | 36 / 14 | 28.7 → 40.5 | +29.1% | 36 / 14 | +30.3% |
| 64 | jitter | 0.01 | 62 / 1 | 10.1 → 41.8 | +75.8% | 62 / 1 | +73.3% |
| 64 | jitter | 0.05 | 60 / 2 | 12.0 → 44.1 | +72.8% | 60 / 2 | +69.8% |
| 64 | jitter | 0.1 | 0 / 0 | 28.9 → 40.9 | +29.3% | 0 / 0 | +35.8% |
| 64 | jitter | 0.2 | 0 / 0 | 25.9 → 41.2 | +37.1% | 0 / 0 | +36.1% |
| 64 | jitter | 0.3 | 0 / 0 | 25.8 → 41.1 | +37.1% | 0 / 0 | +36.3% |
| 64 | jitter | 0.5 | 0 / 0 | 25.8 → 41.2 | +37.3% | 0 / 0 | +36.6% |
| 512 | walk | 0.005 | 57 / 6 | 27.0 → 60.0 | +55.0% | 57 / 6 | +55.7% |
| 512 | walk | 0.02 | 57 / 6 | 27.8 → 63.3 | +56.0% | 57 / 6 | +54.5% |
| 512 | walk | 0.05 | 58 / 5 | 27.6 → 59.4 | +53.5% | 58 / 5 | +51.1% |
| 512 | jitter | 0.01 | 62 / 1 | 22.6 → 60.1 | +62.3% | 62 / 1 | +63.2% |
| 512 | jitter | 0.05 | 61 / 2 | 24.8 → 59.6 | +58.4% | 61 / 2 | +60.3% |
| 512 | jitter | 0.1 | 0 / 0 | 61.0 → 60.0 | -1.6% | 0 / 0 | -2.7% |
| 512 | jitter | 0.2 | 0 / 0 | 60.7 → 59.7 | -1.7% | 0 / 0 | -3.4% |
| 512 | jitter | 0.3 | 0 / 0 | 60.6 → 59.5 | -1.9% | 0 / 0 | -2.5% |
| 512 | jitter | 0.5 | 0 / 0 | 60.8 → 59.8 | -1.7% | 0 / 0 | -2.7% |
| 4,096 | walk | 0.005 | 56 / 7 | 100.3 → 145.7 | +31.1% | 56 / 7 | +32.4% |
| 4,096 | walk | 0.02 | 55 / 8 | 102.7 → 144.0 | +28.7% | 55 / 8 | +31.2% |
| 4,096 | walk | 0.05 | 29 / 30 | 136.5 → 143.3 | +4.8% | 29 / 30 | +4.7% |
| 4,096 | jitter | 0.01 | 62 / 1 | 90.5 → 143.1 | +36.8% | 62 / 1 | +39.7% |
| 4,096 | jitter | 0.05 | 0 / 29 | 164.4 → 145.4 | **-13.0%** | 0 / 29 | **-14.3%** |
| 4,096 | jitter | 0.1 | 0 / 0 | 145.2 → 144.0 | -0.8% | 0 / 0 | -0.3% |
| 4,096 | jitter | 0.2 | 0 / 0 | 144.2 → 143.9 | -0.2% | 0 / 0 | -1.0% |
| 4,096 | jitter | 0.3 | 0 / 0 | 143.7 → 142.7 | -0.7% | 0 / 0 | +0.1% |
| 4,096 | jitter | 0.5 | 0 / 0 | 143.9 → 144.4 | +0.3% | 0 / 0 | -0.8% |

Bold marks a default more than 3% slower than `skin=0`.

## Where the 4,096-atom loss comes from

The skins the policy chose were recorded in a separate fp32 run of the same sequences, as were the largest atom
displacements between consecutive frames (median over the sequence).

| Sequence | Skins built | Builds | Largest displacement, all atoms | Same, every 16th atom |
|---|---|---:|---:|---:|
| 4,096 atoms, jitter 0.05 Å | 0.32 Å | 29 | 0.184 Å | 0.121 Å |
| 512 atoms, jitter 0.05 Å | 0.32, 0.64 Å | 2 | 0.162 Å | 0.115 Å |
| 4,096 atoms, walk 0.05 Å | 0.32 Å | 30 | 0.127 Å | 0.085 Å |
| 4,096 atoms, walk 0.02 Å | 0.16, 0.32 Å | 8 | 0.051 Å | 0.032 Å |

How the policy works:
- **Choosing a width.** `_auto_skin._build_width` samples every 16th atom. Above 1,024 atoms its widest list is
  0.32 Å, admitted while the sampled motion stays under 0.12 Å per coordinate.
- **Reusing it.** The next call reuses the list only if *every* atom is within half the skin of the frame it was
  built on (`_skin_fixed_motion`): 0.16 Å for a 0.32 Å list.

What happens at 4,096 atoms with 0.05 Å jitter:
- The sample sees about 0.12 Å, so a 0.32 Å list is built.
- Across all atoms the largest jump is about 0.18 Å, so the next call misses.
- The list is dropped and the cycle repeats: 29 builds and no reuse.
- The random walk drifts out of a 0.32 Å list within about one call.

512 atoms escape because of the 128–1,024-atom branch. After hits it widens the list to 0.64 Å (0.32 Å half-skin),
which covers the 0.16 Å maxima.

Two ways to remove the band without changing small-step behaviour:
- **Back off after a list that was built and never reused.** For example, require a hit before the next padded
  build, or use the fresh path for a few calls.
- **Let larger structures widen as well,** or size the width from the sampled maximum with a margin for the atoms
  the sample did not see.

Either is a library change this study only motivates.

## Reproduction

```sh
python -m bench.auto_list_displacement $TM_REPEATED_MPA0 --precision fp32 mixed --output autolist.json
```
