# Sparse omitted-pair checks on B200 (#796)

Keep the ordinary neighbour schedule. The sparse check won 22 of 24
short cases against automatic scheduling but only 8 of 24 against
the fastest fixed width. Longer silicon replays slowed down despite
20 fewer rebuilds. Liquid aluminium looks more promising, particularly
in fp64. These results cover host calls to `model.compute(atoms)`.
The benchmark does not change the installed engine or MD driver.

## Method

The [earlier check](b200-omitted-796.md) built a shell of omitted
pairs at the original graph reference. Here we avoid storing a shell.
If a pair crosses the padding, one endpoint must have moved by at least
half the padding, allowing for roundoff. Find these endpoints first.
For each one, skip partners when the two displacement lengths sum to
less than the guarded padding. Test the remaining pairs using the
current nearest image and that same image at the original reference.
An image near the force cutoff whose reference distance lies near or
outside the list radius causes a rebuild. Acceptance leaves both the
reference and the topology unchanged.

The check is restricted to diagonal cells with periodic lengths above
twice the guarded cutoff, so there is at most one current active image.
It runs after the ordinary fast motion check fails, at 128–1,024 atoms
and at least 0.60 Å padding. Reject large coordinates, motion reaching
0.60 Å, more than 32 candidate endpoints, unsupported boxes and changes
of cell, labels or periodicity. Rejections defer to the standard builder.
Stack scratch is 1,024 doubles and 32 integers plus scalars. There is no
extra device read or persistent pair buffer.

## Results

Baskerville B200, 16 December 2026, source `c5eba816`, MP-0 medium and
MPA-0 in fp32, mixed and fp64. Each reserved node ran six processes,
one GPU per model and precision. Times below are µs per call, including
rebuilds and stalls. Each entry is a median across the six pairs. For
each pair, take the median of round means, then compute paired savings.
The tuned control selects the fastest ordinary width for each trace with
hindsight. Negative savings indicate slower calls.

| Frames timed | System | Auto | Trial | Rebuilds auto → trial | Saved vs auto | Saved vs tuned |
|---:|---|---:|---:|---:|---:|---:|
| 120 | Si 512 | 305.98 | 303.92 | 6 → 0 | 0.48% | −0.04% |
| 120 | Quenched Si 512 | 331.07 | 330.74 | 8 → 4 | 0.12% | −2.99% |
| 120 | CrMnFeCoNi 500 | 505.05 | 494.15 | 9 → 5 | 2.13% | −0.18% |
| 120 | Liquid Al 500 | 391.28 | 383.76 | 12 → 10 | 1.92% | 1.69% |
| 1,024 | Si 512 | 293.50 | 296.72 | 31 → 11 | −0.87% | −0.12% |
| 1,024 | Liquid Al 500 | 362.08 | 353.34 | 54 → 58 | 2.41% | 2.21% |

[Job 1016034](b200-sparse-796.csv) used the
[existing trajectories](b200-trajectory-880.md), six rounds and ten
fixed widths from 0.48 to 1.0 Å. Median throughput across cases moved
from 1,200,014 to 1,212,941 atom-steps/s. Peak RSS was 1,004,060,672
bytes and peak PyTorch allocation was 2,852,352 bytes.

[Job 1016044](b200-sparse-796-long.csv) used four rounds and widths
0.72, 0.8, 0.9 and 1.0 Å. Starting at the final positions of the short
traces with newly drawn velocities, we generated 1,064 frames per case
in job 1016041 with MPA-0 fp64, 1 fs Langevin steps, seed 64219, 300 K
for Si and 1,700 K for Al. The full `compute(atoms)` trial versus
Symmetrix 0.3.1 `experimental.MACEFoundation` on CUDA with its default
neighbours had median speed ratios of 1.085× for Si and 1.281× for
Al. Symmetrix received arrays through its public native evaluator.
Those ratios include interface differences. Median throughput across
cases moved from 1,423,522 to 1,436,530 atom-steps/s. Peak RSS was
1,149,108,224 bytes and peak PyTorch allocation was 1,840,128 bytes.
PyTorch excludes native CUDA allocations. Al can rebuild more often
because retaining the list longer also changes the next width choice.

Every round warmed up on the first 40 frames. We shuffled the arms
with seed 178 and reversed each order for the next round. In the CSVs,
numeric columns are fixed padding widths in Å, `saved` counts validation
calls retaining a graph beyond the initial motion check, and `sym` times
the experimental calculator. Across 16,608 frames including warm-up,
maximum differences from fresh lists at the same precision were below
2.99e-8 eV/atom, 1.09e-6 eV/Å per force component and 3.76e-9 eV/Å³ per
stress component. Job 1016048 checked direct cutoff and periodic boundary
crossings, conservative fallback and 2,000 complete directed-image tests
(1,946 accepted, 54 rejected). Trajectory replay does not measure
integrator drift. Device pruning, live MD and broader models remain open.

## Reproduction

Build the benchmark-only extension on Linux in the active Python
environment with nanobind, then run in a dedicated process from the
repository root. The script temporarily substitutes the automatic
builder. Use a periodic fixed-cell NumPy archive with `positions`
of shape (frames, atoms, 3), `numbers` and a 3 × 3 `cell`. Supply
a matching exported Symmetrix model with `--symmetrix-json` for the
long protocol. Each result contains per-round mean and median µs
plus the number of graph replacements for TurboMACE.

```bash
nb=$(python -c 'import nanobind, pathlib; print(pathlib.Path(nanobind.include_dir()).parent)')
out=$(mktemp -d)
g++ -O3 -std=c++17 -march=native -fPIC -fvisibility=hidden -shared \
  -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -I"$nb/include" -I"$nb/ext/robin_map/include" bench/omitted_pairs/guard.cpp \
  "$nb/src/nb_combined.cpp" -o "$out/_omitted.so"
export PYTHONPATH="$out:$PWD:$PYTHONPATH"
python bench/omitted_pairs/validate.py
python bench/omitted_pairs/replay.py mpa0.tmace mixed silicon.npz
```
