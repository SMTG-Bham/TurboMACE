# Three portable CUDA changes against Symmetrix

19 December 2026. Single-structure native `compute([atoms])`, energy,
forces and stress, existing medium fp32 spline exports. Public
Symmetrix 0.3.1 evaluator with its default neighbour settings.
The ratio is Symmetrix median wall time divided by TurboMACE median
wall time. Above one favours TurboMACE. Treat differences of a few
percent as close on these runs.

| GPU | Model | 64 smooth | 128 smooth | 1,000 fast | 1,000 jump |
|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 1.047× | 0.986× | 1.173× | 1.126× |
| RTX 3060 | OMAT-0 | 1.090× | 1.018× | 1.276× | 1.231× |
| A100 | MPA-0 | 1.052× | 1.006× | 1.002× | 0.976× |
| A100 | OMAT-0 | 1.056× | 0.995× | 1.006× | 0.982× |
| B200 | MPA-0 | 1.274× | 1.163× | 1.089× | 1.027× |
| B200 | OMAT-0 | 1.256× | 1.168× | 1.089× | 1.030× |

## Interpretation

The [first-layer projection](cuda-early.md) addresses the small dense
case, the [checked host submission](cuda-host.md) reduces setup on
repeated frames and the [centred-list filter](cuda-compact.md) helps
bounded motion. The 1,000-atom jump sequence does not qualify for the
tighter per-atom filter. The three changes introduce no GPU-specific branches. The remaining
largest losses against default Symmetrix are A100 jump (1.8–2.4%
less throughput) and RTX MPA-0 at 128 (1.4% less throughput).
On A100 the fast case is close to parity.

[Combined timings](cuda-both.csv) use
`ebe96630501a6eb81761bcac98079b54c585823e`, RTX 3060 WSL rtx-both,
BlueBEAR A100 65147761 and Baskerville B200 1023959. The same test
[without cached host arguments](cuda-after.csv) uses
`e543b25931460b845bd1e3b7719d352aa7c6b6fe`, rtx-after, 65147611 and
1023956. These are separate public comparisons. Use the same-device
gates linked above to attribute changes. Each linked gate report gives the source
hashes, wall times, atom-steps/s, process memory and numerical errors.

## Protocol

Follow the [native comparison](cuda-native-gap.md) on the same smooth,
fast and jump trajectories. Use the same 32 frames for each method.
Warm each evaluator for at least three cycles, check reuse throughout
a full cycle and rotate and reverse the method order. Synchronise at
block boundaries and take the median of 18 cycles for smooth or 12 for
fast and jump. Each timing includes updating positions. Tests use
`tm` for TurboMACE, `sx` for the default public evaluator and `thin`
for an explicit Symmetrix skin of 0.04 Å for smooth or 0.48 Å otherwise.
The latter can be much slower on jump. Internal rebuild counts are
unknown. The table always uses the default comparator.

The CSVs include wall µs, atom-steps/s and the high-water RSS of the
shared process, which includes all three evaluators. The per-method
peak cannot be inferred from it. The independent TurboMACE gates
report RSS before validation plus device snapshots. All error columns
compare frames 0, 15 and 31 with fresh TurboMACE `skin=0` searches.
Use the CPU exact radial checks in the gates for backend parity.

All 76 combined portable tests passed on each GPU. The largest
combined TurboMACE differences on the three sampled frames were
7.79e-8 eV/atom, 1.01e-6 eV/Å and 1.24e-8 eV/Å³. See the
[host report](cuda-host.md#validation) for the earlier B200 force
outlier and repeats. The scripts used identical frame hashes across
the two public runs on each GPU.
