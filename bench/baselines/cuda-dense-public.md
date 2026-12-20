# Native CUDA after the small receiver and centred-list changes

19 December 2026. These measurements use both committed changes together.
The [30 comparisons](cuda-dense-public.csv) include actual milliseconds,
atom-steps/s, model and frame hashes, memory and maximum errors.

Each entry is **Symmetrix wall time divided by TurboMACE wall time**,
MPA-0 / OMAT-0. Above 1 favours TurboMACE. Small differences can change
sign with clock and host timing variation. See the [earlier measurements](cuda-auto-public.md)
for the previous results. The separate [small graph](cuda-small-joint.md)
and [centred list](cuda-auto-centre.md) gates isolate the individual
changes on identical hardware within each comparison.

| MgO series | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| 64 smooth | 0.892× / 0.946× | 1.000× / 0.982× | 1.207× / 1.223× |
| 128 smooth | 0.832× / 0.870× | 0.905× / 0.895× | 1.136× / 1.134× |
| 216 smooth | 1.068× / 1.109× | 0.969× / 0.994× | 1.091× / 1.093× |
| 1000 jump | 1.137× / 1.237× | 0.976× / 0.982× | 1.016× / 1.017× |
| 1000 fast | 1.153× / 1.252× | 0.985× / 0.991× | 1.022× / 1.033× |

At 1,000 atoms the B200 moved just ahead on both motions and the
A100 still trails by about 1–2.5% of TurboMACE time. The main unresolved
case is 128 atoms on the RTX 3060 and A100. On every measured series
TurboMACE reused the list on all 32 diagnostic frames.

## Scheduling screen

Before the gates, screen the number of forward and backward edge
partitions and the existing joint contraction. Use MPA-0, two warm
cycles and three timed cycles per setting. Repeating the default at
the end revealed up to 13% drift on small A100 cases. Changing the
global split was inconsistent across sizes and devices. Expanding
the dense scheduling window to 160 edges per atom only helped the
B200 consistently on padded lists. Reject both approaches. The
separate gates test the narrower joint dispatch and a reduction in
the number of stored edges.

## Scope

Use native `compute([atoms])` and the Symmetrix 0.3.1 public
`MACEFoundation(...).evaluator.compute(...)` interface with fp32,
energy, forces and stress on the same moving MgO frames. Both engines
use their default neighbour-list policy. Symmetrix already has a
1 Å skin. Its internal hit rate is unknown. TurboMACE hit counts
are measured outside timing. Neither ASE nor a forced zero skin is
part of these ratios.

Use [cuda_workloads.py](../cuda_workloads.py) with the listed cases,
one system, seed 13, 32 frames per cycle. Exclude a first call and one
warm cycle, then alternate order for 14 cycles per engine. Report the
median synchronised milliseconds per call. RSS and torch allocation
peaks cover **both** engines together. Device usage is a snapshot,
not a per-engine peak.

On frames 0, 15 and 31 the largest errors against a fresh CUDA search
were 8.934e-8 / 1.071e-6 / 9.022e-9 for TurboMACE and
3.517e-7 / 3.509e-6 / 4.137e-8 for Symmetrix, in eV/atom,
eV/Å and eV/Å³.

The parity check uses fresh CUDA spline evaluations on selected frames.
The separate gates include CPU exact radial checks. The stored fp32
coefficient warnings remain, including a sampled error above the 1e-7
target on these exports. No validation thresholds were relaxed.

## Provenance

- CUDA receiver `0c2c3830f90b5d1bfb128ad4f2f555d8df0a0999` plus
  centred search `58194f217ffae18a8b1992a3596fb2e8a68224d0`. Staged sources match the inference
  files in the latter revision. The tests use the same existing
  exports across runs.
- RTX 3060 WSL `rtx-steadywin`, BlueBEAR A100 65144322 and
  Baskerville B200 1023934. Driver `steady.py`, SHA-256
  `a5e2254eb1cecdda159a7ee5ba474d3440f5da280b80a0ad6b141ec8525a19b2`. Earlier `cross.py` runs used the unguarded prototype
  and are excluded.
- Initial screen `rtx-walk`, A100 65143740 and B200 1023925 over
  `d46759c10b351c5987fbefbdd305835f2fb24515` with experimental fp32
  `cuda_conv.cu` SHA-256
  `1170753a9c3fb4d15a5cb7eb3a66431d865d9a112265031c5cbcc49d3cf9aa9c`.
  The experimental switches are absent from the shipped source.
