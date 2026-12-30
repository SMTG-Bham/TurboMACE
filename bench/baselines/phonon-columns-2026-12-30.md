# What shorter displacement supports miss

In the 160-atom SrTiO₃ calculation, two hops changed **four** negative
mode energies to positive ones away from Γ. The number of instabilities
at Γ stayed at 19. Three hops and exact grouping preserved all the sampled
instabilities. These are checks on unrelaxed test structures. They do
not establish equilibrium stability.

## Check away from Γ

The input cell has 80 atoms. Repeat it twice along the first lattice
vector. Having two blocks along that direction gives actual dispersion.
Using just one cell folds all wave vectors to Γ up to roundoff. In these
one-cell controls the largest difference from Γ for a mode above
0.05 meV in magnitude was below 1e-8 meV.

For each of four wave vectors compare the same 240 ordered modes.
Count instabilities below −0.05 meV. The error in E|E| is the maximum
over 960 modes, in meV². The bound uses the corrected blocks, eight
weight updates and the [signed-energy comparison](phonon-weights-2026-12-29.md).
A model call processes up to four structures. The first call includes the
80-atom input and three 160-atom supercells.

| Strategy | Structures | Calls | Wall (s) | Force calls (s) | Unstable | Max error (meV) | E\|E\| error / bound (meV²) | Uncertain signs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 482 | 121 | 33.68 | 33.27 | 85 | 0 | 0 / 0 | 0 |
| Exact grouping | 272 | 68 | 22.41 | 22.15 | 85 | 0 | 0 / 0 | 0 |
| Three hops | 230 | 58 | 21.33 | 20.44 | 85 | 0.590 | 3.41 / 4.93 | 20 |
| Two hops | 170 | 43 | 12.77 | 12.64 | 81 | 4.992 | 142.19 / 255.92 | 302 |

The four changes at two hops were all within the uncertainty mask. Each
index is zero-based. Only the first scaled coordinate affects the phases
of the inter-cell blocks in this 2×1×1 calculation.

| Wave vector | First coordinate | Mode | Full (meV) | Two hops (meV) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.354785 | 20 | −3.065 | +0.986 |
| 2 | 0.342654 | 20 | −2.997 | +0.952 |
| 3 | 0.474029 | 20 | −3.673 | +1.319 |
| 3 | 0.474029 | 21 | −2.444 | +1.319 |

The 300 K heat capacity changed by +0.53% at two hops. Disabling only the
acoustic correction still lost those four instabilities. The maximum
shift was then 4.973 meV and the largest sum-rule residual was
0.123 eV/Å². With the correction the residual was 3.1 × 10⁻¹⁵ eV/Å².

The [count bound](https://github.com/osoulas/mace-lean/blob/f96c4949/MaceLean/PhononError.lean)
compares both endpoints of each interval with −(0.05 meV)² before counting.
For example, the last point has 22 unstable modes in the reference.
The three-hop spectrum and bound put that count between 21 and 26.
Two hops allow anything from 0 to 76. The full set of corrected force
constants is still needed. The test only saves solving the second
eigenproblem when the counts agree or a range suffices.

## Check the raw columns

The driver measures one jointly displaced site per element for shortened
supports. The extra audit repeats the joint displacements and displaces
every member separately. On retained rows, interference is the absolute
difference of these central differences. Elsewhere the isolated coupling
is omitted. All three columns below are maxima **before** corrections in
eV/Å². Each crystal here uses a single cell.

| Case | Hops | Sample | Omitted | Interference |
| --- | ---: | ---: | ---: | ---: |
| C₂₈H₅₈ | 3 | 0.000105 | 0.000120 | 0.000120 |
| C₂₈H₅₈ | 2 | 0.00493 | 0.00575 | 0.00575 |
| Si vacancy | 3 | 0.000174 | 0.000186 | 0.000186 |
| Si vacancy | 2 | 0.00231 | 0.00350 | 0.00350 |
| Porous carbon | 3 | 0.0000141 | 0.0000973 | 0.0000973 |
| Porous carbon | 2 | 0.0311 | 0.0320 | 0.00378 |
| SrTiO₃ | 3 | 0.00814 | 0.00814 | 0 |
| SrTiO₃ | 2 | 0.366 | 0.366 | 0.366 |

The worst raw column in the porous example at three hops had **6.9 times**
the sampled error. Neither the sampled error nor the largest raw error
bounds the corrected entries. For example, the maximum corrected difference
for two-hop Si was 0.0102 eV/Å².

For porous carbon, the acoustic correction affected the instability count.
With the correction, all four strategies gave 213 unstable modes at Γ.
Without it, the two-hop result gave 215. Modes 213 and 214 moved from
+0.0030 meV in the uncorrected reference to −0.1652 and −0.0785 meV.
Exact grouping and three hops still gave 213. The 20 sampled wave vectors
in this one-cell case repeat the Γ result.

| Case | Atoms | All | Exact | Three hops | Two hops | Process peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C₂₈H₅₈ | 86 | 517 / 130 | 451 / 113 | 355 / 89 | 247 / 62 | 363 |
| Si vacancy | 111 | 667 / 167 | 337 / 85 | 343 / 86 | 175 / 44 | 475 |
| Porous carbon | 232 | 1393 / 349 | 373 / 94 | 331 / 83 | 169 / 43 | 553 |
| SrTiO₃ | 80 | 481 / 121 | 481 / 121 | 259 / 65 | 181 / 46 | 624 |

Entries are structures / model calls during the timed run. They exclude
the warm-up and audit. The peak covers the whole process including the
audit. The 2×1×1 process peaked at 641 MiB. All exact runs gave the same
blocks as the full run. For 80-atom SrTiO₃ the planner fell back to
ordinary displacements. In Si, three hops saved no groups and required
six extra evaluations for the spot check.

## Reproduce

One thread per run on a shared AMD EPYC 9V74, NumPy 2.3.5, ASE 3.30.0.
These are single checks after warm-up. Varying host load precludes a
throughput comparison. The CPU extension was built at
[60198bf9](https://github.com/SMTG-Bham/TurboMACE/commit/60198bf9)
with cubic spline tables selected at runtime. Use the [previous input
recipe and export hashes](phonon-weights-2026-12-29.md#reproduce).
The molecule uses OFF23 small and the crystals use MP-0b2 small.
Grouping on these two short-cutoff programs is currently CPU-only.

To make an idealised porous carbon network, put seven pairs of carbon
atoms along each diamond bond. The 232 sites in the cubic cell have
two or four neighbours within 1.56 Å.

```python
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from ase.neighborlist import neighbor_list


def network(pairs):
    lengths = [1.47] + [1.21, 1.37] * (pairs - 1) + [1.21, 1.47]
    link = sum(lengths)
    sites = bulk("C", "diamond", a=4 * link / np.sqrt(3), cubic=True)
    i, j, v = neighbor_list("ijD", sites, link + 0.1)
    keep = i < j
    coords = sites.positions[i[keep], None] + v[keep, None] * (np.cumsum(lengths)[:-1, None] / link)
    sites += Atoms("C" * (coords.size // 3), positions=coords.reshape(-1, 3))
    sites.wrap()
    return sites


write("pore7.extxyz", network(7))
```

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TM_BSPLINE=0
common=(--strategies all coloring hops3 hops2 --repeats 1 --max-batch 4 --delta .01)
bench=(python -m bench.phonon_displacements)
"${bench[@]}" MACE-OFF23_small.tmace --molecule chain.extxyz \
    "${common[@]}" --audit-columns --json chain.json
for cell in si sto pore7; do
    "${bench[@]}" mp0b2-small.tmace --structure "$cell.extxyz" --supercells 1 \
        "${common[@]}" --audit-columns --json "$cell.json"
done
"${bench[@]}" mp0b2-small.tmace --structure pore7.extxyz --supercells 1 \
    "${common[@]}" --no-acoustic --json pore7-noasr.json
shape=(--structure sto.extxyz --supercell-shape 2 1 1 --qpoints 4)
"${bench[@]}" mp0b2-small.tmace "${shape[@]}" "${common[@]}" --json sto-211.json
"${bench[@]}" mp0b2-small.tmace "${shape[@]}" "${common[@]}" \
    --no-acoustic --audit-columns --json sto-211-noasr.json
```
