# Which phonon signs can a full comparison establish?

For a two-hop approximation on a SrTiO₃ cell, eight updates of the row
weights reduced the number of undecided signs from 2,320 to 1,520 of
4,800. Both calculations used the same force constants. The refined
bound cost 0.43 ms to compute, including assembly of the envelope.
The unweighted calculation cost 0.16 ms.

## Method

Compare the same corrected, mass-weighted blocks with all displacements
as the reference. For each matrix entry sum the absolute differences over
lattice images, then take the maximum with its transpose. Call the resulting
nonnegative matrix B. For any positive vector w, the largest component of
(Bw) / w times ℏ² bounds the change in each ordered signed squared mode
energy at every common wave vector. For molecules this also holds on a
common subspace after removing the translations and rotations.

Start from ones. Let L be the largest ratio before multiplying by ℏ².
For L > 0, replace w by (w + Bw / L) / 2. This keeps all weights positive,
including on an isolated coordinate. If Bw ≤ Lw then the updated weights
also satisfy this inequality. The [Lean proof](https://github.com/osoulas/mace-lean/blob/3828ed2/MaceLean/PhononError.lean)
uses a common min–max characterisation of the ordered eigenvalues.
Every finite iterate is valid in exact arithmetic. Neither convergence
nor an estimate of the dominant eigenvector is needed.

## Results

The errors and bounds below use **meV²**. The error is the largest
difference in E|E| on the sampled modes. The last column counts intervals
about the approximate modes that include zero. The first number in each
pair uses zero updates and the second uses eight.

| Cell and model | Hops | Modes | Error | Bound | Undecided |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si vacancy, MP-0b2 small | 3 | 6,660 | 0.174 | 0.296 / 0.251 | 60 / 60 |
| Si vacancy, MP-0b2 small | 2 | 6,660 | 2.25 | 5.09 / 3.79 | 60 / 60 |
| C₂₈H₅₈, OFF23 small | 3 | 252 | 0.0418 | 0.942 / 0.393 | 1 / 0 |
| C₂₈H₅₈, OFF23 small | 2 | 252 | 4.32 | 37.97 / 19.23 | 7 / 6 |
| SrTiO₃, MP-0b2 small | 3 | 4,800 | 3.42 | 6.72 / 4.36 | 140 / 140 |
| SrTiO₃, MP-0b2 small | 2 | 4,800 | 159.60 | 404.55 / 276.03 | 2,320 / 1,520 |
| SrTiO₃, MPA-0 medium | 2 | 4,800 | 101.53 | 230.52 / 193.33 | 1,400 / 1,280 |

The unweighted and weighted intervals covered all sampled reference
energies. An undecided sign may be correct. The Si vacancy example
shows that tightening the bound need not change any decision. This
comparison still needs the entire reference and excludes errors common
to both calculations, finite precision and polar corrections. These
unrelaxed structures test the method. Their modes do not establish
equilibrium stability.

## Matching image conventions

The average of equivalent shortest-image phases has magnitude at most
one, so the same proof applies with `use_mean_minimum_images=True` on
**both** sides. In this separate test, compare 0.01 and 0.02 Å
displacements with averaging enabled. Use MP-0b2 small, ASE 3.30.0,
all displacements, 2 × 2 × 2 supercells and batches of four. Include
Γ and 127 points from `np.random.default_rng(42).uniform(-.5, .5, (127, 3))`.

| Input cell | Modes | Largest error (meV²) | Bound (meV²) | Switching images at 0.01 Å (meV) |
| --- | ---: | ---: | ---: | ---: |
| SrTiO₃, five atoms | 1,920 | 10.29 | 13.71 | 29.36 |
| Cubic Si, eight atoms | 3,072 | 2.45 | 4.17 | 7.23 |
| Rattled primitive Si, two atoms | 768 | 3.20 | 4.95 | 4.60 |

Use the benchmark's SrTiO₃ and Si cells. For primitive Si rattle by
0.002 Å with seed 1. For cubic Si use `bulk("Si", "diamond", a=5.46, cubic=True)`.
The final column compares signed energies with and without averaging at
the **same** displacement. All real-space blocks were identical in these
pairs. Mixing the two conventions would give a false zero bound.

## Reproduce

One AMD EPYC 9V74 thread, ASE 3.30.0 and NumPy 2.3.5. Use fp64 with
spline radial functions and the usual symmetry and acoustic corrections.
Use 20 wave vectors drawn with the benchmark's seed zero for each
crystal. For the chain use the two-point stencil and compare the internal
modes. Run from a checkout with the three model exports on hand.

```python
import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from bench.phonon_displacements import structures

write("sto.extxyz", structures()["srtio3"].repeat((16, 1, 1)))
vacancy = bulk("Si", "diamond", a=5.46, cubic=True).repeat((14, 1, 1))
del vacancy[0]
vacancy.rattle(stdev=.002, seed=1)
write("si.extxyz", vacancy)

a, b = np.sqrt(2 / 3), np.sqrt(1 / 3)
carbon = 1.54 * np.array([[i * a, (i % 2) * b, 0] for i in range(28)])
hydrogen = [r + 1.09 * np.array([0, (-1)**(i+1) * b, z])
            for i, r in enumerate(carbon) for z in (-a, a)]
end = 1.09 * np.array([-a, b, 0])
hydrogen.extend([carbon[0] + end, carbon[-1] - end])
write("chain.extxyz", Atoms("C28H58", positions=np.vstack([carbon, hydrogen])))
```

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(--repeats 1 --max-batch 4 --delta 0.01 --precision fp64 --radial spline)
for cell in sto si
do
    python -m bench.phonon_displacements mp0b2-small.tmace "${common[@]}" \
        --structure "$cell.extxyz" --supercells 1 --strategies all hops3 hops2 --json "$cell.json"
done
python -m bench.phonon_displacements MACE-OFF23_small.tmace "${common[@]}" \
    --molecule chain.extxyz --strategies all hops3 hops2 --json chain.json
python -m bench.phonon_displacements mace-mpa-0-medium.tmace "${common[@]}" \
    --structure sto.extxyz --supercells 1 --strategies all hops2 --json mpa.json
```

In each JSON file compare `row_sum_bound_mev2` and
`row_sum_uncertain_signs` with `squared_energy_bound_mev2` and
`uncertain_signs`. For the time above use the two stored real-space
arrays and the repeated masses as inputs to `turbomace._mode_error._bound`.
Take the median per call over 24 blocks of 24 calls each, alternating
the order of zero and eight updates. Force evaluations and eigensolves
are outside this timing. It measures the extra analysis cost only.

| Export | SHA-256 |
| --- | --- |
| MP-0b2 small | `923523bc977d6c7f9912ebcc9003cf653f3ad0db15ea6f4f08539a95c3c892c2` |
| OFF23 small | `4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820` |
| MPA-0 medium | `234e50ea992623ee548f59d47b1a82a8978026f18ac45be457288b21b586e00b` |
