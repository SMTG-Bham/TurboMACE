# Why the largest phonon discrepancy alternates with supercell size

The [B200 comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/phonon-bloch-triclinic-2026-12-16-b200.md)
found larger errors at even sizes among three probes per supercell. A CPU calculation reproduces the first three
values. At N = 2 and 4 the largest error is on a translation at Γ. At N = 3 it is on the first optical mode.
Halving the displacement h halves the former errors and divides the latter by four. The errors at the other
two probes fall by a factor of four for all three sizes.

## Reproduce on one CPU thread

Use MACE-OMAT-0 medium with exact radial evaluation and fp64 on both sides. The exported `.tmace` SHA-256 is
`299edc46a57377780c7a2597fc10b49fc9112fdf484df222fc2e4a0bc0538e18`. The five-atom triclinic SrTiO₃ cell in
`bench.phonon_bloch` is deliberately unrelaxed. Derivatives refer to the same fixed coordinates in every run.
The negative modes of this test system are not an assessment of equilibrium stability.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for h in 0.01 0.005 0.0025; do
    python -m bench.phonon_bloch "$OMAT_TMACE" --device cpu --method tangent --batch-size 2 \
        --structures srtio3-triclinic --supercells 2 3 4 --probes-only --delta "$h" \
        --max-batch 2 --json "sto-$h.json"
done
```

The sweep reused one tangent calculation and used displacement batches of up to four structures for N = 2 and 3,
two for N = 4. A second run with the command above at h = 0.01 Å reproduced all three maxima to within
0.000001 meV. Runs used ASE 3.30.0, PyTorch 2.8.0+cpu and a Linux x86-64 Release build at `70bc9d53`.
Here and below, the errors compare sorted signed phonon energies, in meV. The two nonzero probe columns
show maxima over all 15 bands at (1/N, 0, 0) and (1/N, 1/N, 1/N).

| N | h (Å) | Γ | Γ band, from 0 | Axis | Diagonal |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.0100 | 0.352825 | 0 | 0.021286 | 0.016907 |
| 2 | 0.0050 | 0.175312 | 0 | 0.005323 | 0.004185 |
| 2 | 0.0025 | 0.087451 | 0 | 0.001331 | 0.001042 |
| 3 | 0.0100 | 0.039592 | 3 | 0.021623 | 0.021111 |
| 3 | 0.0050 | 0.009940 | 3 | 0.005406 | 0.005200 |
| 3 | 0.0025 | 0.002488 | 3 | 0.001352 | 0.001289 |
| 4 | 0.0100 | 0.142136 | 0 | 0.024204 | 0.015882 |
| 4 | 0.0050 | 0.070935 | 0 | 0.006051 | 0.003955 |
| 4 | 0.0025 | 0.035467 | 0 | 0.001513 | 0.000987 |

## From the force constants to the discrepancy

Sum the returned real-space force constants over cells to get C at Γ. Each Cartesian row sum obeys the
acoustic sum rule to within 2.2 × 10⁻¹⁴ eV/Å² for all nine cases. At finite h, however, C can differ from Cᵀ.
For nonzero lattice translations R, the only nonzero residuals in C(R) − C(−R)ᵀ here occur at the even-cell
boundary, where a coordinate of R equals N/2 modulo N. The origin block also contributes.
At h = 0.01 Å the largest boundary-block differences at N = 2 and 4 are 0.001514 and 0.000359 eV/Å².

Mass-weight C on both sides to get D. The ASE bands agree with diagonalising the upper triangle of D.
The following checks use the same force constants at 0.01 Å. The middle columns give the lowest signed
energy from three different ways of making D symmetric. The final column restricts the upper-triangle
matrix to the span of the three mass-weighted translations before diagonalising.

| N | Max abs(C − Cᵀ), eV/Å² | Upper, meV | Lower, meV | Mean, meV | Translation subspace, meV |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.002250 | −0.352826 | −0.089167 | −0.007666 | −0.352396 |
| 3 | 0.000150 | −0.000569 | −0.000701 | −0.000405 | ≈0 |
| 4 | 0.000417 | −0.142137 | +0.049498 | −0.001361 | −0.142121 |

Each of the first three Γ modes has more than 99.999% of its squared norm in the translation subspace.
Completing D from one triangle can lose the cancellation between rows. A change in a zero eigenvalue of
order h² gives an energy of order h because the reported energy uses the signed square root. At N = 3
the projection of this perturbation onto translations is negligible. The largest error comes from an
8.155 meV optical mode. The alternative triangles and the mean are diagnostics only. `Phonons` still
returns the ASE spectrum.

## Sparse wave vectors and dense meshes

With `--commensurate --coloring --max-atoms 640` added at h = 0.01 Å, `CommensuratePhonons` computed all
seven points in cells containing 4, 4, 3 and 3 copies. This took 120 displacements, 2,100 atoms evaluated,
and gave a maximum error of 0.039097 meV across the seven points. Ordinary supercell interpolation at
those same seven points missed by 14.60, 19.16 and 5.02 meV for N = 2, 3 and 4 respectively.
This comparison used a second native CPU build at `3e149b09`.
No columns could be grouped on this compact cell. This is an accuracy comparison on a shared CPU host.

For an 8³ mesh with N = 8, **all 512 samples are commensurate**. The historical `commensurate_error_mev`
uses just the three extra probes. `worst.commensurate` now searches all commensurate samples. The earlier
0.425 meV mesh discrepancy was on band 1 near zero at (3/8, 5/8, 1/2) or its time reverse. The CPU tangent
calculation gives −0.085324 meV at that point. It did not repeat the 8³ displacement calculation.
