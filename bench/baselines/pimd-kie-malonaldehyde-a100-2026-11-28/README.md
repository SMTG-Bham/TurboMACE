# Malonaldehyde H/D kinetic isotope effect: bead convergence on an A100 (#536)

`examples/pimd/malonaldehyde_kie.py --device cuda --beads P --replicas R [--seed 2]`: the constrained method
(13 RATTLE nodes, 4000 steps of 0.25 fs, 300 K), with MACE-OFF23 small in fp64 (`.tmace` SHA-256 `4324e5ee…`), on one
A100-PCIE-40GB (ASU Phoenix, job 22807971, `ls_dev` 92dedbe6, 28 November 2026). The errors are the tool's
bootstrap over the replicas.

| P | Replicas | Seed | k_H / k_D | Wall time (s) |
| ---: | ---: | ---: | --- | ---: |
| 32 | 4 | 1 | 5.64 ± 0.13 (the CPU value, reproduced) | 193 |
| 32 | 16 | 2 | 5.42 ± 0.10 | 747 |
| 64 | 8 | 1 | 5.55 ± 0.14 | 466 |
| 96 | 8 | 1 | 5.52 ± 0.19 | 547 |
| 128 | 8 | 1 | 5.45 ± 0.21 | 597 |
| 256 | 8 | 1 | 5.27 ± 0.20 | 887 |
| 256 | 16 | 2 | 5.72 ± 0.14 | 1788 |

From P = 32 on there is no trend with P. The seven runs have a mean of 5.51 and a standard deviation of 0.15. The
seed-1 runs drift down with P, but the independent seed-2 pair goes the other way (5.42 at P = 32, 5.72 at
P = 256), so the drift is sampling noise. Run-to-run differences at equal P (0.22 at P = 32, 0.45 at P = 256) are
about 1.5 times the bootstrap errors, which therefore understate the uncertainty. Across all runs the H centroid
barrier is 98-101 meV, the D-H free-energy shift at the reactant is -36 to -38 meV relative to the barrier, and the
prefactor (classical KIE) is 1.39. The P = 16 CPU value, 4.79 ± 0.23, is not converged.
