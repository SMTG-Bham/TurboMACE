# Malonaldehyde H/D KIE by umbrella windows at 64 beads on an A100 (#536, 29 November 2026)

`examples/pimd/malonaldehyde_kie.py --method umbrella` (job 22825721, `umb.sbatch`): MACE-OFF23 small in fp64 on one
A100-PCIE-40GB (ASU Phoenix pcg053, `ls_dev` 10b6e869 with the b907f171 engine build), 300 K, 64 beads, the example's
defaults otherwise: 13 umbrella centres from -1.2 to 0 A on `xi = r(O1-H) - r(H-O2)`, kappa 6 eV/A^2, **8 replicas per
centre** (104 walkers), 16,000 steps of 0.25 fs (4 ps per walker), frames every 10 steps, PILE tau 50 fs. Sampling took
28 minutes; the heavy-isotope perturbation of the saved frames 2 more. The job was cancelled during its 100-draw bootstrap
series; the analyses below were run from the saved run directory (`windows.json` here; the 5.3 MB
`isotope_windows.npz` stayed in the session notes on scratch).

| analysed through (fs, 500 discarded) | k_H/k_D | activation shift (meV) |
| ---: | ---: | ---: |
| 1,200 | 5.256 | 34.39 |
| 1,600 | 5.169 | 33.94 |
| 2,000 | 5.377 | 34.97 |
| 2,500 | 5.482 | 35.47 |
| 3,000 | 5.514 | 35.62 |
| 3,500 | 5.502 | 35.57 |
| 4,000 | **5.483 +- 0.114** (30-draw block bootstrap, none disconnected) | 35.47 |

(`series-point.log`, `boot30-4000.log`; flux ratio 1.390 throughout; heavy effective samples 800-3,000 per bin.)

- **Against the constrained estimator** (`../pimd-kie-malonaldehyde-a100-2026-11-28/`, 5.5 +- 0.15 over P = 32-256): the
  difference is -0.02 +- 0.19. The H centroid barrier (about 101 meV) and the D-H shift (35.5 meV) match that run's
  components (98-101 and 36-38 meV).
- **Replicas** (`subsets.py`, `subsets.log`): four disjoint 2-replica subsets give 4.82-5.73 at 1.2 ps, 4.89-5.84 at
  1.6 ps and 5.37-5.61 at 4 ps.
- **Basin** (`basin.py`, `basin.log`): outer edge -1.2 to -0.9 A and 12-48 bins give 5.00-5.48 at 4 ps.
- The earlier "2.90 -> 3.17 at 64 beads" (`docs/guide/pimd.md`) came from a 12-16 *step* workflow check (1.2-1.6 fs,
  five centres x two walkers, five frames per walker), not from a sampled estimate.
