# On-the-fly Te-PIGS force cost on an A100 (#539, 29 November 2026)

`python -m bench.pimd_adiabatic_cost` with `--device cuda` on one A100-PCIE-40GB (ASU Phoenix pcg052, CUDA 12.6 build,
`ls_dev` b907f171 plus the `--device`/`--precision` options of this commit), MACE-OFF23 small (`MACE-OFF23_small.tmace`),
32 waters, 32 Eco beads, `--omega 40000 20000 10000 --dt 0.05 0.1 0.25 --timing-steps 50`, best of three.

The correction is a stand-in with the CPU timing fit's architecture (`make_correction.py`: synthetic `16x0e + 16x1o`,
two interactions, r_max 4.5 A, H and O, random weights), because the trained one-epoch correction of the CPU check is not
on Phoenix. Timing depends on the architecture only. The node ran other users' jobs; the GPU was this job's alone.

| Precision | 32-bead force batch | Corrected NVE step | Allowance at 0.05 / 0.1 / 0.25 fs (s per ps) |
| --- | ---: | ---: | ---: |
| fp32 (`cost-a100-fp32.log`) | 2.601 ms | 0.988 ms | 48.1 / 22.1 / 6.5 |
| fp64 (`cost-a100-fp64.log`) | 4.413 ms | 1.120 ms | 83.8 / 39.6 / 13.2 |

The harmonic variance-error columns are the same as in `docs/guide/pimd-coarse-graining.md` (they depend on P, Omega and
dt only). The guide discusses the result.
