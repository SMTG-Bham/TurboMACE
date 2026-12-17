# Difficult structures against double-precision mace-torch

Baskerville B200, 17 December 2026. Matched public calculator and native calls in jobs 1020269_0 and 1020269_1. Each engine ran one warmup and 16 evaluations per structure, model, precision and interface. All three outputs must stay below their absolute limits throughout. The original 48 are the ASE results. Native repeats the same set independently.

**TurboMACE passed 16/48 and experimental Symmetrix 0.3.1 passed 8/48** in both interfaces. Seven passed in both, nine only in TurboMACE, one only in Symmetrix and 31 in neither. The Symmetrix-only pass was MPA-0 fp64 Al at 3.50 Å. For each model the checkpoint hashes matched. Symmetrix used the 1,024-point exports for Si, Al, Cu and Al–Cu. The calculator and native interfaces used the same positions and stress convention. The native TurboMACE graph had 0.012 Å skin. Symmetrix used its public evaluator. This compares numerical agreement with the source model. It does not test the physical accuracy of that model.

| Input | Min distance (Å) | TurboMACE | Symmetrix |
| --- | ---: | ---: | ---: |
| Si 512, 0.41 Å random displacements | 0.674 | 1/6 | 0/6 |
| Si 512, one atom shifted 0.82 Å on each axis | 0.934 | 1/6 | 0/6 |
| Al 500, a = 3.02 Å | 2.135 | 0/6 | 0/6 |
| Al 500, a = 3.20 Å | 2.263 | 0/6 | 0/6 |
| Al 500, a = 3.50 Å | 2.475 | 1/6 | 1/6 |
| Al 500, a = 4.05 Å | 2.864 | 5/6 | 1/6 |
| Cu 864, 0.37 Å random displacements | 1.122 | 2/6 | 0/6 |
| Al₃Cu 500, 0.04 Å random displacements | 2.692 | 6/6 | 6/6 |

## Misses by output for ASE

E is energy per atom in eV, F the largest absolute force component difference in eV/Å and S the largest absolute stress component difference in eV/Å³. The fp64 limits are 5e-10, 1e-6 and 1e-8. The fp32 and mixed limits are 5e-7, 1e-5 and 5e-8. Each letter denotes a missed limit. One structure can miss more than one limit. Repeating the tests on native changes some errors but leaves the pass counts unchanged.

| Input | Model | TM 64 | Sym 64 | TM mixed | Sym mixed | TM 32 | Sym 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si 512 | MP-0 | F | EFS | FS | EFS | EFS | EFS |
| Si 512 | MPA-0 | Pass | F | FS | F | F | FS |
| Si shifted | MP-0 | F | EFS | F | FS | F | F |
| Si shifted | MPA-0 | Pass | F | F | F | F | F |
| Al 3.02 | MP-0 | S | ES | EFS | EFS | EFS | EFS |
| Al 3.02 | MPA-0 | ES | S | EFS | FS | EFS | EFS |
| Al 3.2 | MP-0 | ES | S | S | ES | ES | ES |
| Al 3.2 | MPA-0 | S | S | ES | S | ES | S |
| Al 3.5 | MP-0 | Pass | ES | ES | ES | ES | ES |
| Al 3.5 | MPA-0 | S | Pass | S | S | ES | S |
| Al 4.05 | MP-0 | S | S | Pass | S | Pass | S |
| Al 4.05 | MPA-0 | Pass | Pass | Pass | S | Pass | S |
| Cu 864 | MP-0 | Pass | EFS | F | FS | F | FS |
| Cu 864 | MPA-0 | Pass | F | FS | F | F | F |
| Al₃Cu 500 | MP-0 | Pass | Pass | Pass | Pass | Pass | Pass |
| Al₃Cu 500 | MPA-0 | Pass | Pass | Pass | Pass | Pass | Pass |

## Why the tests are sensitive

* The 3.02 and 3.20 Å Al lattices have 134 neighbours per atom within 6 Å. The 4.05 Å lattice has 54. Symmetry cancels the net atomic forces in the ideal cells, while a uniform change of cell can still change the energy substantially. At 3.02 Å MP-0 has a reference stress component of 2.58 eV/Å³. TurboMACE fp64 misses stress by 6.43e-8 despite a force error below 9e-13. Seventeen of the 32 TurboMACE misses come from the three compressed lattice constants.
* The disordered Si and Cu probes were produced by random displacement. Neither is an equilibrated glass or liquid. The closest Si pair is only 0.674 Å apart. The largest MP-0 reference force component reaches 9,593 eV/Å. In fp64 the maximum force error on that frame is 2.63e-5 eV/Å for TurboMACE and 0.641 eV/Å for Symmetrix. A fixed absolute limit is demanding at this magnitude. These data do not identify the internal cause in Symmetrix.
* Stress missed in 22 TurboMACE ASE cases, force in 18 and energy in 13. Symmetrix missed 31, 22 and 14 respectively. For mixed precision the median maximum force error actually favoured Symmetrix at 7.8e-6 vs 1.3e-5 eV/Å. The all-output pass count alone obscures this difference.

## What isolates the error in TurboMACE

The Round 44 control and Round 45 candidate have exactly the same 48 pass decisions. In job 1020251, keeping fp64 but replacing the default radial splines with direct radial evaluation took the result from 8/16 to 16/16. The maximum force discrepancy fell from 2.63e-5 to 1.09e-11 eV/Å. A requested spline tolerance of 1e-9 also reached 16/16, with a worst force error of 7.46e-7. A sampled radial residual is not a bound on the final derivatives. In mixed and fp32, direct radial evaluation still passed just 4/16 each. Reduced-precision arithmetic remains a limitation. Deterministic reduction alone did not fix it.

With 1e-9 requested, 2,618/2,618 wider fp64 comparisons passed vs 2,603 at the default (1020263 and 1020191). MP-0 hit the 4,096-interval cap in two segments, with a sampled residual of 5.39e-9. The strict grid check failed even though the final outputs passed. At 1e-8, MP-0 passed 1,307/1,309 and MPA-0 passed 1,309/1,309. A separate eight-case timing study (1020259) measured a median 5.51% increase in warm fp64 ASE time with 1e-9 and a 14.74% increase on MPA-0 BaTiO₃. The default is unchanged. For accuracy-sensitive outliers, check against fp64 direct radial evaluation before relying on a tighter grid.
