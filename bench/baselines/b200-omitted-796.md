# Omitted-pair check on fixed periodic cells

This is an experiment for #796. The production path still rebuilds
when the existing displacement bound expires.

For small orthorhombic boxes with all periods above 14.49 Å, a compiled
host check can test a single candidate image per unordered pair. The
trial used a 6 Å cutoff, 0.64 Å inner padding after 12 successful reuse
calls and an outer padding of 1.24 Å. It constructs the extra array
lazily from the unchanged list reference, includes a rounding margin,
and tests the current distance to each retained image. It rejects
displacements reaching the outer bound and distances at or inside
the guarded force cutoff. A successful check retains the original
reference and graph version. This prototype assumes the supplied
fixed-cell trajectories, atom ordering and bounded coordinates.

Jobs 1014779–1014784 on shared Baskerville B200 nodes used the same
[timing protocol](b200-fixed-880.md) and the updated rebuild code as
control. The values below are medians across six model and precision
pairs. Rebuild counts cover 240 timed calls. Negative savings indicate
slower evaluation.

| Input | Control builds | Trial builds | Saved vs control |
|---|---:|---:|---:|
| Si | 12 | 0 | 4.95% |
| Quenched Si | 16 | 4 | 0.90% |
| Liquid Al | 24 | 24 | −0.18% |
| Alloy | 18 | 6 | −1.85% |

[Per-case means](b200-omitted-796.csv) and
[rebuild details](b200-omitted-796-runs.csv) retain stalls up to
93 ms. A zero build time in the CSV denotes no observed rebuild.
All 3,840 frame comparisons against fresh lists stayed below
9.65e-7 eV/Å in absolute force-component difference. Six targeted
two-atom boundary tests passed, including a crossing through a
periodic image.

The median saving over the updated control was 0.59%. No automatic
dispatch is justified across these workloads. Tiny cells, multiple
images, skew and open cells, defects, long-run drift, other widths
and comparison with device pruning still require qualification.
