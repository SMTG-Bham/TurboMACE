# Local-update preparation break-even for different mobile-site distributions (#1025, from #877)

The #1025 entry is: "Measure preparation break-even for local updates on other GPU models and for different
mobile-site distributions (#877)." Only a B200 was available, so this covers the distributions. Other GPU models
remain open. The single-site case is in [b200-reuse-877](b200-reuse-877.md#sparse-motion).

**Results.**
- **Local updates repay their preparation within 2–7 calls in fp64 and 4–16 calls in mixed**, whenever the
  region they recompute stays below the 75% fallback.
- **Compact sets gain most.** One site, adjacent clusters up to 128 sites, and two separated clusters give
  3.0–15.6× faster calls.
- **Spread decides, not count.** Eight scattered sites cover 42% of Si (3.1× in fp64). In BaTiO₃ they cover 91%
  and take the full fallback. 32 scattered sites fall back in both.
- **The fallback never pays.** It runs at the full-graph speed and still pays 14–28 ms more preparation, so the
  extra never comes back.
- **Mixed precision halves the full call** but not the preparation, so its break-even is two to three times
  fp64's.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software and model:** engine main `d18b9766`, MPA-0 medium in fp64 and mixed.
- **Driver:** `python -m bench.local_update_breakeven`.
- **Structures:** Si 16³ (32,768 atoms, a = 5.43 Å) and BaTiO₃ 16³ (20,480 atoms, a = 4.0 Å), each rattled by
  0.02 Å (seed 877).
- **Mobile sets:**
  - one site, and the 8, 32 or 128 sites nearest the cell centre;
  - 2, 8 or 32 sites chosen at random;
  - 16 sites along a line through the centre;
  - two clusters of four at opposite corners.
- **Local arm:** `prepare_local_updates(atoms, mobile, max_displacement=0.16)`.
- **Full arm:** a resident full graph with the same reach (`r_max + 2 × 0.16`), with the mobile rows edited in
  place.
- **Preparation times:**
  - *full:* graph build, upload and the first call;
  - *local:* the whole `prepare_local_updates`, including its own full reference evaluation.
- **Calls:** each arm runs 5 warm-up calls, then the median of 40 calls with random displacements up to 0.9 of
  the bound.
- **Break-even:** (local preparation − full preparation) / (full call − local call).
- **Region:** the sites whose inputs are recomputed, by the same `_region` rule `prepare` uses. At 75% coverage or
  above, the full graph is used.
- **Accuracy:** local and full agree to 6.3e-13 eV/atom and 1.0e-10 eV/Å in fp64, and 8.7e-10 eV/atom and
  1.9e-06 eV/Å in mixed. Data: [b200-local-breakeven-1025.json](b200-local-breakeven-1025.json).

## Si 32,768

| Mobile sites | Region sites (share) | Path | fp64: prep ms local / full | fp64: call ms local / full | fp64: speedup, break-even calls | mixed: prep ms local / full | mixed: call ms local / full | mixed: speedup, break-even calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 site | 1,965 (6%) | local | 102 / 68 | 1.09 / 17.07 | 15.6×, 2.2 | 89 / 57 | 0.71 / 8.26 | 11.6×, 4.2 |
| 8 adjacent | 2,710 (8%) | local | 101 / 66 | 1.39 / 17.07 | 12.3×, 2.2 | 88 / 53 | 0.87 / 8.27 | 9.5×, 4.7 |
| 32 adjacent | 3,484 (11%) | local | 105 / 64 | 1.74 / 17.07 | 9.8×, 2.7 | 94 / 53 | 1.07 / 8.27 | 7.7×, 5.7 |
| 128 adjacent | 5,001 (15%) | local | 109 / 62 | 2.34 / 17.07 | 7.3×, 3.2 | 101 / 51 | 1.45 / 8.27 | 5.7×, 7.3 |
| 2 scattered | 3,930 (12%) | local | 104 / 63 | 1.79 / 17.07 | 9.6×, 2.7 | 94 / 57 | 1.10 / 8.27 | 7.5×, 5.2 |
| 8 scattered | 13,849 (42%) | local | 138 / 67 | 5.47 / 17.07 | 3.1×, 6.2 | 118 / 48 | 3.11 / 8.27 | 2.7×, 13.6 |
| 32 scattered | 27,814 (85%) | full fallback | 77 / 63 | 17.10 / 17.07 | 1.0×, – | 75 / 54 | 8.29 / 8.27 | 1.0×, – |
| line of 16 | 6,416 (20%) | local | 126 / 68 | 2.93 / 17.07 | 5.8×, 4.1 | 104 / 55 | 1.76 / 8.27 | 4.7×, 7.5 |
| 2 clusters of 4 | 4,806 (15%) | local | 114 / 71 | 2.11 / 17.07 | 8.1×, 2.9 | 93 / 49 | 1.31 / 8.27 | 6.3×, 6.4 |

## BaTiO₃ 20,480

| Mobile sites | Region sites (share) | Path | fp64: prep ms local / full | fp64: call ms local / full | fp64: speedup, break-even calls | mixed: prep ms local / full | mixed: call ms local / full | mixed: speedup, break-even calls |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 site | 3,031 (15%) | local | 108 / 71 | 2.04 / 14.85 | 7.3×, 2.9 | 117 / 59 | 1.05 / 7.39 | 7.1×, 9.2 |
| 8 adjacent | 4,334 (21%) | local | 121 / 62 | 2.47 / 15.45 | 6.3×, 4.5 | 115 / 62 | 1.44 / 7.39 | 5.1×, 9.0 |
| 32 adjacent | 5,436 (27%) | local | 124 / 64 | 3.11 / 15.45 | 5.0×, 4.9 | 125 / 51 | 1.78 / 7.40 | 4.2×, 13.3 |
| 128 adjacent | 7,677 (37%) | local | 141 / 64 | 4.43 / 15.46 | 3.5×, 6.9 | 145 / 65 | 2.49 / 7.40 | 3.0×, 16.3 |
| 2 scattered | 6,542 (32%) | local | 128 / 65 | 3.47 / 15.45 | 4.5×, 5.3 | 122 / 57 | 1.97 / 7.39 | 3.8×, 11.9 |
| 8 scattered | 18,658 (91%) | full fallback | 81 / 63 | 15.48 / 15.45 | 1.0×, – | 74 / 53 | 7.41 / 7.39 | 1.0×, – |
| 32 scattered | 20,477 (100%) | full fallback | 88 / 65 | 15.49 / 15.46 | 1.0×, – | 83 / 55 | 7.42 / 7.39 | 1.0×, – |
| line of 16 | 6,920 (34%) | local | 140 / 66 | 4.10 / 15.45 | 3.8×, 6.5 | 129 / 56 | 2.29 / 7.39 | 3.2×, 14.4 |
| 2 clusters of 4 | 7,790 (38%) | local | 138 / 65 | 4.17 / 15.46 | 3.7×, 6.5 | 128 / 56 | 2.33 / 7.39 | 3.2×, 14.4 |

## Reading the tables

- **Preparation** costs 30–80 ms more than the full graph in the local path. It evaluates the full graph once
  (that is the held background), then builds and uploads the region graph. That surplus is what the calls repay.
- **Region size, not mobile count, sets the call time.** Each mobile site pulls in four hops of inputs: about
  2,000 Si sites or 3,000 BaTiO₃ sites. Adjacent sites share most of them, so 128 adjacent Si sites cover only
  5,001. Scattered sites don't share, so 8 of them cover 13,849 in Si.
- **BaTiO₃ is denser per site**, and its full call is cheaper than Si's. Its speedups are lower (3.0–7.3×) and its
  break-even higher.
- **The fallback.** When the region reaches 75%, the callable is the full graph. It matches the full call time but
  was prepared with an extra region search, so it never breaks even. A caller can tell from the region size, or
  from the first call costing as much as `compute`.

## Reproduction

```sh
python -m bench.local_update_breakeven $TM_REPEATED_MPA0 --precision fp64 mixed --output local.json
```
