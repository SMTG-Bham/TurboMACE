# Thermostat diagnostic with MACE-OMAT-0 medium on an A100 (#489)

`python -m bench.diagnose_md_thermostat --model <mace-omat-0-medium.model> --device gpu --precision fp64
--output omat0m-fp64.json`: every setting, uncapped. The input is 243 strained structures from `bench/compare_md.py`'s
set (1873 atoms: NaCl, Cu, MgO, TiO2, Si) and their 2×2×2 supercells (14,984 atoms), at a 300 K target. Statistics use
the second half of each run. `omat0m-fp64.log` is the tool's printed table.

Kinetic-energy decile occupancy relative to uniform (a canonical ensemble fills each decile equally):

| Setting | Mean T (K) | Decile min / max (× mean) | Top decile |
| --- | --- | --- | --- |
| Bussi τ 100 fs, 4 ps | 300.6 ± 2.8 | 0.975 / 1.024 | 1.024 |
| Langevin γ 0.01/fs, 4 ps | 298.3 ± 1.9 | 0.968 / 1.025 | 0.968 |
| Bussi τ 20 fs, 1 ps | 301.4 ± 2.6 | 0.974 / 1.028 | 1.023 |
| Langevin γ 0.01/fs, 1 ps | 301.2 ± 4.0 | 0.973 / 1.024 | 0.991 |
| Bussi τ 100 fs, 1 ps | 318.4 ± 5.2 | 0.832 / 1.394 | 1.394 |
| Bussi τ 100 fs, 1 ps, 2×2×2 | 316.5 ± 2.0 | 0.616 / 2.778 | 2.778 |
| Langevin, 1 ps, 2×2×2 | 302.6 ± 1.2 | 0.910 / 1.187 | 1.187 |

The 4 ps runs and the stronger thermostats at 1 ps sample the canonical kinetic distribution to within 3%. Bussi with
τ = 100 fs has not equilibrated the strained starts after 1 ps: the second half runs hot, with a heavy top decile, and
the 2×2×2 cells more so. The seed-1, dt 0.5 fs and no-`fix_com` variants also overfill the top decile (1.24-1.40×),
with mean-temperature excesses from +0.4% (seed 1) to +4.7%.

**Run:** ASU Phoenix, one A100-PCIE-40GB (job 22807971), `ls_dev` at `af09cfa8`, MACE-OMAT-0 medium (SHA-256
`d4b14be9afa2`), fp64, 28 November 2026. The run took 6 min in total, with a peak host RSS of 1.7 GB. Steps took
9.8 ms for 1873 atoms and 69 ms for 14,984 atoms. The GPU was not shared, but the host was, so the effective-samples
per second in the JSON are indicative.
