# Liquid-water path-integral schemes on A100s, 29 November 2026 (#135, #373, #529)

Follow-ups to `../pimd-water-schemes-a100-2026-11-27/`, same model and box: `examples/pimd/eco_water.py`, 32 waters,
MACE-OFF23 small (`MACE-OFF23_small.tmace`, sha256 `4324e5ee...`) in fp32, 300 K, PILE, the first picosecond discarded.
Each run used one A100-PCIE-40GB on ASU Phoenix (`ls_dev` 10b6e869 plus the b907f171 engine build: the batch jobs
started from 10b6e869 with the rebuilt extension, and b907f171 changes only 1024-channel fp64 receivers). Criteria were
fixed in each script's header before the run.

| Files | Script | What |
| --- | --- | --- |
| `water-300K-ref128.*` | `sc529.sbatch` (job 22825686), then the same command with `--beads 16 32` in job 22825626 | 16 walkers x 3 ps at 0.25 fs; Trotter, TI-reweighted Trotter, Eco and Suzuki-Chin at 16 and 32 beads against a **128-bead** Trotter reference, with a 64-bead check. `-assess.json` is `--assess --energy-tolerance 5` |
| `water-piglet-{8,12}-300K.*` | `piglet.sbatch` (job 22825685) | 8 walkers x 3 ps at 0.1 fs; GLE4MD `pigle-{8,12}_20_8_t` PIGLET fits (centroid `kh_8-4`, 4000 cm^-1) against 64-bead Trotter |
| `water-250K.*` | `eco250.sbatch` (job 22825836) | 8 walkers x 3 ps at 0.25 fs, **250 K** (box equilibrated at 250 K); Trotter and Eco at 16 and 32 beads against a 128-bead reference with a 64-bead check |
| `water-eco-w{3500,4500}-300K.*` | `eco-cutoff.sh` (interactive job 22825626) | 8 walkers x 3 ps at 0.25 fs; Eco at 16 beads with `omega_max` 3500 and 4500 cm^-1 against 64-bead Trotter (4000 is in the 27 November set) |

The PIGLET XML files are not archived: the GLE4MD library has no licence statement. Rebuild them with
`python -m bench.piglet_xml pigle-P_20_8_t.a pigle-P_20_8_t.c kh_8-4.a --beads P --temperature 300 --hw-kt 20
--centroid-max 4000 --decades 4` (sha256 of the XML: P = 8 `30d37ca2...`, P = 12 `621d0101...`; the reports record it).

Results (meV/molecule):
- **64 vs 128 beads:** ΔK_cv −2.26 ± 0.35, ΔV −2.72 ± 1.24. The 64-bead reference used by every earlier water
  comparison is resolved low in K_cv.
- **16 beads vs 128:**

  | Scheme | ΔV | ΔK_cv |
  | --- | --- | --- |
  | Trotter | −27.9 ± 1.1 | −28.0 ± 0.4 |
  | TI-reweighted | −1.4 ± 1.4 | −2.9 ± 1.6 |
  | Eco | −7.9 ± 1.2 | −7.4 ± 0.3 |
  | Suzuki-Chin | −2.8 ± 1.2 | −4.0 ± 0.4 |

  None passes 5 meV with two standard errors in both energies, and neither does the 64-bead check (bound 5.2).
- **32 beads vs 128:** Trotter −5.0 ± 1.3 / −8.0 ± 0.3, TI-reweighted +3.4 ± 1.3 / +0.6 ± 0.7, Eco −0.1 ± 1.2 / −0.7 ± 0.3
  (bound 2.6, 413 s), Suzuki-Chin −1.2 ± 1.2 / +0.2 ± 0.4 (bound 3.6, 783 s): only Eco and Suzuki-Chin pass 5 meV.
- **PIGLET vs 64 beads:**

  | Beads | ΔV | ΔK_cv |
  | --- | --- | --- |
  | 8 | −0.9 ± 1.5 | −6.1 ± 0.7 |
  | 12 | +5.3 ± 1.6 | −2.0 ± 0.5 |

  Neither meets "both within two errors".
- **Eco at 16 beads vs 64:** ΔK_cv −6.5 ± 0.5 (3500), −5.0 ± 0.5 (4000, 27 Nov) and −3.2 ± 0.5 (4500).

Reproducibility: the 0.25 fs 64-bead reference of the Eco runs is bit-identical to the 27 November one (same seed). The
0.1 fs 64-bead reference of the PIGLET runs (K_cv 369.15 ± 0.32) differs from 27 November's (369.02 ± 0.35) within
errors, although the seed and settings match; not investigated.

250 K (meV/molecule against 128 beads; `water-250K-assess.json`): 64-bead check −7.1 ± 1.3 / −2.7 ± 0.5 (V / K_cv);
16 beads Trotter −37.4 / −37.6, Eco −14.4 / −12.8; 32 beads Trotter −15.8 / −10.2, **Eco −1.6 ± 1.6 / −0.4 ± 0.5** (bound
4.9, the only case within 5 meV), 213 s against 395 s for the 64-bead and 770 s for the 128-bead Trotter runs. Peak
process RSS 2.0 GB, torch peak 0.1 GB per run.
