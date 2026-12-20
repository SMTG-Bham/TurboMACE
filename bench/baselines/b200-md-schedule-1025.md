# SM100 MD scheduling for other thermostats and timesteps (#1025, following #893)

Two #1025 entries:
- "Measure other thermostats and timesteps before expanding the SM100 schedule. Check replay, logged stress and the
  final state for each bath."
- "Benchmark other timesteps and SM architectures before extending automatic NVE scheduling beyond the SM100 1 fs
  path."

**Results.**
- **NVT on other baths and timesteps.** The forced schedule helps fp64 and the CrMnFeCoNi alloy at 0.5 fs (+0.5% to
  +8.1%). It loses in most fp32 Si 512 cases and at 2 fs. That gives no basis for widening the schedule beyond
  Langevin and Bussi at 1 fs.
- **NVE.** Forcing the schedule at 0.5 fs gains 2.9–9.8%, except fp32 Si (−0.4%). At 2 fs it loses 3.2–5.0% on the alloy, because rebuilds
  go from 1 to 14.
- **The shipped 1 fs NVT case.** It is now **6.1–8.6% slower in fp32 on Si 512** than with `TM_MD_NVT_TUNE=0`
  (9.8–10.6% over 1,024 steps). With MP-0 it is 12% slower in fp32 and 16% slower in mixed precision. #893 measured
  +1.4% and +3.0% for MPA-0 fp32. In fp64 the same cases save 2.9–3.7% with both models.
- **Why.** In fp32 a 0.64 Å skin no longer makes a single call cheaper than 1.0 Å, so its extra rebuilds are pure
  cost. Since #893, fp32 steps have become faster, and wide fp32 MPA-0 graphs gained a fused path (#807). In fp64
  the narrower skin still saves 7–8% per call. Restricting the schedule to fp64 would fit these data; it isn't
  changed here.
- **Correctness.** Every forced run matched its control: final positions to 8.8e-8 Å (fp32) and 4.3e-14 Å (fp64),
  and logged stress to 1.8e-6 and 5.7e-14 GPa.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200 and 8 pinned cores.
- **Software and model:** engine main `d18b9766`, MPA-0 medium in fp32 and fp64.
- **Systems:**
  - diamond Si 512 at 300 K;
  - equiatomic CrMnFeCoNi 500 on fcc (a = 3.59 Å, shuffled with seed 893) at 700 K.

  Each starts from Maxwell–Boltzmann velocities drawn by `MD.run` (seed 19482 + atoms).
- **Baths:** Langevin (0.01/fs), Bussi, Berendsen and Nosé–Hoover chain (100 fs), Andersen (0.01/fs) and GJF
  (0.01/fs).
- **MD settings:** `fix_com=True`, `skin="auto"`, `log_interval=10`, no trajectory.
- **NVE settings:** `fix_com=False` and `log_interval=64`, because the NVE schedule needs a log interval of at least 32.
- **Arms:**
  - `off`: `TM_MD_NVT_TUNE=0` and `TM_MD_NVE_TUNE=0`.
  - `forced`: `_fixed_cell_tuning` with the thermostat and timestep checks opened and every other check kept.
    - NVT also skips the initial-displacement check, so these cells get 0.64 Å.
    - NVE predicts the displacement over 1 fs, as the shipped policy does at 1 fs.
    - In the shipped cases (Langevin or Bussi at 1 fs, and NVE at 1 fs) `forced` is the default.
- **Timing:** each arm has its own `MD` driver, warmed with two untimed runs and then reused, as in #893. Two ABBA
  rounds give four 256-step runs per arm, timed including rebuilds, replays and retrieval. Tables give the median.
  Run-to-run spread was 0.4% at the median. It reached 5–11% only in some NHC cases, so treat NHC differences under
  5% as noise.
- **First pass:** constructed a new `MD` for every run. That cost the tuned arm extra setup, so its timings are not
  used. Its parity checks are: that pass ran with `log_stress=True`, and gives the stress figures above.
- **Data:** [b200-md-schedule-1025.csv](b200-md-schedule-1025.csv). It has every case and run, with skins, rebuilds,
  replays, host syncs, graph chunks and parity.

## NVT: time saved by forcing the schedule (rebuilds off → forced)

Positive values mean the schedule is faster. "(shipped)" marks the cases where the default already uses it.

### fp64, Si 512

| Bath | 0.5 fs | 1 fs | 2 fs |
|---|---:|---:|---:|
| langevin | +6.0% (1→3) | +3.2% (shipped) (1→3) | -2.2% (1→9) |
| bussi | +7.5% (1→1) | +3.3% (shipped) (1→3) | -0.0% (1→10) |
| berendsen | +8.1% (1→1) | +4.1% (1→3) | -1.6% (1→11) |
| nhc | +4.4% (1→1) | +4.2% (1→1) | +1.1% (1→7) |
| andersen | +3.9% (1→1) | -1.5% (1→3) | +3.7% (1→1) |
| gjf | +3.4% (1→3) | +0.2% (1→3) | -8.1% (1→9) |

### fp64, CrMnFeCoNi 500

| Bath | 0.5 fs | 1 fs | 2 fs |
|---|---:|---:|---:|
| langevin | +3.3% (3→4) | -0.1% (shipped) (1→9) | -0.5% (8→17) |
| bussi | +3.0% (3→4) | +2.4% (shipped) (6→9) | +1.0% (11→18) |
| berendsen | +3.2% (3→4) | +2.1% (6→9) | +1.0% (11→18) |
| nhc | +1.5% (1→4) | +0.7% (1→8) | +0.3% (2→17) |
| andersen | +2.4% (1→4) | +2.0% (4→9) | +2.1% (7→18) |
| gjf | +3.3% (3→4) | -0.5% (1→9) | -1.0% (8→17) |

### fp32, Si 512

| Bath | 0.5 fs | 1 fs | 2 fs |
|---|---:|---:|---:|
| langevin | -3.4% (1→3) | -8.6% (shipped) (1→3) | -14.5% (1→9) |
| bussi | -0.4% (1→1) | -6.1% (shipped) (1→3) | -10.6% (1→10) |
| berendsen | -2.4% (1→1) | -7.2% (1→3) | -14.5% (1→11) |
| nhc | +0.1% (1→1) | -0.9% (1→1) | -3.1% (1→7) |
| andersen | -10.5% (1→1) | -16.0% (1→3) | -10.4% (1→1) |
| gjf | -12.7% (1→3) | -16.5% (1→3) | -28.7% (1→9) |

### fp32, CrMnFeCoNi 500

| Bath | 0.5 fs | 1 fs | 2 fs |
|---|---:|---:|---:|
| langevin | +4.1% (3→4) | -0.6% (shipped) (1→9) | -1.2% (8→17) |
| bussi | +3.9% (3→4) | +3.1% (shipped) (6→9) | +1.3% (11→18) |
| berendsen | +3.9% (3→4) | +3.0% (6→9) | +0.7% (11→18) |
| nhc | +1.7% (1→4) | +0.5% (1→8) | -0.3% (2→17) |
| andersen | +0.5% (1→4) | -0.7% (4→9) | -1.7% (7→18) |
| gjf | +3.2% (3→4) | -4.4% (1→9) | -3.9% (8→17) |

- **0.5 fs.** The schedule helps every bath in fp64 (+1.5% to +8.1%) and on the alloy in both precisions (+0.5% to
  +4.1%).
- **2 fs.** The 0.64 Å skin rebuilds 7–11 times per 256 steps on Si (once with Andersen), against once at the
  automatic width, and 17–18 times on the alloy. Gains shrink or turn into losses: −28.7% to +3.7%.
- **GJF and Andersen** lose the most in fp32 on Si. Even Andersen at 0.5 fs, with one rebuild in each arm, is 10.5%
  slower. So the fp32 loss is not only the cost of rebuilds.
- **Replays.** The forced arm replayed 0–2 chunks per run, against 0–1 off. No run failed.

## The shipped NVT cases

| Precision | System | Bath | Off, ms/step | Tuned, ms/step | Saved | Rebuilds off → tuned | Replays off → tuned |
|---|---|---|---:|---:|---:|---:|---:|
| fp32 | si512 | langevin | 0.3568 | 0.3876 | -8.64% | 1 → 3 | 0 → 1 |
| fp32 | si512 | bussi | 0.4076 | 0.4324 | -6.08% | 1 → 3 | 0 → 1 |
| fp32 | hea500 | langevin | 0.5792 | 0.5825 | -0.57% | 1 → 9 | 0 → 1 |
| fp32 | hea500 | bussi | 0.6459 | 0.6260 | +3.09% | 6 → 9 | 0 → 1 |
| fp64 | si512 | langevin | 0.5358 | 0.5186 | +3.21% | 1 → 3 | 0 → 1 |
| fp64 | si512 | bussi | 0.5883 | 0.5689 | +3.29% | 1 → 3 | 0 → 1 |
| fp64 | hea500 | langevin | 0.8814 | 0.8820 | -0.07% | 1 → 9 | 0 → 1 |
| fp64 | hea500 | bussi | 0.9464 | 0.9239 | +2.38% | 6 → 9 | 0 → 1 |
| fp32 | si512 (1,024 steps) | langevin | 0.3497 | 0.3840 | -9.80% | 1 → 24 | 0 → 8 |
| fp32 | si512 (1,024 steps) | bussi | 0.3932 | 0.4350 | -10.62% | 1 → 26 | 0 → 3 |

- **fp64.** The shipped schedule saves 3.2% on Si 512 (Langevin and Bussi) and 2.4% for Bussi on the alloy.
- **fp32.** It costs 8.6% (Langevin) and 6.1% (Bussi) on Si 512 at 256 steps, and 9.8% and 10.6% over 1,024 steps.
  #893 (`b200-nvt-893.csv`, job 1015993) measured MPA-0 fp32 Si 512 at +1.36% (Langevin) and +3.04% (Bussi), with 8
  tuned rebuilds per 256 steps. These runs had 3.
- **Which part costs.** A separate check of fp32 Si 512 Langevin over 1,024 steps:
  - automatic width, tuning off: 0.3508 ms/step;
  - fixed 0.64 Å skin, tuning off: 0.3809;
  - tuned: 0.3834.

  The narrower skin accounts for the loss; the sparse virial adds little. Neither `TM_MD_STRETCH=0` (#960) nor
  `TM_MD_PLAN_SAFETY` changed the result.

### Across models and precisions (1 fs, 256 steps, rebuilds off → tuned)

| Model | Precision | Si 512 Langevin | Si 512 Bussi | CrMnFeCoNi 500 Langevin | CrMnFeCoNi 500 Bussi |
|---|---|---:|---:|---:|---:|
| MPA-0 | fp32 | -8.6% (1→3) | -6.1% (1→3) | -0.6% (1→9) | +3.1% (6→9) |
| MPA-0 | mixed | +1.4% (1→3) | -0.4% (1→3) | — | — |
| MPA-0 | fp64 | +3.1% (1→3) | +2.9% (1→3) | -0.1% (1→9) | +2.4% (6→9) |
| MP-0 | fp32 | -12.3% (1→7) | -12.3% (1→6) | +0.4% (6→9) | -1.0% (6→9) |
| MP-0 | mixed | -16.5% (1→7) | -16.2% (1→6) | — | — |
| MP-0 | fp64 | +3.7% (1→7) | +3.1% (1→6) | +1.6% (6→9) | +1.4% (6→9) |

MPA-0 mixed and fp64 come from a separate run; its fp64 Si 512 figures (+3.1%, +2.9%) agree with the matrix
(+3.2%, +3.3%).

### Why fp32 loses: the narrower skin no longer makes a call cheaper

Single `compute` calls on rattled Si 512 with fixed lists (200 calls, median):

| Model | Precision | Skin 0.64 Å, ms | Skin 1.0 Å, ms | 0.64 against 1.0 |
|---|---|---:|---:|---:|
| MPA-0 | fp32 | 0.3826 | 0.3756 | 1.9% slower |
| MPA-0 | fp64 | 0.5122 | 0.5491 | 6.7% faster |
| MP-0 | fp32 | 0.2130 | 0.2141 | 0.5% faster |
| MP-0 | fp64 | 0.4585 | 0.5006 | 8.4% faster |

- **fp64.** The 0.64 Å skin still saves 7–8% per call, which pays for its extra rebuilds.
- **fp32.** The saving has gone, so the extra rebuilds and replays are pure cost. MP-0 fp32 Si 512 now takes
  0.20 ms/step with tuning off, against 0.35 ms in #893. A rebuild therefore weighs relatively more.
- **MPA-0 fp32 at 1 Å** also gets the density and repulsion fusion for wider graphs, 32558ef6 (#807,
  `b200-wide-807.md`). That landed 35 minutes after the commit #893 measured (`876ed97d`).
- **Possible fix.** Restricting the schedule to fp64 matches these data: `_fixed_cell_tuning` would return `None` for
  fp32 and mixed models. It isn't made here. It needs the 3% gate on idle hardware and the #893 owner's view on
  mixed MPA-0, which is within ±1.4%.

## NVE: time saved by forcing the schedule (rebuilds off → forced)

| Precision | System | 0.5 fs | 1 fs (shipped) | 2 fs |
|---|---|---:|---:|---:|
| fp32 | si512 | -0.4% (1→1) | -1.4% (1→1) | +0.7% (1→1) |
| fp32 | hea500 | +3.5% (1→4) | +0.9% (1→7) | -5.0% (1→14) |
| fp64 | si512 | +9.8% (1→1) | +9.5% (1→1) | +9.5% (1→1) |
| fp64 | hea500 | +2.9% (1→4) | +0.4% (1→7) | -3.2% (1→14) |

- **0.5 fs.** NVE would gain from the schedule: +9.8% (fp64 Si), +3.5% and +2.9% (alloy).
- **2 fs.** It loses 3.2–5.0% on the alloy (rebuilds 1 → 14). The fp32 Si cases are within ±1.4%.
- **fp64 Si** gains 9.5–9.8% at every timestep, with one rebuild in each arm.

## Recommendation

- Keep the NVT schedule to Langevin and Bussi at 1 fs, and consider limiting it (and NVE's 0.64 Å choice) to fp64.
  Under it on current main, fp32 Si 512 loses 6–12% with either model, and MP-0 mixed loses 16%.
- Extending NVE to 0.5 fs is supported by these runs. Extending it to 2 fs isn't, without a width that depends on
  the timestep.
- Other SM architectures are not covered: this cluster has only B200s.

## Reproduction

```sh
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 fp64 --output nvt.json
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 fp64 --thermostats nve --output nve.json
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 --systems si512 --thermostats langevin bussi --timesteps 1 --steps 1024
```
