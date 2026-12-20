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
  (9.8–10.6% over 1,024 steps). #893 measured +1.4% and +3.0% for the same model, precision and size. In fp64 the
  same cases save 3.2–3.3%.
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
- **Cause.** Not established. Candidates are the changes to CUDA MD lists and stepping since #893 (#929, #960). A
  bisection needs native rebuilds at the #893 commit `876ed97d`.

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

- Keep the NVT schedule to Langevin and Bussi at 1 fs. Recheck fp32 small cells on main before relying on it there.
- Extending NVE to 0.5 fs is supported by these runs. Extending it to 2 fs isn't, without a width that depends on
  the timestep.
- Other SM architectures are not covered: this cluster has only B200s.

## Reproduction

```sh
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 fp64 --output nvt.json
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 fp64 --thermostats nve --output nve.json
python -m bench.md_schedule mpa-0-medium.tmace --precision fp32 --systems si512 --thermostats langevin bussi --timesteps 1 --steps 1024
```
