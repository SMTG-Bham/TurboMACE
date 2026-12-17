# CUDA MD skin pilots, #960

**Keep the existing automatic setting.** Across 16 cases the pilot retained
`auto` in 47 of 48 trials and increased total wall time by a median 26.76%.
This is a fixed-cell control for the neighbour reuse investigation. It does
not evaluate variable-cell minimum stretch.

## Setup

Baskerville B200, shared nodes, source `b6dea549`, CUDA 13.3. Measured
`bench/md_skin_pilot.py` at `b4399554` for jobs 1021040, 1021066,
1021074 and 1021068. Job 1021062 used `4d0ddc28` to sweep wider candidates.
The production engine was unchanged. The wrappers used the public
`MD.run(..., return_stats=True)` interface.

- Si 512 and 4,096 used cubic diamond silicon at initial 300 and 900 K.
  Al 500 used fcc aluminium at 1,200 K. These MPA-0 inputs started from
  a 0.02 Å rattle and ran at 1 fs. The aluminium start is a hot solid.
- The 81-atom water box used the OMAT-0 export at 300 K and 0.25 fs.
- Each case ran NVE without COM correction and Langevin NVT with COM
  correction and friction 0.01/fs, in fp32 and fp64. Log every 32 steps.
- The model load and one initial 128-step run with `auto` are outside
  timing. Each arm gets a fresh simulation with the same input and seed,
  including setup, graph construction, rebuilds and synchronisation.
  Three seeds (73–75) rotate pilot and full-run order. The selector only
  sees pilot wall times. It keeps `auto` unless the fastest alternative
  saves more than 3% during the pilot. It discards all pilot trajectories.
- The default request may tune both the width and the virial schedule on
  this hardware. An explicit width can disable that tuning. These results
  compare the public choices, including their other scheduling effects.

Run `python -m bench.md_skin_pilot model.tmace --case si512 --ensemble nvt --precision fp32`
with the desired case, ensemble and precision. The initial sweep (1021040)
used `--steps 2048 --pilot 128 --widths .25 .5 1` (the defaults, with
`--widths` available from the second revision). The second sweep
(1021062) used `--steps 4096 --pilot 128 --widths 1.5 2` on the
three smaller inputs.

## Results

The [case CSV](md-skin-pilot-960.csv) gives the medians across seeds. Times
are ms per productive step. The policy's `prod` excludes pilots and
`net_ms` includes the selection and all pilots. `fee_ms` measures the
extra cost per run. Savings are paired by seed, positive for less time.
`best` names the explicit width with the lowest median full-run time.
This retrospective comparison has access to all production timings and
is optimistic. `r_auto`, `r_fixed` and `rec` count production rebuilds.
The fixed time and rebuild columns follow the order in `widths`.
Throughput counts only productive atom-steps per second.

| NVT fp32 | Auto | 0.25 Å | 0.5 Å | 1 Å | Pilot total | Auto rebuilds | 1 Å rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si 512 | 0.335 | 0.375 | 0.342 | 0.334 | 0.426 | 55 | 1 |
| Si 4096 | 1.486 | 1.576 | 1.508 | 1.512 | 1.881 | 174 | 80 |
| Al 500 | 0.401 | 0.481 | 0.433 | 0.401 | 0.514 | 88 | 88 |
| Water | 0.253 | 0.308 | 0.267 | 0.253 | 0.331 | 52 | 52 |

Avoiding rebuilds alone was a poor predictor. The 1 Å list on Si 4096
reduced rebuilds by 54% yet increased full wall time. The pilot reduced
throughput from 2.757 to 2.178 million atom-steps/s there. For Si 512
the four short runs added a median 190.6 ms. Even a 1% steady-state
improvement at 0.335 ms/step would take roughly 57,000 steps to recover
that fee, before allowing for any change in motion.

The only apparent median policy win was fp64 NVT Si 512 on a noisy node
(7.75%). Repeating the three initial cases with large apparent fixed-width
gains on another node gave a 27.10% pilot penalty for Si 512 NVT,
29.19% for water NVT and 26.76% for Al NVE (1021066 and 1021074).
All three repeats selected the default every time. The initial trials
remain in the table and the headline statistic.

The wider candidates reduced rebuild counts further. For example, Si 512
NVT fp32 rebuilt 114 times with the default and once at both 1.5 and
2 Å. The faster explicit width still cost 2.19% more. Across 12 cases at
4,096 steps, the policy chose `auto` in 34/36 trials and lost all 36 after
charging for the pilots. The median time increase was 10.36%.

## Memory and output checks

The CSV records bytes. Peak PyTorch allocation includes the maximum over
all pilots and the policy run. Engine memory reports retained buffers after
each run. These measures do not capture every transient CUDA allocation.
For fp64 Si 4096 NVT, the PyTorch peak rose from 10.05 to 11.94 MiB. The
engine retained 494 MiB for both.

All 459 full trajectories completed. For each, reevaluate the exact final
geometry with `model.compute(atoms, skin=0.)` and compare the MD endpoint.
Maximum absolute differences across candidates, controls and repeats follow.

| Precision | Endpoints | Energy (eV/atom) | Force component (eV/Å) | Stress component (eV/Å³) |
| --- | ---: | ---: | ---: | ---: |
| fp32 | 207 | 1.14e-7 | 1.57e-6 | 6.91e-9 |
| fp64 | 252 | 1.40e-15 | 2.66e-15 | 1.56e-17 |

These are same-engine, fresh-neighbour checks at the endpoint. Do not
infer identical trajectories or model accuracy from them. Final Cartesian
positions relative to the matched default diverged by up to 5.32 Å in
fp32 and 0.284 Å in fp64 on the longer water NVE runs, including divergence
between repetitions of the default. In a separate deterministic control
(job 1021068, `TM_DETERMINISTIC=1`, NVE water, 2,048 steps), the explicit
1 Å and automatic 1 Å endpoints agreed exactly on all six trials.
Changing the width can change summation order even with deterministic
execution.

The accounting tests passed in jobs 1021035 and 1021056. The CPU tests
cover the selection margin, discarded work, invalid widths and a pilot winner
that loses over the full trajectory. No driver or
CUDA engine changes were made.
