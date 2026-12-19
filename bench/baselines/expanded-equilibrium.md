# Expanded-ensemble equilibrium check on OFF23-small water

Run from the repository root with a CUDA build of TurboMACE installed
and the test helpers on PYTHONPATH. The measurements used one A100,
four CPU cores and 32 GB of host memory per job.

```bash
export PYTHONPATH="$PWD/tests:${PYTHONPATH:-}"
python -u -m bench.expanded_equilibrium --model /path/to/off23-small.tmace
```

The model SHA-256 is `4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820`.
The benchmark requests FP32, deterministic evaluation, CUDA graphs, sync interval
16, hash noise and a 1 Å skin.

## Protocol

Start from 27 randomly oriented waters on a periodic 3 × 3 × 3 lattice
(seed 0, spacing 3.1 Å). Run 2 ps of NVT at 300 K (seed 7330). Copy this
common starting state for each of eight 10 ps trajectories. Use 0.5 fs steps,
Bussi thermostat (50 fs) and, for NPT, isotropic CRescale (250 fs,
0.45 GPa⁻¹). The two comparisons are independent of each other's output.

* At fixed volume, reweight one MultiThermal run at 300 K (seed 7331)
  to 290, 300 and 310 K. Compare whole-cell potential energy with unbiased
  NVT runs at those temperatures (seeds 7332–7334).
* At 300 K, reweight one MultiThermalMultiBaric run at 0.10 GPa (seed 7335)
  to 0.05, 0.10 and 0.15 GPa. Compare whole-cell volume with unbiased
  NPT runs at those pressures (seeds 7336–7338).

Each expansion uses the three comparison points as its ladder. OPES observes
50 samples spaced 20 steps apart before learning offsets, then continues
updating every 20 steps. Discard the first 2 ps of every trajectory and keep
every fifth step (3,200 rows). Apply `OPESExpanded.weights` to the retained
log for each target. Reference trajectories use equal weights.

## Uncertainty

Each ± gives one estimated standard error (SE). Delete each of eight
contiguous 1 ps blocks in turn, renormalize the remaining weights and take
√7 times the population standard deviation of the eight resulting means.
Differences subtract the direct average from the expanded average and combine
the two SEs in quadrature, assuming independent sampling after burn-in.
Kish effective sample size (1 / Σw² for normalized weights) measures weight
concentration only. Time correlation reduces the independent information.

## A100 measurements

Slurm job 65132176 used commit `5c55a81d` on one NVIDIA A100-SXM4-80GB
with PyTorch 2.13.0+cu130. TurboMACE retained the FP32 radial spline tables
after warning that their sampled error was 1.1 × 10⁻⁷ against a 10⁻⁷
tolerance. Both arms used those tables.

| T (K) | Reweighted U (eV) | NVT U (eV) | Difference (eV) | Kish rows |
| ---: | ---: | ---: | ---: | ---: |
| 290 | −56201.460 ± 0.077 | −56201.439 ± 0.092 | −0.021 ± 0.120 | 2732 |
| 300 | −56201.273 ± 0.094 | −56201.194 ± 0.130 | −0.079 ± 0.160 | 3167 |
| 310 | −56201.067 ± 0.109 | −56200.749 ± 0.089 | −0.318 ± 0.141 | 2456 |

Both energy series increase with temperature. The 310 K reweighted mean
is lower by 2.26 combined SEs (11.8 meV per molecule). This discrepancy
remains unresolved. At 290 and 300 K the differences are below one SE.

| P (GPa) | Reweighted volume (Å³) | NPT volume (Å³) | Difference (Å³) | Kish rows |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 721.37 ± 14.40 | 722.53 ± 6.12 | −1.16 ± 15.65 | 2676 |
| 0.10 | 708.96 ± 8.83 | 708.81 ± 7.56 | +0.15 ± 11.62 | 3190 |
| 0.15 | 699.43 ± 7.36 | 677.15 ± 2.63 | +22.28 ± 7.82 | 2950 |

Both series contract with increasing pressure. At 0.15 GPa the reweighted
volume exceeds the reference by 2.85 combined SEs.

## Planned follow-up

After seeing the first 310 K difference, we fixed three additional full
repeats before collecting their results. Job 65132434 used `3d15b1cb`
(includes the fused thermal update from `a053b212`). Append
`--replicates 1 2 3` to the command above. Each repeat r sets the lattice
orientation seed to r and adds 10r to all MD seeds. Every target, duration
and analysis setting stays fixed. The original run is reported separately
because it prompted the follow-up and used the earlier implementation.

| Repeat | T (K) | Reweighted U (eV) | NVT U (eV) | Difference (eV) | Kish rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 290 | −56201.557 ± 0.087 | −56201.462 ± 0.079 | −0.095 ± 0.117 | 2739 |
| 1 | 300 | −56201.359 ± 0.079 | −56200.952 ± 0.076 | −0.407 ± 0.110 | 3155 |
| 1 | 310 | −56201.178 ± 0.069 | −56200.846 ± 0.094 | −0.332 ± 0.117 | 2499 |
| 2 | 290 | −56201.435 ± 0.053 | −56201.091 ± 0.064 | −0.344 ± 0.083 | 2740 |
| 2 | 300 | −56201.238 ± 0.069 | −56201.110 ± 0.101 | −0.129 ± 0.122 | 3154 |
| 2 | 310 | −56201.035 ± 0.095 | −56200.971 ± 0.054 | −0.064 ± 0.109 | 2447 |
| 3 | 290 | −56201.505 ± 0.109 | −56201.488 ± 0.063 | −0.017 ± 0.126 | 2480 |
| 3 | 300 | −56201.251 ± 0.118 | −56201.177 ± 0.084 | −0.073 ± 0.145 | 3153 |
| 3 | 310 | −56200.997 ± 0.132 | −56201.044 ± 0.050 | 0.047 ± 0.141 | 2514 |

| Repeat | P (GPa) | Reweighted volume (Å³) | NPT volume (Å³) | Difference (Å³) | Kish rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.05 | 709.09 ± 5.32 | 726.93 ± 4.34 | −17.84 ± 6.86 | 2992 |
| 1 | 0.10 | 702.53 ± 5.60 | 698.75 ± 5.02 | 3.78 ± 7.52 | 3195 |
| 1 | 0.15 | 695.69 ± 5.99 | 693.29 ± 7.66 | 2.40 ± 9.73 | 2949 |
| 2 | 0.05 | 697.79 ± 3.89 | 713.70 ± 9.31 | −15.91 ± 10.09 | 2987 |
| 2 | 0.10 | 692.84 ± 3.51 | 701.07 ± 5.39 | −8.22 ± 6.43 | 3197 |
| 2 | 0.15 | 688.20 ± 3.25 | 715.65 ± 5.65 | −27.45 ± 6.51 | 3064 |
| 3 | 0.05 | 714.92 ± 8.44 | 719.86 ± 3.59 | −4.94 ± 9.17 | 2773 |
| 3 | 0.10 | 705.26 ± 6.43 | 706.90 ± 8.45 | −1.64 ± 10.62 | 3188 |
| 3 | 0.15 | 697.80 ± 5.66 | 705.44 ± 5.54 | −7.64 ± 7.92 | 3002 |

### Variation across independent starts

For each target, average the three follow-up differences with equal weight.
The SE here is their sample standard deviation divided by √3. Approximate
pointwise 95% Student t intervals use 2 degrees of freedom (mean ± 4.303 SE)
and assume approximately normal replicate differences. Units are eV for
energy and Å³ for volume.

| Target | Mean difference ± between-repeat SE | 95% interval |
| ---: | ---: | ---: |
| 290 K | −0.152 ± 0.099 | −0.577 to 0.273 |
| 300 K | −0.203 ± 0.103 | −0.647 to 0.241 |
| 310 K | −0.116 ± 0.112 | −0.600 to 0.368 |
| 0.05 GPa | −12.90 ± 4.02 | −30.19 to 4.39 |
| 0.10 GPa | −2.03 ± 3.47 | −16.96 to 12.90 |
| 0.15 GPa | −10.90 ± 8.77 | −48.63 to 26.83 |

The 310 K gap recurs in repeat 1, shrinks in repeat 2 and changes sign in
repeat 3. At 0.15 GPa repeat 2 has a large gap opposite to the original
one. Its direct NPT volume even rises between 0.10 and 0.15 GPa. The
three follow-up means for energy are all negative, and all three 0.05 GPa
differences are negative. Every interval includes zero, yet the intervals
are too wide to establish equilibrium agreement.

One ps blocks may miss slow relaxation. The jackknife holds the adaptive
bias history fixed, and trajectories within a repeat share an initial state.
Targets share expanded samples, so their discrepancies are correlated.
Three independent starts give limited precision. The follow-up changes
both seeds and implementation, so it cannot isolate the kernel's effect.
This small, short water benchmark leaves systematic bias unresolved.
Longer production, independent equilibration and checks across block lengths
would help distinguish sampling variability from persistent differences.

## Independent 50 ps runs

BlueBEAR jobs 65132782 (temperature) and 65132781 (pressure) used the
same FP32 model on two A100s. The radial spline diagnostic reported a
sampled error of 1.1 × 10⁻⁷ against a tolerance of 1.0 × 10⁻⁷. Both the
expanded and direct runs retained the float32 tables.

Use a fresh output directory for each model or configuration. The script
reuses complete batches from that directory when resuming an interrupted run.

```bash
export PYTHONPATH="$PWD/tests:${PYTHONPATH:-}"
export TM_DETERMINISTIC=1 TM_MD_GRAPH=1 TM_MD_SYNC=16
python -m bench.expanded_long temperature results --model /path/to/off23-small.tmace
python -m bench.expanded_long pressure results --model /path/to/off23-small.tmace
python -m bench.expanded_long_analysis results
```

Each condition runs eight 27-water systems in one batch. Every system
starts from its own random orientations and velocities. Batch seeds are
73300–73303 for temperature and 73310–73313 for pressure, starting with
the expanded batch and then each direct target in ascending order.
Orientation seeds are 100 times the batch seed plus the zero-based replica
index. All 64 trajectories use the same timestep, thermostat, barostat
where applicable, and ladders as above. Each trajectory runs for 100,000
steps (50 ps), discarding the first 10 ps for equilibration. Sampling every
10 steps gives 8,000 production rows per trajectory.

We normalize weights within each trajectory, then average the eight
estimates equally. The primary uncertainty uses a two-sided 95% Welch
interval for the difference between expanded and direct means across
independent trajectories. Intervals are pointwise. Each group of three
targets shares the same expanded trajectories. A separate check deletes
contiguous blocks of 1, 2, 5 or 10 ps, renormalizes the remaining weights
and combines the individual jackknife variances for the mean difference.
We also compare the two 20 ps halves of production.

All trajectories completed. Differences are expanded minus direct. Energies
are eV per 27-water cell and volumes are Å³ per cell.

| Target | Expanded | Direct | Difference ± SE | 95% interval |
|---|---:|---:|---:|---:|
| 290 K | −56201.55884 | −56201.58995 | +0.03111 ± 0.04984 | −0.07859 to +0.14081 |
| 300 K | −56201.35572 | −56201.28592 | −0.06979 ± 0.03145 | −0.13774 to −0.00185 |
| 310 K | −56201.15634 | −56201.13416 | −0.02218 ± 0.03081 | −0.08951 to +0.04516 |
| 0.05 GPa | 691.24 | 696.57 | −5.33 ± 5.44 | −17.00 to +6.35 |
| 0.10 GPa | 685.60 | 688.63 | −3.03 ± 4.66 | −13.03 to +6.97 |
| 0.15 GPa | 680.46 | 684.24 | −3.78 ± 4.94 | −14.43 to +6.88 |

| Target | 1 ps SE | 2 ps SE | 5 ps SE | 10 ps SE | First half difference | Last half difference |
|---|---:|---:|---:|---:|---:|---:|
| 290 K | 0.0193 | 0.0241 | 0.0306 | 0.0351 | +0.0331 | +0.0446 |
| 300 K | 0.0181 | 0.0220 | 0.0276 | 0.0326 | −0.0493 | −0.0918 |
| 310 K | 0.0210 | 0.0255 | 0.0318 | 0.0365 | +0.0037 | −0.0632 |
| 0.05 GPa | 1.45 | 1.88 | 2.57 | 3.30 | −10.85 | −0.22 |
| 0.10 GPa | 1.23 | 1.59 | 2.08 | 2.58 | −1.72 | −4.30 |
| 0.15 GPa | 1.03 | 1.29 | 1.66 | 1.96 | −4.44 | −2.82 |

The previous 310 K difference diminished. All three volume intervals
include zero. At 300 K the expanded estimate is lower by 2.58 meV per
water molecule, and the pointwise interval narrowly excludes zero.
This is one of six correlated comparisons. The short blocks underestimate
uncertainty, especially for volume, where even 10 ps blocks yield smaller
errors than independent starts. The runs leave the source of the 300 K
difference unresolved and do not establish equivalence.

## Investigating the 300 K difference

The original comparison used independent lattices and thermostat streams.
The unweighted expanded trajectory mean was 0.09992 eV below direct NVT.
Reweighting added 0.03013 eV, leaving a difference of −0.06979 eV.
Dropping any one trajectory gave differences from −0.08707 to −0.05558 eV.
Each trajectory had at least 7,841 effective rows by the weight-only Kish
measure out of 8,000. This measure ignores autocorrelation.

The two-sided Welch p-value was 0.0449 for this target, or 0.269 after a
Bonferroni adjustment for all six original comparisons. This is a
retrospective sensitivity check. The initial result motivated a separate
test specifically at 300 K.

Reweighting the independent direct NVT trajectories to 300 K provides
a cross-check that does not use the OPES bias. The following are whole-cell
potential energies in eV with standard errors across eight starts.

| Source | Estimate at 300 K |
|---|---:|
| Direct 290 K | −56201.38686 ± 0.04111 |
| Direct 300 K | −56201.28592 ± 0.01888 |
| Direct 310 K | −56201.35126 ± 0.02217 |
| Expanded | −56201.35572 ± 0.02515 |

The estimates from both neighboring temperatures are closer to the
expanded result. These estimates are subject to finite sampling too.

### Matched-start experiment

Run both batches with the environment and model above. Supply the original
50 ps experiment directory as the first argument of the analysis.

```bash
python -m bench.expanded_paired /path/to/off23-small.tmace paired 0
python -m bench.expanded_paired /path/to/off23-small.tmace paired 1
python -m bench.expanded_diagnose results paired
```

Jobs 65133502 and 65133505 used 16 fresh 27-water systems in two batches.
After 20 ps of NVT at 300 K, each system supplied identical initial positions
and velocities to direct NVT and a 290/300/310 K expansion. The two branches
used different thermostat streams. We retained the last 40 ps of each 50 ps
trajectory and normalized weights separately per trajectory. The primary
statistic is the mean of the 16 within-pair energy differences, with a
two-sided Student t interval using 15 degrees of freedom. The two batches
and production halves are diagnostics.

During preparation, the mean kinetic temperature reached 299.7 K in the
2–4 ps window, yet mean potential energy fell by a further 0.34 eV per cell
between 2–4 and 18–20 ps. Temperature alone did not establish equilibration.

To check the estimator independently, the analysis subtracts a constant
from each energy series and accumulates the ordinary weighted Boltzmann sums.
This avoids the production log-space recurrence. The log interval of 10
steps includes every 20-step update, including all 50 initial observations.
A separate control runs a single 300 K state for 4,000 steps with the same
noise as direct NVT. It should have zero bias.

### Findings

Both A100 jobs finished. They retained the same FP32 tables and reported
the same spline tolerance warning as the original 50 ps runs. The matched
results below are in eV per 27-water cell.

| Sample | Expanded | Direct | Expanded minus direct |
|---|---:|---:|---:|
| Batch 0, eight pairs | −56201.40112 | −56201.32436 | −0.07676 |
| Batch 1, eight pairs | −56201.31485 | −56201.40867 | +0.09382 |
| All 16 pairs | −56201.35799 | −56201.36652 | +0.00853 |

The paired SE was 0.03282 eV and the 95% interval was −0.06143 to
+0.07849 eV. The difference corresponds to +0.32 meV per water molecule.
The first and last 20 ps of production gave −0.00092 and +0.01752 eV.
Mean kinetic temperatures were 299.71 K for expanded and 299.72 K for
direct dynamics.

* The one-state bias was zero and its physical energy matched direct NVT
  exactly at all 401 logged steps per system, including initialization.
* Across 160,016 logged expanded samples the maximum absolute bias replay
  error was 7.13 × 10⁻¹² eV. Final free-energy offsets agreed within
  8.42 × 10⁻¹² eV. Logged U equaled the physical energy at every row.
  The maximum relative error in reconstructed 300 K weights was 2.11 × 10⁻¹⁰.
* As a sensitivity check, subtracting the running normalization from the
  bias before weighting changed the estimate by −0.00017 eV. This does
  not account for a gap of the original size in these matched runs.
* The CPU regression in `test_thermal_energy_zero` adds a −56,201 eV
  constant and checks the bias, its derivative and all three sets of
  weights over 4,950 updates.

The expanded estimate moved by −0.00227 eV from the earlier experiment.
The direct estimate moved by −0.08059 eV, more than the original discrepancy.
The opposite batch differences show substantial variation between sets
of eight pairs. Together with the slow potential-energy relaxation, this
favors finite sampling and preparation sensitivity over a consistent error
in the reweighting implementation. The experiment changed both preparation
and seeds, so it cannot identify their separate contributions. The interval
still allows small systematic effects. No production estimator change was
made.
