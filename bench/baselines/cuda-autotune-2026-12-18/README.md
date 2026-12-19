# Calibrating CUDA forward convolution on an ASE workload

18 December 2026 · FP32 spline inference · energy, forces and stress

Keep the built-in dispatcher for short jobs. A fresh search took up to
16.5 s on the RTX 3060. For repeated simulations, tune on a representative
configuration and reuse the matching cache. On the B200 this changed
the outcome against Symmetrix at two intermediate silicon sizes. On
the A100 80 GB, even a 49,152-frame oxide trajectory barely repaid
a fresh search.

```python
from turbomace.ase import TurboMACECalculator

calc = TurboMACECalculator(model)  # loaded CUDA FP32 spline model
report = calc.autotune(atoms)
print(report["schedule"], report["cached"], report["seconds"])
atoms.calc = calc
```

Calibration times the ordinary dispatcher and eligible alternative CUDA
forward kernels. It checks each candidate's energy, forces and stress
before timing it. A candidate must beat the default again in a fresh
comparison. The method tunes the current model and separately checks
both neighbour lists when the calculator can switch to a shorter one.
Calling it again replaces the choice on the model. Other calculators
that share the model see the same choices.

See [the interface guide](../../../docs/guide/interfaces.md) and
[the cache and eligibility rules](../../../docs/reference/configuration.md#cuda-forward-calibration).
Ordinary calls never start a search.

## Results

The trajectory comparison uses `600cf860` with and without calibration. The
calculator rebuilds neighbour lists as needed. The first table gives
median times over four replays of the same frames. The search is timed
separately.
The fixed-geometry gate uses the pre-tuner baseline.

### How long does it take to recover the cost of calibration?

| GPU | Cell | Frames | Schedule | Default → tuned ms | Time saved per frame | Search (s) | Break-even steps |
|---|---|---:|---|---:|---:|---:|---:|
| RTX 3060 | Si 216 | 32,768 | reuse | 1.154 → 1.099 | 4.78% | 0.491 | 8,899 |
| RTX 3060 | Si 512 | 1,024 | auto | 2.160 → 2.153 | default | 0.463 | — |
| RTX 3060 | Si 1,728 | 1,024 | auto | 6.112 → 6.073 | default | 1.250 | — |
| RTX 3060 | Si 8,000 | 1,024 | reuse | 26.699 → 26.223 | 1.78% | 9.018 | 18,963 |
| RTX 3060 | SrTiO₃ 135 | 1,024 | reuse | 1.365 → 1.282 | 6.11% | 0.430 | 5,145 |
| RTX 3060 | SrTiO₃ 320 | 32,768 | reuse | 2.704 → 2.519 | 6.82% | 0.664 | 3,603 |
| RTX 3060 | SrTiO₃ 625 | 1,024 | auto | 3.809 → 3.811 | default | 1.259 | — |
| RTX 3060 | SrTiO₃ 5,000 | 1,024 | reuse | 26.863 → 26.410 | 1.69% | 16.526 | 36,468 |
| A100 80 GB | Si 512 | 1,024 | auto | 0.660 → 0.660 | default | 0.533 | — |
| A100 80 GB | Si 1,728 | 1,024 | auto | 1.606 → 1.605 | default | 0.621 | — |
| A100 80 GB | SrTiO₃ 625 | 49,152 | slab | 1.102 → 1.078 | 2.22% | 1.148 | 46,907 |
| A100 80 GB | SrTiO₃ 1,715 | 49,152 | slab | 2.491 → 2.452 | 1.57% | 1.708 | 43,632 |
| B200 | Si 512 | 32,768 | four | 0.314 → 0.302 | 3.83% | 0.289 | 24,036 |
| B200 | Si 1,728 | 32,768 | pair | 0.754 → 0.715 | 5.20% | 0.268 | 6,833 |
| B200 | Si 8,000 | 1,024 | auto | 2.258 → 2.257 | default | 0.469 | — |
| B200 | SrTiO₃ 625 | 32,768 | four | 0.525 → 0.481 | 8.33% | 0.343 | 7,862 |
| B200 | SrTiO₃ 1,715 | 32,768 | pair | 1.098 → 1.020 | 7.14% | 0.381 | 4,857 |
| B200 | SrTiO₃ 5,000 | 1,024 | auto | 2.206 → 2.210 | default | 0.901 | — |

For a new structure the fastest choice can be the default. That means
a one-off search without subsequent savings. In particular, on the B200
the measured alternatives did not improve the 8,000-atom Si or 5,000-atom
oxide runs. On the earlier `f561eb59` build, both the 32,768-atom Si
and 20,480-atom oxide replays also stayed on the default.

On the B200, all four runs of 32,768 frames recovered their search cost.
With one fresh search included, Si took 10.18 s instead of 10.28 s at
512 atoms and 23.70 s instead of 24.72 s at 1,728 atoms. SrTiO₃ took
16.10 s instead of 17.19 s at 625 atoms and 33.80 s instead of 35.99 s
at 1,715 atoms. The longer oxide run rebuilt the outer list 1,556 times after the initial build.
On the RTX 3060, a fresh search and 32,768 frames of Si 216 took
36.49 s against 37.81 s. SrTiO₃ 320 took 83.22 s against 88.60 s. Both
used the reuse schedule throughout. The table uses this clean rerun
(`wsllong2`). An earlier batch in reverse order (`wsllong`) exited with
a nonzero status after saving both complete records. They passed the
data checks and showed similar net savings, 3.51% and 5.15% respectively.

On the A100 80 GB, the 1,024-frame oxide runs suggested break-even at
23,849 and 42,306 steps. In fresh 49,152-frame trials, slower calibration
and a smaller measured gain put the estimates at 46,907 and 43,632.
Charging one new search reduced the net saving to 0.10% for 625 atoms
and 0.18% for 1,715. That is too small to rely on. The longer case
rebuilt its neighbour list 2,334 times. The table shows the longest
measured run of each size on each GPU. Times depend on motion and clocks.

A useful diagnostic came from the A100 80 GB in job 65038789. On
`7c04e154` the calibration recommended `slab` for both oxides but motion
kept the default active throughout both replays. Timing the shorter list
alone missed the workload. Measuring both lists led to `slab` on all
1,024 frames of each oxide in job 65043265.

### Cost of screening

A candidate cannot beat the fastest measured median after 17 of its 32
calls have exceeded that median. In a sorted sample both middle values
would then be higher, even if the remaining calls took zero time.
The search records the number of calls already made for each early exit.
The leading candidate still completes the full sample and fresh confirmations.

| Device | Cases | Reduction in median search time across cases | Same choices on both lists |
|---|---:|---:|---:|
| RTX 3060 | 8 | 8.8–50.0% | 25/32 |
| A100 80 GB | 4 | 13.3–17.5% | 14/16 |
| B200 | 8 | 5.6–23.7% | 32/32 |

`pruning.csv` compares two Python tuners on the same loaded model and
binary, with both search implementations and optional kernels warmed.
There are four pairs per case, alternating which search went first.
Each search forced a refresh. The percentages compare median elapsed
times per case. They include confirmation rounds, whose count can change
with noise. The rule is exact for a given sequence of timings. Independent
searches can measure different times and choose different schedules.
In `partial`, 0 denotes the original list and 1 the shorter one.
For example, `0-linear=17` means screening stopped after 17 measurements.

Reusing the extension digest and hashing the model just once per
calibration also cut warm lookup costs in an earlier experiment
(`d13e4196` to `f9606bdd`). For the 512-atom Si case that kept the
default, the 3060 went from 89 to 39 ms, the A100 80 GB from 183 to
79 ms and the B200 from 237 to 56 ms. These timings include checking
the input. The first lookup in a process still has to hash the binary.

### Fixed structure checks

Each row below compares a separate untuned baseline at `2dd4f01d` with
the tuned build at `600cf860`. See `paired.csv` for every size, phase,
control and repeat. Rates are atom-steps/s. Host peak RSS, Torch peak
allocation and the device-wide snapshot are in MiB.

| GPU and case | Baseline → tuned ms | Tuned rate | Host peak before → after | Torch peak | Device after |
|---|---:|---:|---:|---:|---:|
| RTX 3060, SrTiO₃ 320 | 2.122 → 1.987 | 161,070 | 4,395 → 4,394 | 1.39 | 2,187 |
| A100 80 GB, SrTiO₃ 625 | 1.130 → 1.009 | 619,236 | 1,168 → 1,170 | 3.61 | 918 |
| B200, SrTiO₃ 625 | 0.518 → 0.475 | 1,315,858 | 981 → 988 | 2.73 | 1,096 |

The median forward convolution time on those three cases fell from
558 to 389 µs, 266 to 236 µs and 141 to 99 µs respectively in separate
moving-frame profiles. A fixed-geometry speedup can exceed the gain on
a trajectory. Use the replay data to plan repeated work.

All 18 B200 and 12 RTX 3060 tuned cases passed the 3% fixed-structure
gate on the final tuner. On A100 80 GB, three of 18 tuned cases crossed
the threshold. Si 216 took 5.0% longer in the initial window and 7.9%
longer after the long warm-up. SrTiO₃ 135 took 8.3% longer after the long
warm-up. The dispatcher used the default for all three. Repeating each
four times on the same configuration yielded median changes of +0.16%,
+0.16% and +0.28%, respectively. The raw rows retain every original
failure. The untuned build also tripped the gate for Si 1,000 (+6.05%)
and SrTiO₃ 320 (+3.00% rounded). Four repeats of these untuned controls
had medians of +6.25% and −0.14%. The late untuned Si 512 repeats had
a median of +4.42%. The calibrated Si 1,000 repeats ranged from −5.59%
to +5.58%, with a median of −0.59%. These persistently noisy comparisons
prompted the additional checks below. Four initial comparisons against
the previous tuner also exceeded 3% with the default active. Their
four-repeat medians were within 1.6%.

On the 40 GB A100, job 65040188 tested the preceding tuner
(`f561eb59`). All 14 calibrated windows passed. Three untuned windows
crossed 3%, with +25.17% for SrTiO₃ 625 the largest. That run also had
large apparent speedups with unchanged schedules. Treat the individual
results with caution.

`rotation.csv` checks whether run order accounts for the A100 80 GB
variability. Three workers loaded the original, new default and tuned
models separately. Each worker used 300 initial calls. Each timed window
of 96 calls followed 24 additional warm-ups. One process at a time ran
in all six orders, each repeated three times. A new default process was
still up to 8.32% slower on the small oxide, even with the same schedule
as the calibrated worker. That comparison cannot separate a worker effect
from a binary change.

`crossover.csv` repeats the measurement with two independent workers for
each configuration, all on one CPU core to reduce host placement effects.
Each worker occupies each position twice in 12 rounds. Each ordered pair
of workers is adjacent twice within the rounds. Each worker has 24 warm-up
calls and 384 timed calls per round after initial preparation. Only one
worker issues calls at once. The three times for each round are the means
of the two corresponding workers. On the 80 GB A100 the median change
in wall time for the eight cases ranged from −0.18% to +0.21% without
calibration and from −3.62% to +0.50% with calibration. The 1,000-atom
Si control was −0.11%.

These checks reduce the evidence for a persistent regression on those
workloads. The original single-run flags remain relevant to short jobs.
The 3% rule also applies to the untuned path. Earlier versions had outliers
in both directions, including an initial +10.95% mixed SrTiO₃ 1,715
control on the RTX 3060. Its four repeats ranged from −1.31% to +1.63%.
No clock or power settings were changed.

### Shared memory on a 96-channel FP64 layer

The pre-tuner baseline reproduced a launch failure in the existing
scalar-input test suite on the RTX 3060. Its second layer requires
three channels per lane × 40 outputs × 128 threads × 8 bytes, or
122,880 bytes for a split reduction. The device limit is 101,376 bytes.
When that buffer does not fit, the engine now uses the existing unsplit
path. All 14 tests in `test_cuda_conv_l0.py` passed on the RTX 3060.

`shared.csv` compares a synthetic 96-channel Si model with 64 atoms
and `TM_FWD_CPT=3`, `TM_CONV_BASIS=0`, `TM_CONV_L0=0`, both values of
`TM_FWD_STAGE` and requested `TM_FWD_J` values 1 and 4. Each successful
entry uses 40 warm-up calls and seven samples of 48 calls. The forced
four-warp launch previously failed on the 3060. With staging and the fix
it took 3.903 ms. On the B200 the 232,448-byte limit allowed four warps
and the same case took 0.282 ms, compared with 0.283 ms before the fix.
The largest staged force differences from the original single-warp
reference were below 1.3e-16 eV/Å on both GPUs.

The separate 17-case FP32, mixed and FP64 gate for this fix changed by
less than 0.33% on the B200. Two mixed cases on the RTX 3060 initially
crossed 3%. The four fresh-process repeats had median changes of +2.03%
for Si 512 and +0.22% for SrTiO₃ 625. Two of the Si repeats still
crossed 3%. In a second test two preloaded processes alternated 16 times
on the same device. The median paired changes were −0.01% and −0.04%
respectively. `alternating.csv` retains all 96-call windows including a
slow first baseline. The new fallback did not activate for these layers.

### Portability beyond the measured devices

The search uses kernel eligibility, then real timings on the selected
GPU. Different GPUs can favour different schedules at the same cell size. The existing dispatcher still provides the baseline and
fallback.

For an additional compile-only check, job 1021754 built an instrumented
copy of the CUDA source at `600cf860`. It saved the five forward choices
generated for each model and their `cuda_math.cuh` header. The probe
emitted both forms of the source by toggling the generator's `sm100`
member for the dump and restoring it before normal execution. The two
models produced identical source hashes for a given form. The
instrumented `cuda_conv.cu` hash was
`1fbe18b76c165a4ab363fd2f6fb7cea6c96e4132de5f471f1c5e8a67d7297708`.
The instrumented build supplied no timings in this report.

For each architecture reported by NVRTC 13.3, the check compiled the
matching arithmetic form with `--gpu-architecture=sm_<arch>`,
`--std=c++17` and `-default-device`. Only SM100 used the paired arithmetic
form. All five kernel symbols were present in each binary across SM75,
80, 86, 87, 88, 89, 90, 100, 103, 110, 120 and 121. See `compiles.csv`
for `cuobjdump --dump-resource-usage`, input hashes and binary hashes.
Register counts ranged from 125 to 170. The slab variant reported an
8-byte stack on SM100, SM103 and SM110. Static shared memory excludes
dynamic launch buffers.

This checks code generation for the sampled programs. Driver loading,
register spills, occupancy, the selected schedule and speed still need
testing on each device. Only SM80, SM86 and SM100 were run on real
hardware in this study.

## RTX 3060 comparison on identical moving frames

The FP32 TurboMACE calculator at `600cf860` with calibration ran
faster than both public calculators for all ten cases in each of two rounds.
For the mean times, throughput ratios ranged from **1.17× to 1.76×**
versus Symmetrix 0.3.1 and **1.40× to 2.41×** versus staged Symmetrix-XL
0.3.0. Most of the advantage was already present in the default build.
The incremental change in throughput ranged from −1.6% to +8.8%.
The biggest gain came on SrTiO₃ with 135 atoms. The worst case was
SrTiO₃ with 5,000 atoms, where the default won on average
despite the gain in the separate 1,024-frame replay. Large-system gains
this small are sensitive to the workload and measurement window.

| Structure | Atoms | Default | Calibrated | Symmetrix | Staged XL |
|---|---:|---:|---:|---:|---:|
| Si | 216 | 187,142 | 199,611 | 157,291 | 95,804 |
| Si | 512 | 244,367 | 240,587 | 182,521 | 153,619 |
| Si | 1,000 | 273,536 | 272,843 | 196,634 | 182,032 |
| Si | 1,728 | 294,003 | 289,603 | 199,150 | 198,571 |
| Si | 8,000 | 309,077 | 308,780 | 201,983 | 219,785 |
| SrTiO₃ | 135 | 99,676 | 108,410 | 83,854 | 44,911 |
| SrTiO₃ | 320 | 121,139 | 128,009 | 109,143 | 79,492 |
| SrTiO₃ | 625 | 172,617 | 170,455 | 114,501 | 110,636 |
| SrTiO₃ | 1,715 | 185,264 | 183,045 | 109,455 | 122,592 |
| SrTiO₃ | 5,000 | 194,688 | 191,622 | 109,146 | 127,098 |

Rates are atom-steps/s. Each case used 224 shared NVE frames generated
with `replay.py`. The first 32 warmed each calculator. The wall timer covered
the remaining 192 position updates and ASE `calculate` calls with energy,
forces and stress, including the final CUDA synchronization. Costs of
export, loading, tuning and warm-up are excluded. Each implementation
ran in a fresh process per round. Round one used default, XL, Symmetrix,
calibrated order. Round two reversed implementation and case order and
used saved calibration choices.

`comparison.csv` stores both rounds, model and frame hashes, the
TurboMACE source revision and the extension digest. `base` and `tm`
use the same binary. `std` uses the experimental MACEFoundation
calculator and `xl` uses the staged cuda12-sm86 backend. Both were
accessed through the public interfaces in `bench.compare_native`.
Both XL processes printed a Kokkos CUDA finalization error on exit
after saving all outputs and timings. They returned status zero.
The comparisons use saved results for every case in both rounds.

Three frames per case (zero-based 32, 126 and 223) were compared
in each round. Maximum absolute force differences from calibrated
TurboMACE were 2.58e-6 eV/Å for the default, 7.10e-6 for Symmetrix and
5.26e-6 for XL, rounded up. Peer differences complement the independent
float64 oracle measurements.

## B200 silicon comparison

For Si with MPA-0 on a B200 the calibrated build was faster than
Symmetrix 0.3.1 in both rounds at all eight sizes (job 1021748). At
1,000 and 1,728 atoms, tuning reversed the ranking. At and above 8,000
atoms the search kept the normal dispatcher.

| Atoms | Default | Calibrated | Symmetrix | Calibrated / Symmetrix |
|---:|---:|---:|---:|---:|
| 216 | 1,017,055 | 1,078,915 | 873,822 | 1.235× |
| 512 | 1,611,166 | 1,668,914 | 1,506,328 | 1.108× |
| 1,000 | 1,903,631 | 2,025,846 | 1,963,205 | 1.032× |
| 1,728 | 2,264,324 | 2,393,281 | 2,311,218 | 1.036× |
| 2,744 | 2,645,625 | 2,808,980 | 2,549,217 | 1.102× |
| 8,000 | 3,541,669 | 3,530,332 | 3,024,269 | 1.167× |
| 13,824 | 3,656,946 | 3,651,978 | 3,144,696 | 1.161× |
| 32,768 | 3,868,996 | 3,861,360 | 3,265,693 | 1.182× |

Rates are atom-steps/s. As on the RTX 3060, each case used 32 warm-up
frames and 192 timed frames. Each GPU generated its
own frames. We ran default, Symmetrix and calibrated in the first round,
then the reverse order. `b200.csv` records the times.

To check the two narrowest wins, job 1021750 used 32 warm-ups followed
by 32,768 timed frames per round. The mean per-frame advantage in
throughput held at 2.55% for 1,000 atoms and 2.51% for 1,728 atoms.
Adding the full time for one new search to the two-round mean makes
the 1,000-atom case slightly slower than Symmetrix (16.462 vs 16.390 s).
The 1,728-atom case still wins (23.623 vs 23.912 s). The corresponding
untuned TurboMACE times were 16.866 and 24.722 s.

With the saved choices, the second round took 16.099 vs 16.392 s
and 23.516 vs 23.893 s respectively. These times include the measured
cache-hit costs of 0.096 and 0.169 s. These comparisons charge only
TurboMACE for calibration. They exclude model loading and warm-up for
all engines. See `long-b200.csv`. The long comparison checked 33 evenly
spaced frames per round. Across both jobs the largest force difference
between calibrated TurboMACE and Symmetrix was below 3.6e-6 eV/Å.

The cluster's MPA-0 checkpoint has a different file hash from the one on
the RTX 3060. Its TurboMACE export is byte-identical. The public
`symmetrix_extract_mace` command used that cluster checkpoint with
`--atomic-numbers 14`. The CSV files identify each checkpoint and export.
These B200 results cover only silicon and the standard experimental
MACEFoundation calculator.

## What the tests covered

- On the RTX 3060, the ASE and convolution group passed 190 tests and
  skipped 26. Across ASE and the CUDA backend tests together there were
  807 passes, 228 skips and nine failures, counting only the final run of
  each group. The 1,024-channel receiver test exceeded the local WSL
  memory budget. It passed on the B200. The 26 focused calibration tests
  passed on both GPUs. The B200 checks used the same final tests and
  TurboMACE code as the RTX 3060, compiled for the B200.
- The 3060 used Python 3.11 and PyTorch 2.8, the B200 Python 3.12 and
  PyTorch 2.15. The broad local run used separate pytest processes by
  group with one OpenMP and BLAS thread. Memory-limited groups were
  subdivided. The NVRTC helper was included for the cache tests. The
  default test settings request deterministic execution. The focused
  schedule tests explicitly exercise the normal atomic path too.
- All nine failing RTX 3060 tests also failed on `2dd4f01d` in isolated
  runs. In addition to the seven tests below, the exact-radial chunk
  test for the FP32 attention model measured 1.0771e-5 relative error
  against 1e-5 on both builds. The WSL allocation test expected an
  out-of-memory error that neither build raised. Both tests passed on
  the B200.
- On the B200, jobs 1021698 and 1021702 compared the candidate and
  baseline. Seven failures were common to both. The FP64 atomic energies,
  40-channel readout, three coupling-tree checks and two-channel receiver
  passed on both with `TM_TABLE_DEVICE=0 TM_SPLINE_PACK=0` (jobs 1021707
  and 1021705). Those tests compare tightly against CPU results.
  Using the host-built double spline tables on both backends removed a
  source of variation. The RTX 3060 also passed those six tests with
  host-built tables. This is a diagnostic setting only.
- The seventh B200 failure checks bitwise identity across elementwise
  switches. Disabling just `TM_SPH_FIXL` reproduced all the observed
  differences in that check. The other four switches tested separately
  gave identical arrays. The largest absolute differences were 2.28e-13
  eV/Å for forces and 4.66e-10 eV for the strain derivative, rounded up.
  The exact equality assertion still fails.
- No tolerances were relaxed. The default-path failures remain open.
  The documentation build passed with Sphinx warnings treated as errors.

## Reproduce the moving workloads

Use the model checkpoint and the same export settings for each comparison.
In the example below the first command after setting the directory runs
a new experiment. The last command checks the archived CSVs.

Run from the repository root with a built CUDA extension and the two
exported medium models. Set the CUDA device before starting Python.
`si4` means a 4 × 4 × 4 replication of the eight-atom diamond unit.
`sto5` uses five repeats of the five-atom perovskite unit on each axis.

```sh
d=bench/baselines/cuda-autotune-2026-12-18
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python "$d/replay.py" --mpa mpa.tmace --omat omat.tmace \
  --revision "$(git rev-parse HEAD)" --cases si4 sto5 si6 sto7 \
  --steps 1024 --out replay.json
python "$d/audit.py"
```

The script generates NVE frames with ASE velocity Verlet, 1 fs steps and
a 300 K initial temperature. Initial momenta use seed 325 and zero total
momentum. Replay starts with a fresh calculator for each pass. Four paired
passes alternate order. Two independent model instances use the same build,
with and without calibration. Timing includes position assignment and
synchronous ASE calls, including list maintenance. The integrator, model
load, calibration and the separate output audit are outside the timed loop.
The same frames are replayed within each comparison. Regenerating a
trajectory can change the frame hash because the default backward kernel
uses floating-point atomics.

`replay.csv` stores each pass, medians, the search and hit costs, the
frequency of each kernel and the count of outer lists rebuilt after the
first. Time including search adds one measured calibration to the median
replay. Break-even steps divide the search cost by the measured saving
per frame, rounded up. Blank means the default ran throughout or there
was no saving. The estimates assume the measured workload persists.
NVRTC and model preparation caches can already be warm.

## Independent checks

- `paired.csv` contains the fixed-structure 3% gate, including controls,
  initial failures and repeats. Positive changes mean more wall time.
  `plain` compares the new build without calibration to the original.
  `trial` enables calibration. `prior` runs the preceding tuner and
  `incremental` compares the current tuner to that preceding version.
  Pair by revision, job, phase, case and variant. `mode` is the main
  recommendation and `active` is the selection observed at the end of the
  timing window. `auto` uses the normal dispatcher. Small timing changes
  when both builds used the same kernel can reflect clock variation.
- The gate uses the ASE worker from `bench.suite` in fresh Linux child
  processes, forked before CUDA and TurboMACE initialization. The launcher
  provides the two structures and calls calibration before normal worker
  warm-up. The standard time, throughput and memory records go through
  `python -m bench.suite compare`. Each case has five samples of 36
  calls. `gate0` warms up for 48 calls. `long1` warms up for 300, which
  includes the late B200 transition. Case order alternates the builds.
  `re` and `small` repeat the initial window and `late` the long window.
  Repeat cases use fresh processes and can read the original choices.
  `short` and `rep` use the initial window. For local12, the previous and
  current searches initially wrote the same cache keys. After three later
  writes changed the saved choice, the moving-frame check restored the
  recorded trial choices in a separate directory and validated them on
  load. Subsequent comparisons gave each version its own directory.
- `builds.csv` maps extension digest prefixes to full SHA-256, native
  revisions and runtime versions. Python-only changes reuse a native
  binary. Peak RSS is host memory. Torch peaks cover its allocator.
  Device-wide usage after timing is a snapshot. The native allocation
  peak was not measured. GPU reports do not assert the CPU suite's controlled-node
  conditions.
- `moving.csv` checks 48 perturbed frames with coordinates shifted by
  up to 0.006 Å from the initial frame, plus list rebuilds, removal of an
  atom and return to the original system. Eligible B200 cases include
  another 48 frames after the delayed switch. Separate `TM_PROFILE=1`
  passes give median forward and backward convolution times in µs.
- `oracle.csv` compares every available schedule against a float64
  mace-torch calculator on rattled 511-atom Si and 624-atom SrTiO₃.
  The fixed-cell suite uses finite-output repeat validation. The separate
  oracle and frame comparisons check numerical accuracy. The OMAT export
  produced a sampled spline error warning of 1.37e-7 against a requested
  1e-7 on both builds. The oracle checks still passed. The largest observed
  force difference from the float64 reference was below 4.4e-6 eV/Å.
- `cache.csv` compares calibration hits before and after fingerprint
  reuse on the same loaded model. Both methods used identical saved
  choices. The first lookup starts without an in-process digest. Warm
  times are medians of the next seven paired lookups in alternating
  order. Cached choices are checked on the supplied atoms.
- `stability.csv` measures candidates directly on eight pairs of
  32-frame windows, reversing the shuffled order every other round.
  These experiments informed the confirmation rule. They are separate
  from execution with an automatically selected schedule.

## Source and input identities

| Revision | Change |
|---|---|
| `2dd4f01d5fe08c0bf9e20fc35e01589e52e59139` | Baseline, same engine as `9e6b18b8` |
| `1d875963dc51e8746ce93a67705d6b61aad6f889` | Initial opt-in search |
| `6604588398953c02efcb961cf9fbbd04ae4c6224` | Separate choices for delayed shorter lists |
| `d13e4196b078069c7188aba2ce682af2a4a5e7b8` | Factored forward kernels and shorter reuse tiles |
| `f9606bdd247b49b6471beffe3436fb3e6cb40332` | Reuse the library fingerprint |
| `7c04e154f126699b44f9878c148138119ea8dc17` | Confirm close results with another pair |
| `f561eb59df57259b2b7289df050defce8bdb84c8` | Retain both choices for early list switches |
| `45211996b24d39fc1c25f922c2fe19dd667d3d1b` | Check the per-block shared memory limit |
| `600cf8609d2ce16c66e65a492834f97203c83515` | Stop timing a candidate when its median must lose |

The build runners used source archives. The archive hashes of the edited
runtime files were checked against the worktree. The recorded revisions
identify those sources even when a run preceded the commit.
The last Python change was timed with the recorded tuner source.
The public method's docstring was updated after the first timings.
Each comparison uses the same hardware for both implementations. The native extension
digest in the gate metadata identifies the build used for that comparison.

| Structure | Export SHA-256 |
|---|---|
| Si, MPA-0 | `786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f` |
| SrTiO3, OMAT-0 | `3a099c99b58620e533abd237e7bac46faba9dcdc68103fde34478ea832582776` |

Cubic lattice parameters are 5.43 and 3.905 Å respectively. Both use
a Gaussian displacement of 0.03 Å with seed 0. The exports and checkpoint
weights are not redistributed here.
