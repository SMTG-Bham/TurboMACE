# How much of the native CUDA gain survives a simulation?

19 December 2026. The workloads use periodic rocksalt MgO, fp32 spline
inference and the public Symmetrix 0.3.1 experimental MACE evaluator.
Speedup divides Symmetrix wall time by TurboMACE wall time. Values below
1 favour Symmetrix. Compare within each row.

With MP-0, full fixed-cell MD was 1.42–1.63× as fast on the two
cluster GPUs. B200 NPT replay reached 25.95×, while the complete NPT
simulation reached 7.59×. The fixed-cell advantage did not carry over
to MPA-0 or OMAT-0 with the default sequence call.

## Complete runs with MP-0 medium on 1,000 atoms

Both engines drove the same ASE integrators and optimiser through small
calculator adapters. Each started from the same state and evolved under
its own forces. Times include integration or optimisation, calculator
calls, neighbour handling and host outputs. They exclude loading,
initialisation of the driver and first-use compilation. Each row uses
the mean of two complete runs per engine in TM, Symmetrix, Symmetrix,
TM order. Short runs measure throughput here. They do not establish
equilibrium statistics or long-term energy conservation.

| GPU | Run | Steps | Evaluations | TurboMACE s | Symmetrix s | Speedup |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | NVE | 128 | 129 | 0.3671 | 1.1365 | 3.10× |
| RTX 3060 | NVT | 128 | 129 | 0.3958 | 1.2283 | 3.10× |
| RTX 3060 | NPT | 128 | 257 | 0.7407 | 3.2444 | 4.38× |
| RTX 3060 | FIRE | 123 | 124 | 1.0398 | 2.4962 | 2.40× |
| A100 | NVE | 128 | 129 | 0.1861 | 0.2921 | 1.57× |
| A100 | NVT | 128 | 129 | 0.2425 | 0.3449 | 1.42× |
| A100 | NPT | 128 | 257 | 0.3812 | 2.0836 | 5.47× |
| A100 | FIRE | 123 | 124 | 1.3350 | 2.7860 | 2.09× |
| B200 | NVE | 128 | 129 | 0.0860 | 0.1399 | 1.63× |
| B200 | NVT | 128 | 129 | 0.1160 | 0.1663 | 1.43× |
| B200 | NPT | 128 | 257 | 0.1853 | 1.4063 | 7.59× |
| B200 | FIRE | 123 | 124 | 0.8952 | 1.9708 | 2.20× |

All variable-cell relaxations converged in 123 steps. Within each GPU,
final energies spanned less than 1e-7 eV/atom across the four relaxations.
The NPT driver made two evaluations per step after the initial evaluation.
Replaying one saved frame per step misses the intermediate evaluation
and all integration work.

## Native replay on 1,000 atoms

Each pair saw exactly the same positions and cells saved during a
TurboMACE simulation. Calls return host energy, forces and stress or
virial. Each time is the median of four block means. Hits count reused
TurboMACE neighbour lists during a separate validation replay.

| GPU | Model | Frames from | TurboMACE ms | Symmetrix ms | Speedup | Hits |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MP-0 | NVE | 2.4074 | 8.1523 | 3.39× | 96/96 |
| RTX 3060 | MP-0 | NVT | 2.4706 | 8.9576 | 3.63× | 96/96 |
| RTX 3060 | MP-0 | NPT | 2.5321 | 15.5575 | 6.14× | 96/96 |
| A100 | MP-0 | NVE | 0.8151 | 1.5610 | 1.92× | 96/96 |
| A100 | MP-0 | NVT | 0.7973 | 1.5484 | 1.94× | 96/96 |
| A100 | MP-0 | NPT | 0.9079 | 12.7106 | 14.00× | 96/96 |
| B200 | MP-0 | NVE | 0.3307 | 0.6956 | 2.10× | 96/96 |
| B200 | MP-0 | NVT | 0.3283 | 0.6920 | 2.11× | 96/96 |
| B200 | MP-0 | NPT | 0.3607 | 9.3601 | 25.95× | 96/96 |
| RTX 3060 | MPA-0 | NVE | 9.2353 | 7.9996 | 0.87× | 0/64 |
| RTX 3060 | MPA-0 | NPT | 9.4848 | 15.2827 | 1.61× | 0/64 |
| A100 | MPA-0 | NVE | 2.5611 | 1.5683 | 0.61× | 0/64 |
| A100 | MPA-0 | NPT | 2.6801 | 12.7797 | 4.77× | 0/64 |
| B200 | MPA-0 | NVE | 1.3166 | 0.6964 | 0.53× | 0/64 |
| B200 | MPA-0 | NPT | 1.4794 | 9.3146 | 6.30× | 0/64 |
| A100 | OMAT-0 | NVE | 2.4123 | 1.5630 | 0.65× | 0/64 |
| A100 | OMAT-0 | NPT | 2.6659 | 12.6129 | 4.73× | 0/64 |

The large NPT ratio is specific to this evaluator and changing cell.
The [controlled strain experiment](cuda-mp0-materials.md) shows the
same pattern. The timings give no information about the internal
cause in Symmetrix. MPA-0 lost on the fixed-cell trajectory. The
one-structure sequence path in [TurboMACE](../../python/turbomace/_auto_skin.py)
enables automatic reuse for MP-0 fp32 spline at 216–13,824 atoms.
A zero hit count alone cannot explain a difference between models.

## Does the call shape matter for MPA-0?

In a separate NVE replay, use the same 1,000 atoms and 64 timed frames
for four alternatives. The first and third TurboMACE columns take a
one-item sequence. The middle column takes an individual ASE structure.
All columns include neighbour handling. Values are median ms per call.

| GPU | Model | `[atoms]` | `atoms` | `[atoms]` with 0.25 Å skin | Symmetrix |
|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 9.1228 | 9.2670 | 7.1875 | 8.0511 |
| A100 | MPA-0 | 2.4191 | 2.4237 | 1.8063 | 1.5517 |
| B200 | MPA-0 | 1.2949 | 0.7100 | 0.8187 | 0.6958 |
| A100 | OMAT-0 | 2.4239 | 2.4254 | 1.8066 | 1.5530 |

On B200 the single-structure call almost closed the MPA-0 gap. The
SM100 automatic policy also covers MPA-0 when passed a bare structure.
On RTX 3060 an explicit skin brought MPA-0 below the Symmetrix time.
On A100 it helped both models, though Symmetrix still took less
time. These are different public call options on the same
revision. The sequence and bare calls have different output shapes.

The control rotated the order of the four alternatives, with 30 warm-ups
and 64 timed calls per block. In the CSV, `tm` means the default list,
`single` the bare structure, `skin` the explicit skin and `sx` Symmetrix.
Each control reports its own maximum errors against a fresh search.

## MP-0 scaling on NVE frames

| GPU | Atoms | TurboMACE ms | Symmetrix ms | Speedup | TM atom-steps/s | Hits |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 8,000 | 21.8276 | 70.1517 | 3.21× | 366,508 | 27/32 |
| RTX 3060 | 16,000 | 70.0317 | 141.5464 | 2.02× | 228,468 | 0/32 |
| RTX 3060 | 32,000 | 131.2571 | 282.4515 | 2.15× | 243,796 | 0/32 |
| RTX 3060 | 64,000 | 265.7868 | 567.4646 | 2.14× | 240,794 | 0/32 |
| A100 | 8,000 | 4.7222 | 10.4832 | 2.22× | 1,694,136 | 27/32 |
| A100 | 16,000 | 11.5772 | 20.6381 | 1.78× | 1,382,026 | 0/32 |
| A100 | 32,000 | 20.4567 | 40.8190 | 2.00× | 1,564,281 | 0/32 |
| A100 | 64,000 | 38.4782 | 81.7282 | 2.12× | 1,663,278 | 0/32 |
| B200 | 8,000 | 2.0777 | 4.2416 | 2.04× | 3,850,362 | 27/32 |
| B200 | 16,000 | 6.0323 | 8.1913 | 1.36× | 2,652,372 | 0/32 |
| B200 | 32,000 | 9.4867 | 16.1370 | 1.70× | 3,373,139 | 0/32 |
| B200 | 64,000 | 16.6019 | 31.8077 | 1.92× | 3,854,981 | 0/32 |

## Output checks

Maximum absolute component differences from the same TurboMACE export
with a fresh search (`skin=0`) at the same coordinates. Check all timed
frames at 1,000 atoms and the first, middle and last timed frames at
larger sizes. Symmetrix stress uses the public virial convention and
instantaneous cell volume. These are fp32 consistency checks with no
independent float64 oracle.

| Engine | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| TurboMACE | 0 | 6.024e-07 | 2.416e-09 |
| Symmetrix | 2.287e-07 | 4.084e-06 | 4.441e-08 |

The maxima above cover the main replay and scaling rows. Control errors
are tabulated separately in the CSV.

## Reproduction and limits

The measured revision was `de04bb5c2006b85f6ef989e88a67623ca84b9942`
(engine `90ed56034ca841276e27dd110f3661c213f6c67b`). The two changed
Python files were checked by SHA-256. Each system reused the extension
from the [MP-0 comparison](cuda-mp0-native-symmetrix.md#reproduction).
The run manifest lists versions and hashes for each host. The tested
MP-0 file was identical across GPUs. MPA-0 exports differed on BlueBEAR.
OMAT-0 was available on BlueBEAR, where the local checkpoint was exported
with `turbomace.export.checkpoint.export_model_file` before timing. All
runs used the default fp32 spline fit and validation. The existing
coefficient rounding warning was retained.

- For each checkpoint use the public
  `symmetrix_extract_mace --model MODEL --atomic-numbers 8 12 --num-spline-points 1024 --output mgo.json`.
  Call the experimental float32 `MACEFoundation.evaluator.compute` on
  host positions, int32 numbers, cell and periodic flags. Use
  `model.compute([atoms], forces=True, stress=True)` with default skin
  for TurboMACE. Always request all three outputs. Live runs use
  identical ASE calculator adapters that provide the model energy as
  both energy and free energy for the cell filter.
- Start with cubic MgO at 4.21 Å, rattle 0.01 Å with ASE seed 13.
  Repeat 5³, 10³, 10×10×20, 10×20×20 or 20³. Initialise at 300 K using
  Maxwell–Boltzmann velocities with NumPy RandomState 31 and remove
  centre-of-mass motion with `Stationary`. Step by 1 fs. Use ASE
  VelocityVerlet, Langevin (300 K, friction 0.01/fs, RandomState 32),
  or isotropic NPTBerendsen (300 K, zero pressure, 100 fs thermal and
  500 fs pressure time constants, compressibility 1/(160 GPa)).
  Berendsen coupling is a changing-cell workload here.
- For relaxation start at 4.30 Å with a 0.035 Å rattle, seed 13.
  Use ASE FIRE and FrechetCellFilter with default parameters, a
  0.02 eV/Å maximum filter force threshold and 240-step limit. The
  timed section is `run`, with no trajectory output or logging.
- Save one initial frame and one after each step for replay. Generate
  independently on each GPU and model, then use that sequence for both
  evaluators on that GPU. Warm each on frames 0–29. In each of four
  rounds alternate which engine starts, replay 0–29 as warm-ups and
  time the remaining 96, 64 or 32 frames with CUDA synchronization at
  both boundaries. Copy positions and cell to the ASE structure for
  each call. Exclude trajectory generation and numerical checks.
- At 64,000 atoms on the RTX 3060 the evaluators could exceed the 12 GiB
  device budget together. Time all TurboMACE blocks, release that model,
  then time all Symmetrix blocks on the same frames. This exception to
  alternating order leaves the result more sensitive to clock drift.
  Device snapshots here are separate. The zero in the hits column
  follows the size guard and a missing list on the three sampled frames.
- One thread per BLAS and OpenMP pool. Cluster hosts were shared.
  The RTX 3060 ran under WSL2 and also served a desktop. Neither
  CPU model nor driver version is held fixed across GPU types.
  Do not infer a hardware ranking from the ratios.

[Timing data](cuda-mgo-dynamics.csv) include wall time, rates, endpoint
diagnostics and numerical checks. The native rows for each standard replay
share a single process memory reading. Peak RSS and PyTorch peak
allocation are cumulative through that measurement. The latter excludes
native allocations. Device use is a snapshot, including other resident
allocations. No isolated native GPU high-water mark was available.

[Run manifest](cuda-mgo-runs.csv) gives the jobs, versions, extension,
model and driver hashes. Input hashes cover the saved float64 array of
positions followed by the three cell vectors per frame in C order.
