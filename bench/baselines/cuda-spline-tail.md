# Stopping at the last active CUDA spline edge

20 December 2026. Keep the current forward loop. Skipping the inactive
suffix saved time on the A100 jump trajectory, but neither implementation
gave a consistent improvement across motion types and GPUs. Both builds
were isolated experiments. There is no new setting or inference change.

## Wall time

The [matched comparisons](cuda-spline-tail.csv) use the native
`compute([atoms], forces=True, stress=True)` interface, CUDA fp32
splines and the existing MPA-0 and OMAT-0 exports. Entries are percent
changes in median wall time from the baseline in the same job. Negative
values mean faster inference. Compare each row independently. The
[previous Symmetrix comparison](cuda-fixed-public.md) motivated the
A100 jump case. These tests compare TurboMACE builds only.

| Trial | GPU, run | MPA-0 jump | OMAT-0 jump | MPA-0 fast | OMAT-0 fast |
|---|---|---:|---:|---:|---:|
| Exit | RTX 3060, rtx-live20 | -1.57% | -1.87% | -0.73% | -0.31% |
| Exit | A100, 65154725 | -1.00% | -0.75% | +0.30% | +0.10% |
| Exit | B200, 1024027 | +14.44% | +13.93% | +15.18% | +14.61% |
| End | RTX 3060, rtx-limit20 | -0.67% | -0.78% | -0.16% | -0.47% |
| End | A100, 65155055 | -1.04% | -0.97% | <0.01% | +0.22% |
| End | B200, 1024036 | -0.79% | +0.61% | +0.51% | +2.61% |
| End | B200, 1024057 | -0.94% | -0.88% | +0.36% | +0.29% |

**Exit inside the loop** (`live20`). The 3060 and A100 jump cases improved,
but all four B200 timings failed the 3% gate. On B200 the MPA-0 jump
forward convolution median rose from 191 to 287 µs. The receiver median
remained 187 µs. Fast motion showed the same pattern. This localises
the cost to the forward path. The measurements do not establish the
compiler or hardware mechanism.

**Precomputed end** (`limit20`). On A100, jump wall times fell from
1,563.8 to 1,547.5 µs and 1,572.5 to 1,557.2 µs. For MPA-0 the forward
median fell from 446 to 431 µs. On fast motion the two wall times
were flat or slightly higher. The [longer A100 run](cuda-spline-tail-long.csv)
showed savings of 7.4 and 7.8 µs on jump but costs of 15.8 and 14.1 µs
under strain. The same loop-bound calculation applies even when the
inactive suffix is short. The extra work includes warp reductions and
reading the last record before starting a row.

The 3060 jump medians also fell with the precomputed end. Including
list setup, both 64-call and 224-call jump means fell on the 3060.
The A100 MPA-0 first 64 calls rose by 0.6 µs per call despite the
steady-state saving. Passing the gate permits small slowdowns. For
the default path the strain penalty and the repeated fast-motion
cost on B200 outweigh the case for shipping this version. A future
trial could reuse the trial count of inactive records in another
consumer, provided it also measures the cost on nearly full rows.

The [trajectory measurements](cuda-spline-tail-controls.csv) include
smooth motion, 512-atom silicon and 216-atom sheared MgO. Some B200
blocks in job 1024036 drifted substantially. For example the MPA-0
sheared candidate went from 492 to 327 µs across five measured blocks.
The 75% median slowdown there disappeared in the reversed run. Job
1024057 ran the same binaries in candidate-first order on another B200.
Both jump medians fell by about 0.9%, while fast medians rose by
0.29–0.36%. The two jobs remain separate.

## Filtering and equivalence

The [activity profile](cuda-native-reprofile.md) found an average of
87,990 live edges among 122,000 on 1,000-atom MgO jump frames. Roughly
28% were inactive. Only 6.3% were inactive with fast motion. The
existing device location pass sorts eligible rows by table index,
placing inactive edges last. Each strided traversal inherits that suffix.
The two trials reuse this pass with no new allocation, host count read,
extra kernel launch or change to neighbour-list validity.

- The first writes a terminal tag of −2 to the ordered inactive entries.
  The forward loop stops on that tag and skips an ordinary −1 as before.
- The second counts inactive entries in the location warp and writes
  `-1 - count` on sorted inactive entries. A tag below −1 on the last
  record shortens the forward loop by that count before traversal.
- Both preserve individual skips for rows over 256 edges or with a
  table key at least 0xffffff. The original locations used by reverse
  passes, full spline fitting and validation, and fp64 geometry are unchanged.

Lean 4.24 checked `live20.lean` and `limit20.lean`. For an arbitrary
update function, the ordered fold is unchanged when it stops at a
terminal with no later live entry, or drops a suffix with no live entry.
The latter proof also checks the decoded index bound. These identities
assume valid tags. They do not verify CUDA sorting, synchronisation
or floating-point code generation. Atomic updates can still differ
between evaluations.

## Accuracy and measurement

Each gate used the [motion fixture](cuda-auto-motion.md#reproduce-the-motion-gate),
seed 13 and a 32-frame cycle. Measure nine 32-call blocks after
64 warm-up calls. Replay `python -m bench.suite compare` on each
base and trial JSON pair with the default 3% threshold. Of 28 rows,
24 passed. The four failures were all in the first B200 trial.
The comparison CSV includes median and median absolute deviation in µs,
atom-steps/s, peak process RSS before validation, Torch allocation peak
and a device-wide snapshot. The suite marked these runs uncontrolled.
A single assigned GPU was checked for compute clients at startup.
CUDA event timings in the trajectory runs use five blocks after two
warm-up blocks. The first 64 and all 224 calls are separate means
including list setup with the model loaded. The first smooth case can
also include JIT setup. The MPA-0 per-op medians use 32 calls under
`TM_PROFILE=1`, which disables graph replay. Only unprofiled timings
determine the gate. The first exit trial on A100 reported slower
profiled forward and receiver passes on jump even though wall time
fell. Both pass timings shifted together during the baseline profile.
Use that run for wall time and avoid attributing its gain to one kernel.

The maximum absolute differences across trial builds are given in
eV/atom for energy, eV/Å for force components and eV/Å³ for stress
components, in that order.

- Gate final frame against CPU exact radial, 1.104e-07, 2.342e-06, 8.005e-09.
- All 32 frames of each control against fresh CUDA searches with
  `skin=0`, 6.746e-08, 1.222e-06, 7.867e-09.
- A100 boundary and long-run checks against fresh CUDA searches
  including the reference build, 1.354e-07, 1.545e-06, 3.039e-08.

These are backend and neighbour-list comparisons. There was no new
independent mace-torch validation.

In A100 job 65155147 both candidates and the baseline passed 32-frame
checks at 256 and 257 entries per receiver on 64-atom MgO. Inactive
self images precede the real neighbours in the input. At 257 the
fallback must skip those holes and reach later live edges. The same job
ran the two trials then the baseline on 1,000-atom jump and strain
trajectories for 576 calls each, using the last 16 blocks of 32 for
timing. Peak sampled device use over a separate cycle was identical
across builds for each case, 858 and 1,204 MiB on jump and 854 and
1,198 MiB on strain for MPA-0 and OMAT-0 respectively. These are
whole-device samples. Neither sampled usage nor the Torch allocator
measures the exact native GPU allocation peak.

## Revisions

Baseline `6fd07c7372abcfb55a12fe40af2fd1e829cfdc1f`, using the
[checked native submission](cuda-fixed-call.md). Rebuild only
`cuda_conv_f32.cu` against the modified `cpp/src/cuda/cuda_conv.cu`
and relink with the same binding and other objects. Model file hashes can differ
between machines. The comparison CSV identifies model, program, fixture, binary and trial source
hashes per row. The isolated CUDA source SHA-256 digests are

- `live20.cu` `e115c03ed5c8ee70f451889841428a93608d36ff97cbf1c509c3bd759b0267be`
- `limit20.cu` `b31047cc0e3cb23913294bf9c8b650c445abd60e9c091c55963237cb5cb9826a`

The project handoff archive `tail20-6fd07c73.tar.gz` contains both trial
sources, proofs, build scripts, measurement harnesses, package snapshots,
profiles, raw timing reports and comparison results.
