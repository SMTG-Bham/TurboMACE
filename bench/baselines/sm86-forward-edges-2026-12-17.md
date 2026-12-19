# SM86 forward convolution with two receivers per warp

On eligible large fp32 graphs, eight receivers share a 128-thread
block. The two halves of each warp work independently. Each half loads
up to 16 consecutive records from the forward permutation and broadcasts
the sender, edge id, spline interval and local coordinate among its
16 channels. The other half can have a different number of edges or
return early in a partial tile. The contraction visits edges in the
same order and still evaluates the polynomial separately for each edge.

## Builds

17 December 2026, GeForce RTX 3060 12 GiB under WSL2. Compare
`d2e1a7430c03ae112dbcacf5e7299da69a235f11` against
`8744c772e9d61739f1e32ca58c1e6ce47c38232e`. These are isolated
[convolution rebuilds](sm86-silicon-receiver-2026-12-17.md) in the
same WSL tree with CUDA 12.3, GCC 11 and the same local nvcc
loop-brace workaround. Workers checked the extension hashes. The
desktop was shared. An idle-machine run is still needed for qualification.

| Build | cuda_conv.cu SHA-256 | Extension SHA-256 |
|---|---|---|
| Previous | `a93635e640f4c5f74a47deaa74adb04fa4f78ed0c04434bf14b7e3521f4e1a4b` | `11caf30d346b55c3aa06f64191f1649a714c60af46ca8fc0d9de54d81e704acd` |
| Candidate | `ed58618c18c92039f04b93826863ff9a3cb95dc90aa516d2459cefbc8d703b7a` | `cc83af73ecb36bdf1d5111dd43a43da4ed051d6a78788f29c2c745eea430b3ca` |
| Group width screen | `a105efce3b80b0dff29627b4a14c5dab3812a98acd258908322598b83137d314` | `d935bb7508759af83ff19c7cb8706186b0234b5187e358eeda965e94ace302fd` |

## Choosing a group size

Screening used a local variant of the previous build with runtime
launch and code generation overrides. Graph replay was off. The
following quenched silicon runs used 2,048 receivers per tile and a
launch bound of three 128-thread blocks per SM. Two exploratory runs
overlapped and were discarded. The 16-lane broadcast numbers below
come from the separate repeat.

| Channels per receiver group | Edge loads | Forward ms | Step ms |
|---:|---|---:|---:|
| 32 | Cooperative | 18.392 | 56.046 |
| 16 | Cooperative | 16.037 | 54.662 |
| 8 | Cooperative | 21.914 | 59.116 |
| 16 | Direct lookahead | 17.190 | 56.298 |

The 16-channel broadcast variant was fastest in this comparison.
The direct lookahead also used vector harmonic loads, so its difference
does not isolate the cost of shuffles. The candidate retains the 32-channel
fallback if the specialised kernel spills or cannot be loaded.

## Thermal ASE steps

Use the [same saved trajectories](sm86-thermal-2026-12-17.md) of
13,824-atom silicon with MPA-0 medium and 10,985-atom SrTiO₃ with
OMAt-0 medium. The quenched fixture replicates a small disordered cell.
Use the same ASE calculator settings for both runs with automatic
splines, energy, forces, stress and neighbour maintenance included.
Each build ran in a fresh process in table order. Time 32 consecutive
steps after 30 warm-ups and report median wall time. The forward column
gives mean JIT forward kernel time from a separate six-step profile.
Host RSS is the process lifetime peak through each case including
profiling and previous cases. Rates are atom-steps per second.

| Case | Wall ms before → after | Time saved | Rate before → after | Forward ms before → after | RSS MiB before → after |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 57.885 → 54.072 | 6.6% | 238,820 → 255,659 | 20.117 → 15.741 | 1116 → 1178 |
| Crystalline Si | 47.162 → 45.694 | 3.1% | 293,120 → 302,537 | 13.260 → 11.661 | 1137 → 1199 |
| SrTiO₃ 300 K | 61.014 → 58.329 | 4.4% | 180,041 → 188,328 | 18.541 → 15.963 | 1366 → 1428 |
| SrTiO₃ 1,200 K | 72.220 → 66.667 | 7.7% | 152,106 → 164,775 | 27.976 → 19.859 | 1366 → 1428 |

On timed frames 1, 16 and 32, energies matched exactly. The largest
absolute force and stress differences were below 9.55e-7 eV/Å and
3.67e-10 eV/Å³. The existing OMAt-0 stored-table warning remained
at 1.37e-7 against a 1e-7 target. This checks consistency with the
previous implementation.

The focused CUDA and HIP transpilation tests passed 25 cases with seven
deselected. The SM86 replay test includes neighbours in the same spline
interval, rows of 15, 16, 17, 31, 32 and 33 edges, skin edges, an isolated
atom, an odd final receiver and the list-order fallback. It compares
total and per-atom energies exactly with the original linear schedule.

## Small-displacement controls

The previous medians are the first candidate readings from the
[silicon receiver screen](sm86-silicon-receiver-2026-12-17.md).
Repeat its moving ASE sequence in the same order, with the same
seed-zero displacements and 30 warm-ups plus 32 timed steps per cell.
These older medians provide context for the sizes. The paired regression
checks below use fresh runs of both builds.

| Material | Atoms | Previous ms | Candidate ms | Candidate atom-steps/s | Candidate peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| SrTiO₃ | 10,985 | 53.694 | 49.162 | 223,445 | 1,210 |
| Si | 13,824 | 46.921 | 43.204 | 319,970 | 1,246 |
| SrTiO₃ | 40,000 | 196.595 | 183.073 | 218,492 | 1,434 |
| Si | 64,000 | 215.649 | 202.376 | 316,243 | 1,441 |

## Paired resident checks

All four cases passed `python -m bench.suite compare` with the 3%
threshold. Use the [thermal fixture hook](sm86-thermal-2026-12-17.md)
on frame 31 with the 6.5 Å list including skin, cached graph and
resident CUDA inputs. Each case used a fresh child per build with one
CPU thread. Alternate build order, warm up 32 times, then collect
three samples of 30 calls. RSS includes the worker lifetime. Torch
peak allocation excludes native allocations. No GPU memory peak
is inferred from host RSS or the allocator measurement.

| Case | Edges | Step ms before → after | Atom-steps/s before → after | Peak RSS MiB before → after | Peak Torch MiB before → after |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 782,748 | 58.530 → 55.667 | 236,185 → 248,336 | 4,207 → 4,207 | 25.03 → 25.03 |
| Crystalline Si | 661,624 | 47.698 → 45.735 | 289,821 → 302,262 | 4,196 → 4,191 | 22.1 → 22.1 |
| SrTiO₃ 300 K | 1,086,752 | 61.382 → 58.724 | 178,963 → 187,060 | 4,375 → 4,377 | 34.01 → 34.01 |
| SrTiO₃ 1,200 K | 1,073,284 | 74.177 → 66.405 | 148,091 → 165,424 | 4,377 → 4,377 | 33.6 → 33.6 |

The moving ASE process peaked about 62 MiB higher for the candidate.
The isolated resident worker differences were at most 5 MiB. The
profiled ASE runs and isolated resident runs cover different allocations
and lifetimes. The cause of that difference was not isolated.

## Schedule overrides

Use a fresh process for each quenched silicon run with the same spline
settings. Forcing `TM_FWD_CPT=1` selects the linear grid and disables
row reuse too. The direct previous-build comparison above isolates the
new forward change.

| Setting | Step ms | Forward ms | Receiver ms |
|---|---:|---:|---:|
| Automatic | 54.072 | 15.74 | 22.30 |
| `TM_FWD_CPT=1` | 71.553 | 33.76 | 22.07 |
| `TM_RECV_STAGE=32` | 76.178 | 15.96 | 44.51 |
| Both overrides | 92.936 | 34.45 | 44.03 |

## FP32 instruction counts

Repeat the [CUPTI procedure](sm86-receiver-reuse-2026-12-17.md) on the
first timed frame of each case in a separate process with CUDA graphs
off. Each FFMA contributes two operations and each FADD or FMUL one.
No records were dropped. The candidate counts matched the previous
silicon and SrTiO₃ thermal captures. Estimated rates use the candidate's
uninstrumented median ASE step time and the nominal RTX 3060 peak at
1,777 MHz. Clocks can vary and the ratio excludes work such as integer
indexing and atomic updates.

| Case | GFLOP/step | TFLOP/s | % of nominal 12.738 TFLOP/s |
|---|---:|---:|---:|
| SrTiO₃ 300 K | 151.050 | 2.590 | 20.3 |
| SrTiO₃ 1,200 K | 151.937 | 2.279 | 17.9 |
| Crystalline Si | 124.928 | 2.734 | 21.5 |
| Quenched Si | 127.049 | 2.350 | 18.4 |
| SrTiO₃ 40,000 atoms, small displacements | 548.391 | 2.995 | 23.5 |
| Si 64,000 atoms, small displacements | 595.655 | 2.943 | 23.1 |
