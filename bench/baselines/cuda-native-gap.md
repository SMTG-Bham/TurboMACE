# Why small native CUDA calls trail Symmetrix

19 December 2026. At 128 MgO atoms the largest measured cost we can
remove on the RTX 3060 is in TurboMACE's **first convolution**. On
the A100 the host call path matters about as much as that convolution
choice. Neither effect establishes how Symmetrix implements its
kernels. All Symmetrix measurements use the public 0.3.1 evaluator.
Only TurboMACE was profiled.

## Two independent ways to isolate the gap

**Remove host work.** Use MPA-0, 128 atoms and a fixed cell. Replay
the same moving frames through the default one-item sequence API and
a prebound `engine.compute_io` call. Median wall times in µs, first
128-atom case of the [size and density sweep](cuda-gap-why.csv).

| GPU | TurboMACE | Prebound | Symmetrix | Removed | Prebound minus Symmetrix |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | 1215.3 | 1179.1 | 1013.7 | 36.2 | +165.4 |
| A100 | 422.1 | 389.9 | 387.6 | 32.2 | +2.3 |
| B200 | 196.5 | 183.2 | 223.0 | 13.3 | −39.8 |

The prebound control retains coordinate staging, CUDA execution,
synchronisation and writes to pinned output slots. It excludes normal
admission, per-call list checks, pointer discovery, copying results
out of the slots and stress normalisation. Validate the entire cycle
against the same list before timing, then verify the list identity.
This is an estimate of the available saving. A general implementation
still has to check the inputs and return independent results.

At fixed atom count, expanding the cell from 91.9 to 18 neighbours per
atom at the cutoff reduced the RTX prebound deficit from 165.4 to
28.8 µs. It changed the A100 deficit from 2.3 to 3.4 µs. Changing the
Symmetrix skin from its 1 Å default to 0.04 Å made its dense 128-atom
time **lower** on both GPUs in the first run. TurboMACE's 32 frames
already fit one 0.04 Å list. Rebuilding on every frame cannot explain
the deficit here. Symmetrix's internal rebuild count is unknown.

**Change only the existing first-layer dispatch setting.** The fp32
default in [basis_now](../../cpp/src/cuda/cuda_conv.cu) starts the
basis calculation at 200 atoms. The ordinary first layer evaluates
channel weights along edges. The basis path accumulates the smaller
radial representation by receiver and sender species, then uses dense
products to form the output. It can fold the following linear map.
This saves edge work at the cost of extra products and launches.
The output can differ by fp32 rounding.

At 128 atoms on MPA-0, [the threshold experiment](cuda-gap-floor.csv)
recorded the following times. The first two columns count only the
forward and backward **edge kernels** of layer one. The dense products
remain in the complete wall times, which were measured outside profiling.

| GPU | Direct edges µs | Basis edges µs | Default wall µs | Basis wall µs |
|---|---:|---:|---:|---:|
| RTX 3060 | 238.3 | 53.8 | 1225.4 | 1041.9 |
| A100 | 68.5 | 34.6 | 452.3 | 404.9 |
| B200 | 29.9 | 22.7 | 212.0 | 207.5 |

The RTX second convolution's edge kernels took 597.2 and 603.5 µs
respectively. They account for substantial time, but changing the
first layer alone removes most of the gap. The A100 wall difference
is sensitive to clocks. Its second 128-atom run went from 422.4 to
394.2 µs. Compare each pair within its own run. Do not add host and
kernel savings from separate experiments.

The size boundary provides another test. On RTX the default took
1553 µs at 199 atoms and 1311 µs at 200. Keeping the direct path gave
1580 and 1598 µs. Keeping the basis path gave 1302 and 1309 µs.
Both cells were cut from the same 216-atom fixture. Kernel events
confirmed the path switch. In a [separate replay trace](cuda-gap-replay.csv),
all 57 measured 32-step cycles had 32 CUDA graph launches. Graph
recapture on every frame is therefore implausible. The per-op
`TM_PROFILE` mode disables graph replay and was left off.

## Public comparison with the diagnostic override

Median wall µs at 128 atoms. Each TurboMACE column has its own
interleaved Symmetrix control. The first pair uses the default and
the second sets `TM_CONV_BASIS_MIN=1` only for TurboMACE. These are
separate processes with the same data. See [all rows](cuda-gap-parts.csv).

| GPU | Model | TurboMACE | Symmetrix | TurboMACE basis | Symmetrix |
|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 1192.3 | 1025.9 | 1036.3 | 1029.7 |
| RTX 3060 | OMAT-0 | 1195.8 | 1029.8 | 1019.8 | 1018.2 |
| A100 | MPA-0 | 426.3 | 388.8 | 403.1 | 391.4 |
| A100 | OMAT-0 | 421.7 | 380.4 | 388.7 | 380.2 |
| B200 | MPA-0 | 198.0 | 223.9 | 193.2 | 223.2 |
| B200 | OMAT-0 | 195.8 | 224.3 | 193.0 | 224.4 |

The override brings both models within 1% of Symmetrix on the RTX
at 128 atoms. It also puts both ahead at 64 and 192 there. At 128 on
the A100 it leaves an 8.5–11.7 µs deficit. On B200 the defaults are
already faster. A global override is premature. For example, at 128
atoms with a 1.65 lattice scale on B200, MPA-0 took 153.3 µs by
default and 155.5 µs with the override. These measurements cover
two existing exports and a limited range of species and densities.

The A100 MPA-0 host controls at 128 atoms are particularly useful.
Successively bypassing the public wrapper, then list admission and
validation, then record setup, then output collection gives 426.3 →
414.1 → 403.8 → 396.3 → 391.8 µs. The 34.5 µs span is comparable
to the 37.5 µs gap. Adjacent differences are estimates from separate
medians. They include call overhead and noise. No one check accounts
for the entire span.

## Larger moving systems

At 1,000 atoms the first layer already uses the basis. To isolate
padding on A100, use the **same smooth MPA-0 frames** and vary only
the initial TurboMACE search width. The 0.04 Å list with 92,000 edges
took 1531.4 µs. At 0.48 Å, 122,000 edges took 1580.2 µs. The 48.8 µs
increase used most of the 55.3 µs smooth-frame advantage. The independent
Symmetrix control changed by 2.2 µs. B200 showed a similar 34.2 µs
increase while keeping a lead.

On A100 the actual jump and fast trajectories took 1588.8 and
1590.7 µs against 1557.5 and 1560.4 µs. The prebound calls took
1544.7 and 1542.3 µs. The larger stored graph and per-call host
work together explain why a small lead can reverse. This experiment
cannot apportion the remaining change to the internals of Symmetrix.

## Next experiments

1. Test an earlier first-layer basis switch based on graph size,
   density and active species. Include sparse systems, existing
   deterministic coverage and a proper three-GPU timing gate.
2. Reduce repeated dispatch and record setup on valid hits. Preserve
   all-atom displacement, cell, label, buffer and device checks.
   Measure the cost of copying independent outputs separately.
3. At 1,000 atoms evaluate the cost of processing padded edges.
   Tightening the skin without considering expiry can cost more
   in rebuilds than it saves.

## How to interpret and repeat the measurements

These are diagnostics on unchanged revision
`ed7daf7908ea28ccfe68aa91a7dff27fc36a6bf2`. No new dispatch rule or
performance gate is claimed. The GPU-specific binaries, exports and
default comparisons are the ones in [the native recheck](cuda-dense-public.md).
Use native fp32 spline E/F/stress with [the MgO fixture](../cuda_workloads.py).
Times include the position update. Each cycle is 32 frames. Synchronise at
both ends. Every model uses its original export and element set.

| Driver | RTX 3060 WSL | BlueBEAR A100 | Baskerville B200 |
|---|---|---:|---:|
| Size, density, skin and prebound | rtx-why | 65145033 | 1023939 |
| TurboMACE CUDA graph events | rtx-replay | 65145056 | 1023940 |
| First-layer dispatch | rtx-floor | 65145110 | 1023941 |
| Host stages and public override | rtx-parts | 65145196 | 1023942 |

- **why** rotates and reverses four timed arms over 12 cycles up to
  216 atoms and eight above. `tm` and `sx` are public defaults, `raw`
  is the prebound control and `thin` sets the Symmetrix skin to 0.04 Å
  below 1,000 atoms and 0.48 Å at 1,000. Scale multiplies both cell
  and base positions before motion. Check frames 0, 15 and 31 against
  TurboMACE with `skin=0`. Hash the int32 labels, positions and cells.
- **replay** warms 12 cycles, times six unprofiled cycles and collects
  CUDA activities on a separate cycle via torch.profiler. Event sums
  are diagnostic, with no hardware counters. The kernel sum includes
  copies and is not wall time.
- **floor** runs three fresh processes with the minimum unset, 1 or
  2,048. For each case warm 32 cycles, time 15 and then profile selected
  MPA-0 cases. The second dense 128-atom measurement follows the
  density controls. CSV errors compare the final frame of each variant
  against the corresponding default. The largest energy, force and
  stress differences were 1.47e-7 eV/atom, 2.10e-6 eV/Å and
  2.20e-8 eV/Å³. This checks sensitivity to the setting, not independent
  model accuracy. Fitting and validation were unchanged.
- **parts** warms both public calls for 12 cycles at small sizes and
  four at 1,000 atoms. Rotate the order and reverse successive cycles
  for 12 measurements. Besides the public calls and `raw`, `auto`
  starts at the automatic list evaluator, `prepared` submits the
  checked topology and `collect` adds output copies and stress conversion
  to the prebound call. The actual list width is `tm_skin`. A requested
  initial width of 0.8 Å can shrink to 0.48 Å during warm-up.
- CSV timings are per-call medians, with median absolute deviation and
  atom-steps/s for the main timings. RSS is the process high-water mark
  including previous cases and both packages when present. It is not
  a peak native GPU allocation. Errors in the public comparisons are
  relative to fresh TurboMACE evaluations, in eV/atom, eV/Å and eV/Å³.
  The prebound call and forced minimum are experiments, not new defaults.
