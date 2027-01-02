# CUDA convolution experiments, 18 December 2026

The production kernels stay unchanged. Across the three devices, none of
the changes consistently reduced wall time for the existing medium exports.
The [per-case CSV](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-convolution-trials.csv) includes controls, round
medians, throughput, process RSS and sampled differences. The
[Lean proofs](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Convolution.lean) cover the mathematical
identities and the assumptions on lookup and projection order.

## Results

Median percentage of **ASE wall time saved** across the cases in each
trial. Negative values mean a slowdown. Each case compares the median of
three round medians against the control in the same process. The control
used the same binary with the experimental code paths disabled.

| Trial | Variant | RTX 3060 | A100 | B200 |
|---|---|---:|---:|---:|
| 5 | Recover the cubic contraction from the angular derivative | −0.34% | +0.17% | +0.53% |
| 5 | Share Horner steps in the radial basis backward pass | −0.27% | +0.16% | −0.19% |
| 5 | Share Horner steps in the angular receiver | −0.42% | already used | −1.43% |
| 6 | Reconstruct the final diagonal entries from zero trace | −0.04% | +0.04% | +0.12% |
| 6 | Reuse interval, coordinate and inverse spacing in the basis backward pass | −0.18% | −0.07% | −0.05% |
| 6 | Fuse basis accumulation and the following linear projection | +0.17% | −1.37% | −3.21% |
| 7 | Repeat the cubic contraction with larger systems included | +0.17% | +0.01% | +1.14% |

The cubic result on B200 warrants further investigation. At 1,080
SrTiO₃ atoms on A100, the direct and factored calls in trial 7 both took
about 1.54 ms. Changes smaller than the round-to-round variation give
little evidence of an improvement. The 3060 ordered receiver takes
precedence on some inputs. Those calls serve as controls. The CSV
measures the whole application with each variant enabled, so a row
can include an existing fallback.

## Why the fused kernel lost time

The first convolution already folds its linear weights into the radial
basis projection. Trial 6 kept the intermediate 16-harmonic, 64-channel
basis tile in shared memory and applied the element-specific weights
in the same launch. It used four receivers per block for Si and one for
SrTiO₃. The fused work is charged to the linear operation. Trial 5's
initial implementation required element-independent weights and fell
back on both models. Its fusion rows are excluded.

Separate `TM_PROFILE=1` runs with 1,080 SrTiO₃ atoms gave these medians
in µs over the last 31 calls. Both columns aggregate operations of that
type. The sums describe the shift in device work. The profiler adds
synchronization, so the unprofiled wall times determine the outcome.

| GPU | Forward conv before → after | Forward elem_linear before → after | Combined change | ASE time saved |
|---|---:|---:|---:|---:|
| RTX 3060 | 1,126 → 1,012 | 151 → 572 | +307 µs | −6.32% |
| A100 | 414 → 371 | 104 → 169 | +22 µs | −0.81% |
| B200 | 177 → 153 | 48 → 99 | +27 µs | −4.53% |

## Scope and checks

TurboMACE used fp32 cubic splines and a fixed 0.1 Å ASE skin to
isolate CUDA changes from the automatic list transition. Each call
requested energy, forces and stress. The workloads were cubic diamond
Si at 5.43 Å with MPA-0 and cubic SrTiO₃ at 3.905 Å with OMAt-0.
After a 0.03 Å ASE rattle with seed 0, 62 frames add independent
uniform offsets within ±0.003 Å per component from NumPy seed 0.
Each calculator warmed for 40 calls. Each round used six more warm-ups
and timed 62 calls per variant. Variant order reversed on round two.
The same loaded calculators were reused within a case.

Against the fp32 control on warm-up calls 2, 31 and 40, the largest
reported differences were 1.879e-8 eV/atom, 1.030e-6 eV/Å in forces
and 3.222e-9 eV/Å³ in stress. OMAt-0 retained the stored fp32 spline
coefficient warning. These checks compare the experimental paths
against the current implementation. They do not establish accuracy
against a fresh mace-torch oracle. Process peak RSS includes all
calculators in the process. Native GPU allocation peaks were not
measured. These shared-host screens did not advance to the isolated
`bench.suite compare` release gate.

## Provenance

The checkout was `d7a514f9b1879e5328bfd05b287d90f5ca8a81b4`. The trials
used the staged `e46b15728cc56a95eee1c785d7f0753a21df9740` CUDA builds
with the fp32 convolution unit rebuilt from the experimental sources.
The intervening change only affects automatic skin selection. The
explicit skin bypasses that change. The identifiers below are Git blob
hashes of the experimental source and driver files in the local build
directory. No experimental switches are exposed in the engine.

| Trial | Convolution source | Driver | BlueBEAR job | Baskerville job |
|---|---|---|---:|---:|
| 5 | `7905d3aa73c0d8bc8cd918fc0f48f0153b3263f0` | `3367985e9b710701e8ff44f737a50b7b80c17ceb` | 65089660 | 1022685 |
| 6 | `b97dad78458139dea6cc115d46b50036455e9375` | `5e222281577d6de3cf200d0c999768f4c7582af0` | 65090010 | 1022691 |
| 7 | Same binary as 5 | `1415b57157847ae1f457f2bc0ba4d309c89c2c45` | 65090120 | 1022692 |
