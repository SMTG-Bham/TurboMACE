# Public CUDA wall time after native submission

Repeat the [native comparison](cuda-native-reprofile.md) for the two
cases that accounted for all four lower TurboMACE medians. The
[measurements](cuda-fixed-public.csv) use the same model files and
frame hashes as that experiment. Ratios divide Symmetrix 0.3.1 time
by TurboMACE time. Above one favours TurboMACE.

| GPU, job | Model | Case | TurboMACE µs | Symmetrix µs | Ratio | TurboMACE wins |
|---|---|---|---:|---:|---:|---:|
| RTX 3060, rtx-versus19 | MPA-0 | 128 smooth | 1019.3 | 1035.0 | 1.015× | 24/30 |
| RTX 3060, rtx-versus19 | MPA-0 | 1000 jump | 8815.3 | 9963.4 | 1.130× | 18/18 |
| RTX 3060, rtx-versus19 | OMAT-0 | 128 smooth | 966.9 | 1013.2 | 1.048× | 30/30 |
| RTX 3060, rtx-versus19 | OMAT-0 | 1000 jump | 8177.7 | 10029.2 | 1.226× | 18/18 |
| A100, 65150297 | MPA-0 | 128 smooth | 365.6 | 382.1 | 1.045× | 30/30 |
| A100, 65150297 | MPA-0 | 1000 jump | 1570.4 | 1541.0 | 0.981× | 0/18 |
| A100, 65150297 | OMAT-0 | 128 smooth | 365.6 | 381.9 | 1.045× | 30/30 |
| A100, 65150297 | OMAT-0 | 1000 jump | 1556.2 | 1540.3 | 0.990× | 0/18 |
| B200, 1024007 | MPA-0 | 128 smooth | 184.8 | 223.6 | 1.210× | 30/30 |
| B200, 1024007 | MPA-0 | 1000 jump | 674.4 | 693.9 | 1.029× | 18/18 |
| B200, 1024007 | OMAT-0 | 128 smooth | 183.6 | 223.5 | 1.217× | 30/30 |
| B200, 1024007 | OMAT-0 | 1000 jump | 661.5 | 694.9 | 1.050× | 18/18 |

TurboMACE had the lower median in ten of the twelve repeats. The
two previous losses at 128 atoms changed to leads. RTX MPA-0 is
still close. TurboMACE won 24 of 30 blocks and its absolute median
was similar to the earlier job. On A100, OMAT-0 won 30 of 30 at
128 atoms. Both A100 jump cases still trailed in every block, by
29.4 and 15.9 µs at the medians. The 1,000-atom lists retained
122,000 entries. The [axis filter](cuda-axis-trial.md) and
[smaller convolution splits](cuda-small-splits.md) were rejected.

The other 18 cases from the prior profile were not repeated in this
comparison. Do not count those historical results as new measurements.

## Scope

The [checked submission trial](cuda-fixed-call.md) is the only runtime
change, committed as `2d03a3ca91ef36b62efedcb0cb293dfb74c22f52`
relative to `babc792609b31b3aa9eec86b7ccd05aa390ea210`. The staged
binding and Python file hashes in that report identify these builds.
Compare the same public methods on the same GPU with host results,
the same 32 MgO frames, fp32 models, default neighbour policies,
forces and stress. The new repeat omits the unsafe prebound diagnostic.
After 40 warm-up cycles at 128 atoms or six at 1,000, check the list,
warm each method once more and alternate method order for 30 or 18
timed blocks respectively. Each block covers all 32 frames, including
the position updates. Synchronise before and after. Use the separate
paired TurboMACE gate for the effect of the code change. Differences
in absolute time between jobs can include timing variation.

The CSV includes absolute differences across all 32 frames against
a fresh CUDA `skin=0` calculation. TurboMACE maxima were below
8.07e-8 eV/atom, 1.23e-6 eV/Å and 1.08e-8 eV/Å³. Symmetrix maxima
were below 3.13e-7 eV/atom, 3.66e-6 eV/Å and 4.64e-8 eV/Å³. Peak RSS is the shared process
high-water mark before parity checks. It cannot distinguish memory
use by method. No GPU peak was collected here.

## Precision control

The evaluator takes positions, numbers, cell and periodicity. There
is no velocity argument. As a separate public check with the two
medium models on the RTX 3060, shift the smooth 128-atom structure by
256 Å, round coordinates to float32 and promote to float64. Move
the largest x coordinate by 0.4 of its float32 spacing. The arrays
round to identical float32 values. A 1.220703125e-5 Å displacement
changed the forces by up to 1.39e-4 and 1.48e-4 eV/Å, respectively.
Repeat differences stayed below 4e-7 eV/Å. Returned energy, forces
and virial were float64. This tests sensitivity to the input detail
and does not determine the precision of every operation. No third-party
implementation details are needed to reproduce this check.
