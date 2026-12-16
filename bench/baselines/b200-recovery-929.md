# B200 moving-structure regression checks for #929

Baskerville, 16 December 2026. CUDA 13.3, SM100, shared nodes.
Candidate extension d01b84ed. The previous PR head was 328bd2fb. The
earlier f89ff30e baseline predates the small density and fp64 basis changes.

## Warm calls

[Paired measurements](b200-recovery-paired-929.csv) use moving frames
with energies, forces and stress. Each worker loads its own binary. Run
Si 512, BaTiO₃ 20480, Si 64, Si 4096 and Si 32768 in that order on each
model and precision. Short repeats omit Si 64 and Si 4096. Each frame
perturbs the same reference positions by up to 0.003 Å per coordinate.
Prime the model for 420 calls below 1024 atoms or 45 otherwise so that the
short-list transition does not dominate the small cases. Alternate order
over eight rounds, with 30 warm-ups and 96 timed frames through 4096 atoms
or 32 above. Compare medians of round medians. Positive percentages mean
less time. ASE uses a calculator and native uses a resident graph.

| Relative to 328bd2fb | ASE, default | Native, default | ASE, packing on | Native, packing on |
| --- | ---: | ---: | ---: | ---: |
| MP-0 BaTiO₃ 20480 fp32 | 1.74% | 1.68% | 1.43% | 1.51% |
| MP-0 BaTiO₃ 20480 mixed | 1.98% | 2.00% | 2.16% | 2.53% |
| MPA-0 Si 512 mixed | 2.64% | 2.97% | 2.72% | 2.88% |
| MP-0 Si 32768 mixed | 1.34% | 1.42% | 1.65% | 1.72% |
| MPA-0 Si 512 fp32 | −0.06% | 0.04% | −0.35% | −0.37% |

Jobs 1017181 and 1017192 compare the PR head with packing on and off,
respectively. The worst slowdown in the full 60-case packed comparison
was 1.40% on MP-0 Si 64 native fp32. Against f89ff30e with packing on,
the two runs (1017180 and 1017210) put MP-0 BaTiO₃ fp32 near parity
(ASE savings of −0.10% and 0.55%) and improved mixed on both interfaces.
MPA-0 Si 512 mixed saved 1.57–2.57% against f89ff30e.

## Profiles and numerical checks

- MP-0 BaTiO₃ mixed, job 1017191. Copying the grouped harmonic rows
  during spline lookup and limiting register use cut the basis forward
  from 183.3 to 153.1 µs and backward from 346.2 to 309.4 µs. The
  grouped reverse loop uses unsigned indices only on the segmented
  path, which already requires fewer than 2³¹ edges. Table offsets stay wide.
- MP-0 Si 32768 mixed, job 1017186. After a multi-element call the
  previous dispatch used the general basis kernel. Checking the active
  species in the full graph restores the single-element kernel, saving
  17.7 µs forward and 29.4 µs backward. Testing each structure on a
  freshly loaded model missed this effect.
- The small linear product uses 64 rows per block, preserving the K32 sum.
  Eligible ordered mixed forward convolutions reuse fp32 spline rows.
  MPA-0 Si 512 mixed with packing on went from 287.30 to 279.48 µs ASE
  and 253.65 to 246.34 µs native.
- Job 1017220 compared 40 packed ASE evaluations against float64
  mace-torch. Both models ran in fp32 and mixed on two frames apiece at
  Si 512, 513 and 768, BaTiO₃ 2560 and then Si 4096. Maximum differences
  were 1.71×10⁻⁷ eV/atom, 4.15×10⁻⁶ eV/Å and 4.90×10⁻⁸ eV/Å³.
  The comparison allows rounding differences. For the full paired run
  against 328bd2fb, peak force difference was 9.42×10⁻⁷ eV/Å.

## Benchmark suite

[All suite runs](b200-recovery-suite-929.csv) used MPA-0 with packing on
and f89ff30e as the reference. Job 1017183 flagged a 12.90% slowdown on
the fp32 perovskite end-to-end case. Both workers had stalls. Baseline
samples ranged from 6.26 to 17.20 ms and candidate samples from 6.31 to
13.75 ms. Reverse-order job 1017211 passed all eight comparisons with a
0.27% increase on this case. The 11-sample follow-up (1017221) measured a 0.71%
increase. Each sample in that repeat covered 40 calls.

In 1017211 Si 64 fp64 ASE fell from 217.30 to 209.76 µs, increasing
throughput from 294,523 to 305,106 atom-steps/s. Peak worker RSS including
validation was 3.541 GB baseline and 3.539 GB candidate. Peak Torch-tracked
device allocation remained 14.24 MB and excludes native CUDA workspace.
Shared runs do not establish an exclusive-node performance gate.

## Experimental Symmetrix

[Full comparison](b200-recovery-symmetrix-929.csv) from array 1017184
uses Symmetrix 0.3.1 experimental MACEFoundation with matching precision
on the same B200 as each TurboMACE pair. The test covers all six orders
of default, packed and experimental calls. The timings are warm single
calls with the same perturbations, outputs and timed frame counts as
above. They exclude loading and initialisation. All 60 cases were faster with both settings.
Median time savings were 17.00% with defaults and 17.10% with
`TM_PACK_ANGULAR=1`. Both settings reached 50% savings in 12 of 60 cases.
These numbers apply to the experimental path, separate from Symmetrix XL.
