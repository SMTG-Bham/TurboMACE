# CUDA fp32 joint angular receiver

The final convolution of a compatible medium model can combine three
angular gradient terms before multiplying by the sender vector. It also
shares the scalar multiplying two vectors. See the
[Lean checks](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/AngularReceiver.lean) for these identities.
The existing joint kernel already handles large single systems. This
change applies the smaller dense graph rule across CUDA architectures.
The new range requires 2–12 atoms per SM and at least 32 edges per atom
on average, below 2,048 atoms. SM80 keeps its existing range and the
ordered receiver retains priority. The change adds no
kernel, buffer, export flag or change to the interpolation grid.

## Reproduction

Control `78e25e627c122e5ef050f80cea7ecc0411a6c950`, candidate at that
revision with `cpp/src/cuda/cuda_conv.cu` replaced by Git blob
`8d3576ce51a5df759495a8ce0bf8e142799bacbd`. Only the fp32 convolution
translation unit was rebuilt in the staged CUDA builds. The model is
the full r2SCAN export, SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.

| Build | Extension SHA-256 |
|---|---|
| RTX 3060 control, WSL2 CUDA 12.3 | `991a9fea814d72c2bcc248caf5471e1227eb0fe228e4ec7c0043129e6f377e6d` |
| RTX 3060 candidate | `3c2f082054939efeb39f52b04dda699909bea2128a03e4739b13b81d247d9aa3` |
| B200 control, CUDA 13.3 | `6f6681b15cceded7e13bdbcf30600ea6605e4f9bc844434e349f26cc848f71fa` |
| B200 candidate | `e277550ae5b2b63f2a1e4950420d947d3fefb2fdce3739019275ac19d2660c9f` |

Record build provenance and run the [same matrix](../configs/cuda_spline_alignment.json)
for each version, using `candidate.json` for the second output.

```sh
python -m bench.suite run --config bench/configs/cuda_spline_alignment.json --model r2scan.tmace --require-all --output baseline.json
python -m bench.suite compare baseline.json candidate.json
```

The cached graph covers energy, forces and virial, including output
allocation. It excludes neighbour construction and host transfers. H/C/O
occupy rattled diamond sites with about 44 directed edges per atom.
Times are medians of 11 synchronised blocks of 40 calls after 160 warm-ups.
The control ran first on each GPU. Baskerville job 1022460 had no other
GPU compute processes at launch. The 3060 was on a shared desktop.
Memory pairs are control / candidate in MiB. RSS includes validation.
Device usage is a snapshot after timing. PyTorch peaks exclude native
workspace.

| GPU | Precision | Atoms | Control ms | Candidate ms | Change | Control atom-steps/s | Candidate atom-steps/s | Peak RSS | Device | PyTorch peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B200 | fp32 | 64 | 0.1138 | 0.1137 | -0.08% | 562,356 | 562,829 | 1129 / 1126 | 1082 / 1082 | 0.1 / 0.1 |
| B200 | fp32 | 216 | 0.1832 | 0.1832 | -0.03% | 1,178,954 | 1,179,358 | 1127 / 1128 | 1100 / 1100 | 0.32 / 0.32 |
| B200 | fp32 | 512 | 0.2841 | 0.2795 | -1.62% | 1,802,066 | 1,831,727 | 1149 / 1147 | 1122 / 1122 | 0.74 / 0.74 |
| B200 | fp32 | 1728 | 0.6540 | 0.6432 | -1.64% | 2,642,245 | 2,686,382 | 1390 / 1389 | 1236 / 1236 | 2.48 / 2.48 |
| RTX 3060 | fp32 | 64 | 0.5892 | 0.5846 | -0.79% | 108,613 | 109,478 | 4632 / 4630 | 2208 / 2208 | 0.1 / 0.1 |
| RTX 3060 | fp32 | 216 | 1.3915 | 1.3873 | -0.30% | 155,229 | 155,703 | 4629 / 4629 | 2226 / 2226 | 0.32 / 0.32 |
| RTX 3060 | fp32 | 512 | 3.1800 | 3.1620 | -0.56% | 161,008 | 161,922 | 4634 / 4636 | 2248 / 2248 | 0.74 / 0.74 |
| RTX 3060 | fp32 | 1728 | 10.5650 | 10.5582 | -0.06% | 163,559 | 163,665 | 4751 / 4747 | 2362 / 2362 | 2.48 / 2.48 |

## Selection and repeatability

An earlier trial used the same control revision with convolution blob
`b36181f28cb814565129fbbc65f006952c72570b` and no upper bound on
atoms per SM. It increased RTX 3060 wall time by 1.07% at 512 atoms
and 0.93% at 1,728 atoms. Alternating builds confirmed the direction.
The final build keeps the original receiver at both sizes on the 3060.
Both are within the new range on the B200. Both suites ran the two versions against a
single path to the exported file. An earlier 3060 comparison with
different temporary paths produced different case IDs and was discarded.

A separate CUDA event check kept both versions loaded in separate
processes, one executing at a time. For each size we warmed up 44 calls
per process, then alternated order across 14 pairs. Each block had four
untimed calls and 30 timed calls. The table shows median paired changes
in time, dropping the first two pairs. The B200 run was job 1022462.
Small differences on unchanged schedules illustrate measurement noise.

| GPU | 64 | 216 | 512 | 1,000 | 1,728 |
|---|---:|---:|---:|---:|---:|
| B200 | +0.09% | −0.56% | −2.42% | −1.45% | −1.71% |
| RTX 3060 | −0.66% | −1.06% | +0.64% | +0.30% | −0.12% |

At 512 and 1,000 atoms the 3060 still runs the same kernel as the
control, so the paired increases there do not measure the joint kernel.
At 64 atoms the 3060 paired interquartile range spans zero. The clearest
3060 result is at 216 atoms.

With `TM_PROFILE=1`, the combined backward convolutions took 95 → 91 µs
at 512 atoms on the B200. On the 3060 the medians were 589 → 585 µs at
216 atoms and 1,411 → 1,411 µs at 512. These are separate runs of 41
calls per size with the first call excluded.

## Accuracy

The binary Si/O case in
[`test_cuda_sm80_joint.py`](../../tests/backends/cuda/test_cuda_sm80_joint.py)
passed on both GPUs. It moves atoms, changes graph sizes and densities,
checks automatic selection and the explicit override, and requires
bitwise replay in deterministic mode. The B200 ran r2SCAN (job 1022462).
The 3060 ran MPA-0 medium, SHA-256
`786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f`.
Baskerville job 1022464 also passed all 22 cases in
`test_cuda_medium_pair.py` and `test_cuda_conv_recv_paired.py`.

The same fp32 sampled table error warning (2.45e-7 at a 1e-7 fitting
tolerance) appeared on both versions of r2SCAN. The Lean identities
assume exact arithmetic. Numerical comparisons against CPU exact
inference cover rounding and interpolation.

All eight suite cases passed. The maximum absolute errors over both GPUs
were 1.88e-8 eV/atom in energy, 9.69e-7 eV/Å in force and 4.62e-9 eV/Å³
in stress (rounded up). The 3060 improvements are small relative to
run-to-run variation. The B200 showed the most repeatable gains at
512 and 1,728 atoms.
