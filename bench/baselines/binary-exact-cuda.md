# Sharing the first radial projection for two species

18 December 2026. The two-element export keeps the ordinary operations.
In Python CUDA exact fp32 and fp64, each sender contributes to one
64-channel group. The four angular paths read the same 128 radial
values. This removes 384 columns and their derivatives per edge.
The [proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean) covers the message and its
directional derivative in exact arithmetic with a fixed species mask.

## Revisions and reproduction

Control `e8dc4ea893871ab0c8641f518ab9a101459fe6e8`. Candidate Python
sources relative to that revision, identified by Git blob below.

| Path under python/turbomace | Blob |
|---|---|
| model.py | `d7efc192a130dcf5c381a2ddd988005e17acadd7` |
| export/_single_element.py | `5c3ee0992fb351a928a4d6e85789ff85f4e51364` |
| export/__init__.py | `16c4ebdde10fb2d511a89a4c20c5ed40ccc4957d` |
| export/cli.py | `c1d1e28fec6bc67c1c85d9389eeddda638a3e48a` |

The loaders used the same native extension on each GPU. SHA-256 for the
[RTX 3060 build](sm86-short-shell.md), WSL2 CUDA 12.3, was
`c8c7a282c84af1162787eeebedce26397cbc493b6ff78c9c38061235e129c77c`.
For the [B200 build](b200-pair-crossover.md), Baskerville CUDA 13.3,
it was `8296b36d630536646a21824b32d999f96a81a345cfa3d0635b98f300cde68f6b`.
The desktop is shared. Baskerville job 1022258 saw no other compute
processes on the GPU at launch.

The full r2SCAN input was 72,579,312 bytes, SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.
Both loaders used the same 5,315,360-byte H/O file, SHA-256
`338a1a80be4f551dbfdb38594e411f2588a638a9861ebcb84c95df85b785bcb1`.
Create it once with the candidate exporter.

```python
from turbomace import Program
from turbomace.export import restrict_elements
restrict_elements(Program.load("r2scan.tmace"), [8, 1]).save("zho.tmace")
```

Run the first command on each revision, changing the output filename
to `candidate.json` on the second pass.

```sh
python -m bench.suite run --config bench/configs/single_element_exact_cuda.json --model zho.tmace --require-all --output baseline.json
python -m bench.suite compare baseline.json candidate.json
```

## Inference on a cached graph

The bulk fixture samples H and O on a rattled diamond lattice at 5.43 Å
(seed 13, rattle 0.05 Å). These are synthetic workloads. Wall time
includes energy, forces, virial and output allocation on resident inputs.
Neighbour construction and host transfers are excluded. The control ran
first. Each time is the median of nine synchronised blocks of 35 calls
after 100 warm-ups. All 12 comparisons passed the 3% gate.

Memory columns are control / candidate in MiB. RSS is peak process memory
including validation. Device use is a device-wide snapshot after timing.
The PyTorch allocation peak omits native engine allocations.

| GPU | Precision | Atoms | Control ms | Candidate ms | Change | Control atom-steps/s | Candidate atom-steps/s | Peak RSS | Device | PyTorch peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B200 | fp32 | 64 | 0.2465 | 0.2265 | -8.1% | 259,623 | 282,542 | 1044 / 1050 | 764 / 752 | 0.1 / 0.1 |
| B200 | fp32 | 216 | 0.5198 | 0.4609 | -11.3% | 415,548 | 468,613 | 1078 / 1082 | 872 / 864 | 0.32 / 0.32 |
| B200 | fp32 | 512 | 0.9216 | 0.8183 | -11.2% | 555,554 | 625,722 | 1131 / 1138 | 1092 / 1024 | 0.74 / 0.74 |
| B200 | fp64 | 64 | 0.3314 | 0.2986 | -9.9% | 193,121 | 214,325 | 937 / 1011 | 824 / 804 | 0.1 / 0.1 |
| B200 | fp64 | 216 | 0.7180 | 0.6548 | -8.8% | 300,850 | 329,870 | 967 / 970 | 1036 / 976 | 0.32 / 0.32 |
| B200 | fp64 | 512 | 1.3976 | 1.2471 | -10.8% | 366,349 | 410,552 | 1025 / 1027 | 1476 / 1340 | 0.74 / 0.74 |
| RTX 3060 | fp32 | 64 | 1.1460 | 1.0760 | -6.1% | 55,848 | 59,479 | 4388 / 4385 | 1898 / 1886 | 0.1 / 0.1 |
| RTX 3060 | fp32 | 216 | 3.2531 | 3.1256 | -3.9% | 66,398 | 69,108 | 4361 / 4361 | 2006 / 1998 | 0.32 / 0.32 |
| RTX 3060 | fp32 | 512 | 7.3926 | 7.0414 | -4.8% | 69,258 | 72,713 | 4411 / 4413 | 2226 / 2158 | 0.74 / 0.74 |
| RTX 3060 | fp64 | 64 | 14.1989 | 12.9070 | -9.1% | 4,507 | 4,959 | 4384 / 4345 | 1944 / 1924 | 0.1 / 0.1 |
| RTX 3060 | fp64 | 216 | 43.7904 | 39.8137 | -9.1% | 4,933 | 5,425 | 4305 / 4304 | 2156 / 2096 | 0.32 / 0.32 |
| RTX 3060 | fp64 | 512 | 101.6505 | 92.0175 | -9.5% | 5,037 | 5,564 | 4373 / 4368 | 2596 / 2460 | 0.74 / 0.74 |

With `TM_PROFILE=1` on 216 atoms in fp32, the median radial forward
time over 40 calls after the first went from 2.1715 to 2.0240 ms on the
3060 and 0.2545 to 0.2245 ms on the B200. The corresponding device sums
went from 4.1015 to 3.7680 ms and 0.8105 to 0.7295 ms. Profiling adds
overhead. Use the unprofiled wall times above for the gate.

## Correctness and scope

All candidate cases passed against CPU exact inference. Across both
GPUs, the maximum absolute differences in energy per atom, forces and
stress were at most 2.58e-7 eV/atom, 3.17e-6 eV/Å and 1.16e-8 eV/Å³
in fp32 and 1.34e-15, 2.01e-14 and 6.60e-17 in fp64 in the same units.
The four focused CUDA cases also passed on the RTX 3060.

Baskerville job 1022259 passed all 27 focused tests including mace-torch
comparisons, species remapping, CUDA graph replay and fallback checks.
Lean 4.24.0 checked `binary` and `binaryTangent` with only `propext` and
`Quot.sound` reported by `#print axioms`.

B200 job 1022261 also compared the restricted program with its loader
marker removed against the marked program. Place one ASE water molecule
per 3.12 Å periodic cubic cell, oxygen at the origin. Repeat three or
five times along each axis and rotate each molecule about its oxygen
with SciPy random rotations seeded at 13. Alternate the order for ten
blocks of 35 synchronised calls after warm-up. At 81 and 375 atoms,
fp32 wall times went from 0.459 to 0.395 ms and 1.240 to 1.078 ms.
In fp64 they went from 0.584 to 0.532 ms and 1.821 to 1.617 ms.
After four successive 0.001 Å displacements of one oxygen the largest
force differences were 1.65e-6 and 3.45e-15 eV/Å respectively.

These gains apply to exact mode. An exploratory fp32 spline comparison
with the full r2SCAN model at 512 atoms increased time by 13.5% on
the 3060 and 12.5% on the B200 (job 1022257). The loader leaves spline
and mixed precision unchanged. Spline can still be faster than exact.
