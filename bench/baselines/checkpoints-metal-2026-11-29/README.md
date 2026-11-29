# MH-1, OMOL-0 and OFF23 on the CPU engine and Metal (M1 Max, 29 November 2026, #486)

Apple M1 Max (10 CPU cores, 32-core GPU, 32 GB), macOS 27.2, PyTorch 2.14.1, mace-torch 0.3.16, e3nn 0.4.4. Branch
`metal-qualification-checkpoints-486` (main `c93e334b` plus the 1024-channel Metal fix and the fp32 scan bound of
this PR). The checkpoints come from the ACEsuit releases:

| tag | checkpoint | SHA-256 prefix | architecture |
|---|---|---|---|
| `mh1-<head>` | MACE-MH-1, `macemh1model` | `a522eb7f59c7` | 6 heads, 512x0e+512x1o, 2 `RealAgnosticResidualNonLinearInteractionBlock`, ZBL pair repulsion |
| `omol0-xl` | MACE-OMOL-0 extra-large, `MACE-omol-0-extra-large-1024.model` | `9b64b4fd5153` | joint embedding of `total_charge` / `total_spin`, 1024x0e+1024x1o+1024x2e, 3 NonLinear blocks, `NonLinearBiasReadoutBlock` |
| `off23-small` | MACE-OFF23 small, `MACE-OFF23_small.model` | `165cce4cfec5` | 96x0e, residual blocks |

The OFF23 small file here is a different download from the one in the CUDA row on #486 (`73fe8a8eeb30`). Its CPU fp64
errors on the qualification cell are the same (1.11e-9 eV/atom, 7.85e-7 eV/Å), so the weights match.

## Qualification set (`qual-*-results.*`)

`TM_QUAL_CHECKPOINT=<file> [TM_QUAL_HEAD=<head>] pytest -m "slow or not slow" tests/qualification/test_q1_parity.py
-k foundation`. Each run gives 8 passed and 4 skipped (the CUDA rows): OFF23 small, each of MH-1's six heads, and
OMOL-0 XL. `qual-synthetic-results.*` is `pytest -m "slow or not slow" tests/qualification` without a checkpoint:
148 passed, 48 skipped, 1 failed. The failure, `test_torchsim_skin.py::...[npt-cpu]`, comes from the installed
torch-sim version and also fails on main.

Metal fp32 against mace-torch fp64 on the rattled 64-atom diamond cell:

| model | energy (eV/atom) | forces (eV/Å) | stress (eV/Å³) | smallest margin |
|---|---|---|---|---|
| MH-1, worst of 6 heads | 5.3e-7 | 1.3e-6 | 2.2e-8 | 266x |
| OMOL-0 XL | 3.0e-7 | 4.2e-6 | 2.5e-7 | 80x |
| OFF23 small (carbon) | 1.4e-7 | 2.8e-6 | 1.2e-7 | 88x |

The CPU fp64 spline errors are at most 1.7e-10 eV/atom and 1.6e-7 eV/Å for MH-1, and 3.6e-11 and 1.4e-7 for OMOL. The
cutoff scans (dimer and crowded) pass on CPU exact, CPU spline and Metal.

**fp32 scan bound.** MH-1's omol head and OMOL-0 put the Si dimer at -7873 eV/atom. At that energy the CPU engine in
fp32 already misses the scans by up to 7.3e-6 eV/atom and 2.1e-4 eV/Å (the crowded scan at r = 1.5 Å). Metal misses
by 1.1-1.3x as much: OMOL dimer 8.25e-6 against a CPU fp32 error of 6.94e-6, and MH-1/omol 5.59e-6 against 4.62e-6.
The fixed Metal bounds (5e-6 eV/atom, 5e-5 eV/Å) sat below that floor. An fp32 scan now has to stay within the larger
of its fixed bound and 3x the CPU engine's own fp32 error on the same structures; the tables record that floor as
`cpu spline fp32 ... (floor)`, which is itself checked against the fp32 contract scaled as in the 64-atom test. Every other checkpoint stays within the fixed bounds.

## Accuracy beyond the qualification cell (`accuracy-*.json`, `accuracy.py`)

Every engine runs on mace-torch's own neighbour graph. The table gives the largest error over MH-1's six heads, in
eV/atom / eV/Å:

| structure | model | CPU fp64 | CPU fp32 | Metal fp32 |
|---|---|---|---|---|
| diamond, 64 atoms | MH-1 | 1.7e-10 / 1.6e-7 | 4.7e-7 / 1.3e-6 | 5.3e-7 / 1.3e-6 |
| ethanol | MH-1 | 1.1e-10 / 3.8e-7 | 3.3e-7 / 2.2e-6 | 6.1e-7 / 8.4e-6 |
| water, 96 atoms | MH-1 | 1.3e-10 / 6.3e-7 | 9.6e-8 / 2.5e-6 | 5.3e-7 / 7.2e-6 |
| diamond, 64 atoms | OMOL-0 XL | 3.6e-11 / 1.4e-7 | 1.5e-7 / 5.3e-6 | 3.0e-7 / 4.2e-6 |
| ethanol, neutral singlet | OMOL-0 XL | 1e-13 / 3e-15 (exact radial) | 1.0e-7 / 3.9e-7 | 1.6e-8 / 2.6e-6 |
| ethanol cation, doublet | OMOL-0 XL | 0 / 1e-14 (exact radial) | 2.0e-8 / 3.7e-6 | 1.7e-7 / 5.8e-6 |
| water, 96 atoms | OMOL-0 XL | 0 / 1e-14 (exact radial) | 2.6e-10 / 1.1e-6 | 7.9e-8 / 2.0e-6 |
| ethanol / water | OFF23 small | 1e-11 / 3.2e-7 | 2.0e-7 / 9.7e-7 | 1.7e-7 / 1.0e-6 |

- **The OMOL embedding is live.** With `total_charge=1, total_spin=2` in `atoms.info`, the ethanol cation sits 5.06 eV
  above the neutral molecule, and both engines follow mace-torch.
- **On molecules, Metal's forces are 2-8e-6 eV/Å against CPU fp32's 0.4-3.7e-6 for MH-1 and OMOL-0.** This is
  still 25x inside the fp32 contract (2e-4). OFF23 shows no gap (3.9e-7 and 3.8e-7 on ethanol). The cause is not
  established. One candidate for MH-1 is its ZBL repulsion: the CPU engine evaluates ZBL in fp64 even at fp32
  precision (`cpu/ops_basic.cpp` `ZblOp`), while Metal evaluates it in fp32 (`k_zbl`). That cannot explain OMOL-0,
  which has no ZBL and runs the exact radial MLP on these molecules. It is listed as a follow-up.
- **OMOL-0 on H/C/O falls back to the exact radial MLP.** Its radial network is 1024 channels wide, so with three
  elements the spline tables would need 5.1 GB on the CPU (fp64) and 6.9 GB on Metal (fp32). The default budgets are
  4 GiB and 512 MiB, so both engines use the exact radial MLP there; hence the 1e-14 CPU fp64 rows. Silicon alone fits
  and uses splines. See the speed section for what raising the budget gives.

## Speed (`speed-*.json`, `speed-*.log`, `speed.py`, `omol_budget.py`)

The protocol: one structure per call, energy + forces + stress, a new 0.002 Å displacement every step, so the
neighbour list is rebuilt each call. The figure is the median of 10 calls (mace-torch: 3) after 3 warm-up calls, the
minimum over two alternated rounds. Units are atom-steps/s. Metal calls ran while holding the shared GPU timing
lock.

**The CPU columns are not representative; `checkpoints-cpu-2026-11-29` has the CPU speed on a near-quiet machine.** Three other work streams, LAMMPS runs and builds kept the load average at
80-100 on 10 cores. For comparison, TurboMACE CPU fp64 gave 7,269 atom-steps/s on MP-0 medium at 64 atoms on a quiet
machine (`m1max-2026-11-17`). The Metal columns are less affected, but the host side of each call (neighbour list,
graph upload) ran on the same loaded CPU.

MH-1, `omat_pbe` head, rattled Si diamond:

| atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 | TurboMACE CPU fp32 | TurboMACE Metal fp32 |
|---|---|---|---|---|
| 64 | 32 | 383 | 639 | 9,987 |
| 216 | 44 | 947 | 1,137 | 14,660 |
| 512 | - | 1,461 | 2,374 | 18,711 |

OMOL-0 XL:

| system | atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 | TurboMACE CPU fp32 | TurboMACE Metal fp32 |
|---|---|---|---|---|---|
| Si diamond (splines) | 64 | 18 | 137 | 231 | 2,646 |
| Si diamond (splines) | 216 | - | 223 | 433 | 2,876 |
| water box (exact radial, default budget) | 81 | 12 | 139 | 216 | 582 |
| water box (exact radial, default budget) | 192 | - | 190 | 385 | 639 |
| water box, Metal budget raised to 8 GiB (splines) | 81 | | | | 1,786 |

`omol_budget.py` measures the last row: 81-atom water on Metal takes 139.7 ms per call with the default 512 MiB
budget (exact radial) and 45.4 ms with `spline_mem_budget=8 << 30` (6.9 GB of spline tables), 3.1x faster. Its error
against CPU fp64 also drops, from 9.4e-8 eV/atom and 1.9e-6 eV/Å to 2.1e-8 and 6.8e-7. This was measured at the
same high CPU load, with the GPU lock held. The process peaked at 11 GB.
Peak RSS was 11-12 GB in the OMOL speed runs (mace-torch included) and 10.3 GB in the OMOL qualification run. Export
peaked at 10.9 GB.

## Bug fixed on the way: 1024-channel convolutions on Metal

OMOL-0 XL did not load on Metal: `conv: the receiver kernel exceeds the threadgroup memory`. Its first interaction has
1024 channels; the later convolutions see 128 after the NonLinear block's down-projection. Two limits got in the way:

1. The convolution's prepare step rejected the layer for the generic receiver kernel's threadgroup columns (17 x 1088
   floats, 74 KB against 32 KB), although the model-specialised kernels, which reduce in registers, were about to
   replace the generic ones.
2. The specialised receiver then asked for 1024 threads per threadgroup, and its pipeline admits 640 on this GPU.

Now the generic kernels' memory is checked only when those kernels will run, and the error names the cause. The
specialised receiver runs over channel slices no wider than the pipeline limit, as ordered dispatches that each add
their share of dE/dY and dE/dr. Models whose channels fit still run one dispatch. The symmetric contraction's
specialised kernels already dispatch 32-channel slabs, and no other kernel hit a limit. The tests are in
`tests/backends/metal/test_metal.py`: a synthetic 1024-channel layer against mace-torch (it hits both limits), its
`TM_JIT=0` error, and a forced slicing against the single dispatch.

## What this covers on #486

- **Real multihead model (MH-1):** Metal accuracy and qualification on all six heads, plus Metal and CPU speed.
- **Real embedding-spec model (OMOL-0 XL):** CPU and Metal accuracy, including a charged doublet, qualification, and
  speed.
- **NonLinear blocks:** both MH-1 and OMOL-0 are built from `RealAgnosticResidualNonLinearInteractionBlock`.
- **Qualification set on Metal:** MP-0 small and medium, MPA-0 medium and OMAT-0 medium (`qualification-metal-2026-11-28`),
  plus MH-1, OMOL-0 XL and OFF23 small here.
- **Still open:**
  - CUDA: OMOL-0 accuracy and qualification rows, and speed for these checkpoints. MH-1 and OFF23 small on CUDA
    are in the 28 November A100 comment.
  - CPU speed on a quiet machine: since measured in `checkpoints-cpu-2026-11-29`.
- **Follow-ups found here:**
  - Metal's fp32 spline tables for OMOL-0 (6.9 GB) are larger than the CPU's fp64 tables (5.1 GB).
  - The default Metal spline budget (512 MiB) sends OMOL-0 to the exact radial MLP on molecules.
  - Metal's molecular forces on MH-1 and OMOL-0 sit 2-8x above CPU fp32's (see the accuracy section).
