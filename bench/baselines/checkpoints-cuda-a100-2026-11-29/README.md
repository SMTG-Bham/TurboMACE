# CUDA speed of MACE-MH-1 and MACE-OFF23 small, A100-PCIE-40GB, 29 November 2026 (#486)

The CUDA counterpart of `bench/baselines/checkpoints-metal-2026-11-29/` (speed section). It uses the same script,
`../checkpoints-metal-2026-11-29/speed.py`, unchanged, with `--tools turbomace:cuda:fp64,turbomace:cuda:fp32,
turbomace:cpu:fp64,turbomace:cpu:fp32` (`run.sh`).
- **Protocol:** one structure per call, energy + forces + stress, a new 0.002 Å displacement every call (so the
  neighbour list is rebuilt), the median of 10 calls after 3 warm-up calls, and the minimum over two alternated rounds.
- **Units:** atom-steps/s.

ASU Phoenix node pcg053, at `ls_dev` 04d98efb (main d37dc290 merged):
- **GPU:** one A100-PCIE-40GB, used by this job alone. CUDA 12.6 build for sm_80, torch 2.8.0+cu126.
- **CPU:** Intel Xeon Gold 6230R (Cascade Lake, AVX-512), 8 cores of the job, `OMP_NUM_THREADS=8`, default ISA module.
- **Load:** the node ran one other 8-core job, and the 1-minute load during the runs was 11-12 (this process
  included). The CPU columns are indicative only; they are not the "quiet machine" CPU row #486 asks for.

MH-1 (`macemh1model`, sha256 `a522eb7f59c7`), `omat_pbe` head, rattled Si diamond (`speed-mh1-omat_pbe.*`):

| atoms | CUDA fp64 | CUDA fp32 | CPU fp64 | CPU fp32 | Metal fp32 (M1 Max, osoulas) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16,665 | 22,578 | 1,646 | 2,502 | 9,987 |
| 216 | 49,435 | 58,368 | 2,810 | 4,515 | 14,660 |
| 512 | 72,721 | 94,025 | 3,366 | 5,628 | 18,711 |

MACE-OFF23 small (`MACE-OFF23_small.model`, sha256 `73fe8a8eeb30`), periodic water boxes from `speed.py`'s
`water(n)` (`speed-off23-small-water.*`):

| atoms | CUDA fp64 | CUDA fp32 | CPU fp64 | CPU fp32 |
| ---: | ---: | ---: | ---: | ---: |
| 81 | 46,824 | 49,254 | 6,506 | 6,927 |
| 192 | 102,359 | 111,497 | 12,072 | 13,902 |
| 648 | 218,397 | 271,376 | 21,072 | 27,070 |

- **Per-call overhead dominates the small sizes.** At 64-81 atoms a CUDA call takes about 1.6-4 ms, including
  the host neighbour list (CUDA `compute()` builds it on the GPU from 128 atoms).
- **Not run here:** mace-torch, whose `torch.set_num_threads(os.cpu_count())` would oversubscribe the job's 8 cores.

## MACE-OMOL-0 extra large (added the same evening, `*-omol0-xl-*`, `qual-omol0-xl-cuda.md`, `run-omol.sh`)

`MACE-omol-0-extra-large-1024.model` (sha256 `9b64b4fd5153`, Academic Software License accepted by Louie Slocombe on
29 November), on pcg052 (another A100-PCIE-40GB) at `ls_dev` b907f171. Before that commit every fp64 CUDA call that
asked for forces failed with `NVRTC receiver kernel launch failed: CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (C 1024, 2 channels
per thread, 512 threads per block, kernel max 256)` (batch job 22825394: 5 of the 10 qualification cases); b907f171
compiles such receivers with four channels per thread. CUDA tools only: the CPU speed is in `../checkpoints-cpu-2026-11-29/`
(quiet M1 Max). The node's 1-minute load was 13-38 from other jobs during the speed runs (`meta.load`), so the small sizes,
whose time includes the host side of each call, are indicative.

**Qualification** (`TM_QUAL_CHECKPOINT=... -m slow tests/qualification/test_q1_parity.py -k "bond_scan or on_a_foundation"`):
10 passed, 3 skipped (Metal). Margins in `qual-omol0-xl-cuda.md`; on the 64-atom foundation cell CUDA fp64 is within
3.7e-11 eV/atom and 1.4e-7 eV/A of mace-torch and 6.6e-11 (relative) of the CPU engine in forces; CUDA fp32 within
7.7e-8 eV/atom, 4.4e-6 eV/A and 1.8e-7 eV/A^3.

**Accuracy** (`accuracy_cuda.py` = osoulas's `../checkpoints-metal-2026-11-29/accuracy.py` with CUDA engines in place of
Metal; each engine on mace-torch's own graph; `accuracy-omol0-xl-cuda.*`), largest |dE|/atom (eV) / |dF| (eV/A):

| structure | CUDA fp64 | CUDA fp32 | CPU fp32 (same run) |
| --- | --- | --- | --- |
| Si diamond, 64 atoms | 3.7e-11 / 1.4e-7 | 7.7e-8 / 4.4e-6 | 2.8e-7 / 5.2e-6 |
| ethanol, neutral singlet | 0 / 4.8e-15 | 4.7e-8 / 1.2e-6 | 1.1e-7 / 2.8e-7 |
| ethanol cation, doublet | 0 / 1.6e-14 | 1.0e-7 / 2.2e-6 | 1.6e-7 / 2.5e-6 |
| water, 96 atoms | 0 / 1.1e-14 | 3.6e-8 / 2.2e-6 | 1.6e-8 / 9.0e-7 |

The molecule and water rows agree to 1e-14 in fp64, the exact radial MLP's level: the H/C/O spline tables exceed the
default CUDA budget (as on the CPU and Metal), and the script reuses one engine per precision across the structures.

**Speed** (`speed-omol0-xl-*`, atom-steps/s; Metal fp32 from `../checkpoints-metal-2026-11-29/`):

| system | atoms | CUDA fp64 | CUDA fp32 | Metal fp32 (M1 Max) |
| --- | ---: | ---: | ---: | ---: |
| Si diamond | 64 | 8,086 | 9,550 | 2,646 |
| Si diamond | 216 | 11,261 | 15,433 | 2,876 |
| Si diamond | 512 | 12,219 | 17,635 | - |
| water box | 81 | 7,369 | 9,476 | 582 |
| water box | 192 | 9,331 | 13,969 | 639 |
| water box | 648 | 12,459 | 15,739 | - |

A separate check (`check_radial_jit.py` in the session notes) found no spline-budget notice for the 81-atom water box on
CUDA fp64, so the water rows use splines (H and O only); Metal's water rows used the exact radial MLP at its 512 MiB
default (see that README).

**Fixed later the same evening (generic receiver channel loop, see CHANGELOG):** the generic CUDA kernels (`TM_JIT=0`) could not run a 1024-channel model in either precision: `CUDA error: too many
resources requested for launch`. On a synthetic `1024x0e+1024x1o` model, `TM_DEBUG=1` reports the generic receiver
`k_conv_bwd_recv` at 1024 threads per block (one per channel) with 73,984 bytes of per-thread shared-memory columns and 0
blocks per SM, in fp64 and fp32; 512 channels run (36,992 bytes, 1 block per SM). The default NVRTC path is unaffected; the
generic kernels are the fallback when NVRTC fails and the `TM_JIT=0` A/B reference.

After 210dfec5 (generic receiver in narrower blocks with a channel loop), OMOL-0 XL runs with `TM_JIT=0 TM_GRAPH=0` in
fp64: on the 64-atom Si cell and the 81-atom water box the forces equal the default path's to 3.1e-15 and 5.6e-16 eV/A
and the energies to the printed 18 digits (`check_radial_jit.py` in the session notes). compute-sanitizer racecheck
(0 hazards) and memcheck (0 errors) on the synthetic 1024-channel model with `TM_JIT=0`.
