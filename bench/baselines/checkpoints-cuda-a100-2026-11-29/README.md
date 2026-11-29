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
- **Not run here:** MACE-OMOL-0 XL, which is under the Academic Software License and was not downloaded on Phoenix, and
  mace-torch, whose `torch.set_num_threads(os.cpu_count())` would oversubscribe the job's 8 cores.
