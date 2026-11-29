# Upper bound for the CUDA gate-in-load fusion (#613), A100-PCIE-40GB, 29 November 2026

Phoenix node pcg053 (shared with one other 8-core job; this job had the GPU to itself), `ls_dev` 76e2ef1b
(CUDA 12.6 build for sm_80, torch 2.8.0+cu126). `TM_PROFILE=1` CUDA-event times per op, mean of calls 3-7 of
8 (energy + forces + stress), rattled SrTiO3 cubic supercells of 135 to 5000 atoms (`profile_gate.py`).

Model: MACE-MH-1 (`macemh1model`, sha256 `a522eb7f59c7`), exported with `--head spice_wB97M`
(`acce8a53911c`). Its two NonLinear blocks fuse at load into `nl_gate` (`node_div -> add -> gate`). The gate
reads `m1` and `res`, each 9728 values per node (2048x0e + 512x(1o+2e+3o)), plus `rho`, and writes 8192 values
(512x(0e+1o+2e+3o)), which `linear_2` then reads.

MACE-OMAT-0 medium, the model #613 names, has no `nl_gate`: its interaction blocks are density blocks
(`omat0m_fp32_6.txt`).

`summary.txt` (from `summarise.py`, ms of device time per call):

| precision | atoms | fwd nl_gate | bwd nl_gate | fwd linear (all) | device total | fwd nl_gate share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 135 | 0.092 | 0.132 | 0.686 | 2.83 | 3.2% |
| fp32 | 320 | 0.097 | 0.142 | 0.954 | 3.73 | 2.6% |
| fp32 | 1080 | 0.264 | 0.319 | 2.817 | 10.22 | 2.6% |
| fp32 | 5000 | 0.862 | 1.206 | 7.297 | 33.33 | 2.6% |
| fp64 | 135 | 0.087 | 0.139 | 0.587 | 2.97 | 2.9% |
| fp64 | 320 | 0.156 | 0.190 | 1.212 | 6.12 | 2.5% |
| fp64 | 1080 | 0.384 | 0.476 | 2.669 | 13.32 | 2.9% |
| fp64 | 5000 | 1.366 | 2.036 | 11.577 | 58.77 | 2.3% |

- **The gate kernel is bandwidth-bound already:** fp32 at 5000 atoms moves about 553 MB per op in 0.43 ms
  (about 1.3 TB/s on a card with a 1.56 TB/s peak). A faster `k_nl_gate` therefore has little room.
- **Fusing the gate into `linear_2`'s A-operand load removes the 8192-wide store and its read-back.** The A loads
  then read `m1` and `res` (19456 values) instead of the gate output (8192 values).
- **Bound by traffic:** about 16384 of the gate's roughly 27650 values per node, so about 60% of the forward
  `nl_gate` time. That is roughly 1.5% of device time in fp32, and in fp64 up to 512 atoms. It assumes the
  recomputed activations in the A loads cost nothing; the A tile is re-read once per 32-column output tile.
- **fp64 above 512 atoms:** the CUDA linear runs cuBLAS (`TM_LIN_SMALL_N`), where the gate cannot go into the
  load, so the gain there is zero.
