# CUDA spline tables on B200: automatic choice, element growth and host builds (#970, #971, #972)

Baskerville NCR, 19 December 2026. One NVIDIA B200 (driver 610.57.04, CUDA 13.3, `sm_100` build) in Slurm job
1024000, which had the GPU to itself. The host was a Xeon Platinum 8568Y+: 8 cores were pinned to the benchmark
(`taskset`, `OMP_NUM_THREADS=8`) and the other 8 ran unrelated CPU tests. The engine is main `d18b9766`; the
benchmark is [`bench/cuda_spline_tables.py`](../cuda_spline_tables.py). The model is MACE-MPA-0 medium
(`mace-mpa-0-medium.model`, SHA-256 `75428afe…b638`, exported with `turbomace-export`). The #971 growth with
lithium also uses MACE-OMAT-0 medium. The default spline budget was kept: on a 180 GB B200 that is the 4 GiB cap.

**Cell.** 1,536 atoms: a rattled fcc lattice (a = 4.1 Å, 8 × 8 × 6 conventional cells) with the elements of each set
assigned evenly at random. Energy, forces and stress are requested in every call.

**Element sets.**
- 2: Si, O.
- 8: (Sr, Ba, Ca)(Ti, Zr, Hf, Nb)O₃, the set in `default_spline_budget`'s docstring.
- 12: the 8, plus Mg, Al, Si and Fe.
- 30: the 12, plus H, Li, B, C, N, F, Na, P, S, Cl, K, Cr, Mn, Co, Ni, Cu, Zn and Sn.

**Method.**
- Every case runs in a fresh process, twice back to back. The tables below give the second run. The first can
  compile kernels, and it searches spline grids that the second finds in the `.grid` hint cache.
- A separate run with `TM_TABLE_CACHE=0` gives cold interval searches (kernels stay cached).
- The first call builds the tables. Steady state is the median of 20 calls after 3 warm-up calls.
- The table choice, coefficient bytes, reused pairs and search, fill and upload times are parsed from `TM_PROFILE`.
- Device memory is sampled outside the process and includes the CUDA context. The select and grow runs on MPA-0
  sampled with `nvidia-smi` every 20 ms, which can miss short peaks. The host runs, the OMAT growth and the cold
  searches sampled through NVML about every millisecond. Host RSS is read inside the process.
- Energies agree with the exact MLP to 1.3e-10 eV/atom or better in fp64, and 5.4e-7 eV/atom or better in fp32,
  for every table choice.

Before these runs, the tests that had been skipped on the workstation for lack of an SM100 GPU or an MPA-0 export
were run on this B200:
- `tests/backends/test_table_incremental.py`;
- `tests/backends/cuda/test_cuda_table_device.py`;
- `test_cuda_bessel_grid.py`;
- `test_cuda_single_pair_grid.py`, with `TM_REPEATED_MPA0` and `TM_REPEATED_MP0` set.

Result: 54 passed, and 1 skipped because it needs SM80 or SM86.

## Which table does the automatic choice pick, and what does it cost? (#970)

`select`: the automatic choice with the default budget, against forced cubic (`TM_CUDA_QUINTIC=0`), forced quintic
(`TM_CUDA_QUINTIC=1`), both with a 64 GiB budget so that either table fits, and `radial="exact"`. MPA-0 medium,
1,536 atoms. The device build is the search, column-scale and fill time from `TM_PROFILE` (cached grids, second
run). The first call includes it. VRAM includes the CUDA context and the model.

| Precision | Elements | Case | Table | Coefficients, MiB | Device build, ms | First call, s | Steady, ms | Atom-steps/s | Peak VRAM, MiB | Kept VRAM, MiB |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 2 | auto | cubic | 115.5 | 32 | 0.21 | 1.08 | 1,426,489 | 1,276 | 1,116 |
| fp32 | 2 | cubic | cubic | 115.5 | 15 | 0.07 | 1.08 | 1,420,680 | 1,276 | 1,116 |
| fp32 | 2 | quintic | quintic | 25.4 | 5 | 0.18 | 2.21 | 695,894 | 2,168 | 2,168 |
| fp32 | 2 | exact | exact | 0.0 | — | 0.09 | 3.25 | 471,918 | 2,216 | 2,216 |
| fp32 | 8 | auto | cubic | 798.9 | 64 | 0.85 | 1.38 | 1,110,905 | 2,076 | 1,886 |
| fp32 | 8 | cubic | cubic | 798.9 | 41 | 0.10 | 1.38 | 1,109,152 | 2,076 | 1,886 |
| fp32 | 8 | quintic | quintic | 186.7 | 15 | 0.07 | 2.30 | 668,091 | 2,332 | 2,332 |
| fp32 | 8 | exact | exact | 0.0 | — | 0.10 | 3.28 | 467,719 | 2,218 | 2,218 |
| fp32 | 12 | auto | cubic | 1,843.5 | 85 | 0.14 | 1.37 | 1,124,195 | 3,120 | 2,890 |
| fp32 | 12 | cubic | cubic | 1,843.5 | 85 | 0.15 | 1.36 | 1,129,108 | 3,120 | 2,890 |
| fp32 | 12 | quintic | quintic | 430.2 | 30 | 0.09 | 2.33 | 658,671 | 2,580 | 2,580 |
| fp32 | 12 | exact | exact | 0.0 | — | 0.10 | 3.29 | 467,020 | 2,220 | 2,220 |
| fp32 | 30 | auto | quintic | 1,722.7 | 112 | 0.80 | 2.47 | 622,592 | 3,876 | 3,876 |
| fp32 | 30 | cubic | cubic | 7,356.4 | 314 | 0.39 | 1.61 | 956,480 | 8,638 | 8,604 |
| fp32 | 30 | quintic | quintic | 1,722.7 | 112 | 0.17 | 2.47 | 622,674 | 3,876 | 3,876 |
| fp32 | 30 | exact | exact | 0.0 | — | 0.11 | 3.39 | 453,093 | 2,224 | 2,224 |
| fp64 | 2 | auto | cubic | 323.5 | 25 | 0.06 | 1.56 | 985,030 | 1,490 | 1,490 |
| fp64 | 2 | cubic | cubic | 323.5 | 25 | 0.08 | 1.56 | 985,056 | 1,628 | 1,490 |
| fp64 | 2 | quintic | quintic | 50.8 | 5 | 0.05 | 3.46 | 443,734 | 3,504 | 3,504 |
| fp64 | 2 | exact | exact | 0.0 | — | 0.07 | 4.70 | 326,480 | 3,614 | 3,614 |
| fp64 | 8 | auto | cubic | 1,693.5 | 59 | 0.10 | 1.93 | 794,805 | 3,044 | 3,044 |
| fp64 | 8 | cubic | cubic | 1,693.5 | 59 | 0.12 | 1.93 | 795,975 | 3,044 | 3,044 |
| fp64 | 8 | quintic | quintic | 373.4 | 15 | 0.06 | 3.53 | 434,935 | 3,830 | 3,830 |
| fp64 | 8 | exact | exact | 0.0 | — | 0.07 | 4.74 | 323,844 | 3,620 | 3,620 |
| fp64 | 12 | auto | cubic | 3,687.1 | 85 | 0.41 | 1.99 | 771,678 | 4,992 | 4,942 |
| fp64 | 12 | cubic | cubic | 4,039.7 | 132 | 0.19 | 2.19 | 701,254 | 5,386 | 5,386 |
| fp64 | 12 | quintic | quintic | 860.3 | 31 | 0.08 | 3.55 | 433,024 | 4,322 | 4,322 |
| fp64 | 12 | exact | exact | 0.0 | — | 0.07 | 4.77 | 321,736 | 3,624 | 3,624 |
| fp64 | 30 | auto | quintic | 3,445.4 | 114 | 1.91 | 3.69 | 415,857 | 6,918 | 6,918 |
| fp64 | 30 | cubic | cubic | 17,688.5 | 639 | 0.77 | 2.54 | 605,089 | 19,800 | 19,800 |
| fp64 | 30 | quintic | quintic | 3,445.4 | 147 | 0.26 | 3.70 | 415,073 | 6,918 | 6,918 |
| fp64 | 30 | exact | exact | 0.0 | — | 0.08 | 4.82 | 318,750 | 3,636 | 3,636 |

- **Choice.** With the 4 GiB cap, automatic picks cubic for 2, 8 and 12 elements in both precisions and quintic for
  30 elements. At 30 elements the cubic tables need 7,356 MiB (fp32) and 17,689 MiB (fp64). It never fell back to
  the exact MLP.
- **Quintic against exact.** Where cubic is over budget, quintic is the better fallback. At 30 elements it takes
  2.47 ms against 3.39 ms (27% less, fp32) and 3.70 ms against 4.82 ms (23% less, fp64), for 1.7 and 3.4 GiB of
  coefficients.
- **Quintic against cubic.** On B200 the smaller tables do not outweigh the extra coefficient loads and arithmetic.
  Quintic is 1.5–2.2× slower than cubic at every set, including 30 elements (fp32 1.61 against 2.47 ms, fp64 2.54
  against 3.70 ms). Cubic first is the right order on this GPU.
- **The 4 GiB cap on a 180 GB GPU.** 1/16 of a B200 is 11.25 GiB, but the default caps at 4 GiB. A budget of about
  8 GiB would admit the fp32 cubic tables at 30 elements, and 18 GiB the fp64 ones. They run 35% (fp32) and 31%
  (fp64) faster than quintic, for 4.7 and 12.9 GiB more device memory. The defaults were not changed; that's a
  policy decision.
- **The fallback's first-call cost.** Automatic quintic at 30 elements takes 0.80 s (fp32) and 1.91 s (fp64) on
  the first call, against 0.17 s and 0.26 s when quintic is forced. That's in every fresh process: both runs of
  each case give the same time. The device builder runs the full cubic interval search before it finds the table
  over budget. In fp64 it runs twice, first for compact C/D storage and then for the standard layout. Then it starts
  again with quintic, and the failed cubic search is not stored as a `.grid` hint.
  - Possible fix (not done): stop the cubic search as soon as a lower bound on its rows passes the budget. The
    bound is the sum over pairs of the largest failing interval count plus one. Or store the over-budget verdict
    with the grid hints.
- **fp64 layout (observation, not a clean A/B).**
  - At 12 elements, forced cubic with the 64 GiB budget kept the SM100 1,800-column padding and its density pack
    (4,040 MiB) and took 2.19 ms. The automatic choice dropped the padding to fit 4 GiB (3,687 MiB) and took 1.99 ms.
  - At 8 elements, a host-built fp64 table (no padding, 1,593 MiB; see #972 below) took 1.80 ms against 1.94 ms for
    the padded device table.
  - The device and host grids also differ, so this isn't a clean comparison. A `TM_` switch for the padding would
    make one possible.

### Cold interval searches (`--no-grid-cache`)

The table above shows second runs, which read the `.grid` interval hints that the first run left in the kernel
cache. A model or element set the machine has never seen has no hints. `select --no-grid-cache` sets
`TM_TABLE_CACHE=0`, so that both runs of every case search from scratch (`b200-spline-tables-970-select-cold.json`).
The steady times match the table above to within 0.01 ms.

| Precision | Elements | Case | Search, ms: with hints → cold | First call, s: with hints → cold |
|---|---:|---|---:|---:|
| fp32 | 8 | cubic | 21 → 67 | 0.10 → 0.15 |
| fp32 | 12 | cubic | 41 → 152 | 0.15 → 0.26 |
| fp32 | 30 | cubic | 148 → 594 | 0.39 → 0.84 |
| fp64 | 8 | cubic | 30 → 111 | 0.12 → 0.20 |
| fp64 | 12 | cubic | 66 → 261 | 0.19 → 0.39 |
| fp64 | 12 | auto (cubic) | 41 → 152 | 0.41 → 0.51 |
| fp64 | 30 | cubic | 256 → 1,079 | 0.77 → 1.43 |
| fp32/fp64 | 30 | auto, quintic | 46 → 46 | 0.80 → 0.80, 1.91 → 1.91 |

- **Cold cubic searches.** Without hints a cubic search takes 3.2–4.2× longer. On the first call that costs
  0.05–0.66 s, which is most at 30 elements (fp64 forced cubic: 0.77 → 1.43 s).
- **Quintic searches** are short and the same either way.
- **Automatic quintic at 30 elements** costs the same with or without hints, because its over-budget cubic search
  is never hinted (above). That confirms the 0.80 and 1.91 s are paid in every process.
- **The fill** is unchanged.
- **Correction to the table above.** The fp32 8-element `auto` first call of 0.85 s is an outlier. The first run of
  that case took 0.14 s, and both cold runs took 0.14 s, against 0.15 s for forced cubic. The first run of fp64
  12-element `auto` (2.02 s, not shown) was also an outlier: both cold runs took 0.51 s. Both are first calls in
  fresh processes, and the cause was not found.

## Incremental device tables when an element is added (#971)

`grow`: load with the first n − 1 elements (`elements=`), then call the n-element cell. `incr=1` is the default
(copy unchanged pair tables), `incr=0` is `TM_TABLE_INCR=0`, and `fresh` loads without `elements=`. The first-call
time is the call that adds the element. "Search + fill" is that call's table build alone.

MPA-0 medium (VRAM sampled every 20 ms):

| Precision | Case | Table | Coefficients, MiB | Pairs reused / total | Search + fill, ms | First call (adds the element), s | Steady, ms | Peak VRAM, MiB | Kept VRAM, MiB | Peak RSS, MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 7->8 incr=1 | cubic | 798.9 | 0 / 27 | 36 | 0.065 | 1.37 | 2,146 | 1,886 | 914 |
| fp32 | 7->8 incr=0 | cubic | 798.9 | 0 / 27 | 36 | 0.064 | 1.39 | 2,146 | 1,886 | 914 |
| fp32 | 8 fresh | cubic | 798.9 | 0 / 27 | 36 | 0.151 | 1.38 | 2,076 | 1,886 | 939 |
| fp32 | 11->12 incr=1 | cubic | 1,843.5 | 48 / 60 | 51 | 0.087 | 1.36 | 2,914 | 2,890 | 923 |
| fp32 | 11->12 incr=0 | cubic | 1,843.5 | 0 / 60 | 75 | 0.111 | 1.37 | 3,228 | 2,890 | 921 |
| fp32 | 12 fresh | cubic | 1,843.5 | 0 / 60 | 75 | 0.136 | 1.37 | 3,120 | 2,890 | 939 |
| fp32 | 29->30 incr=1 | quintic | 1,722.7 | 230 / 230 | 51 | 0.750 | 2.47 | 3,876 | 3,876 | 959 |
| fp32 | 29->30 incr=0 | quintic | 1,722.7 | 0 / 230 | 79 | 0.775 | 2.46 | 3,876 | 3,876 | 954 |
| fp32 | 30 fresh | quintic | 1,722.7 | 0 / 230 | 81 | 0.799 | 2.46 | 3,876 | 3,876 | 939 |
| fp64 | 7->8 incr=1 | cubic | 1,693.5 | 0 / 27 | 55 | 0.080 | 1.95 | 3,142 | 3,042 | 898 |
| fp64 | 7->8 incr=0 | cubic | 1,693.5 | 0 / 27 | 54 | 0.078 | 1.94 | 3,142 | 3,042 | 898 |
| fp64 | 8 fresh | cubic | 1,693.5 | 0 / 27 | 54 | 0.105 | 1.94 | 3,044 | 3,044 | 901 |
| fp64 | 11->12 incr=1 | cubic | 3,687.1 | 48 / 60 | 52 | 0.360 | 1.99 | 8,240 | 4,942 | 898 |
| fp64 | 11->12 incr=0 | cubic | 3,687.1 | 0 / 60 | 75 | 0.384 | 1.99 | 5,182 | 4,942 | 896 |
| fp64 | 12 fresh | cubic | 3,687.1 | 0 / 60 | 75 | 0.407 | 1.98 | 4,992 | 4,942 | 901 |
| fp64 | 29->30 incr=1 | quintic | 3,445.4 | 230 / 230 | 52 | 1.849 | 3.70 | 6,918 | 6,918 | 903 |
| fp64 | 29->30 incr=0 | quintic | 3,445.4 | 0 / 230 | 80 | 1.887 | 3.69 | 6,918 | 6,918 | 911 |
| fp64 | 30 fresh | quintic | 3,445.4 | 0 / 230 | 82 | 1.909 | 3.69 | 6,918 | 6,918 | 901 |

MACE-OMAT-0 medium, the first n − 1 elements of each set and then lithium (as in #575), VRAM sampled through NVML:

| Precision | Case | Table | Coefficients, MiB | Pairs reused / total | Search + fill, ms | First call (adds the element), s | Steady, ms | Peak VRAM, MiB | Kept VRAM, MiB | Peak RSS, MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 7->8 incr=1 | cubic | 979.4 | 0 / 27 | 42 | 0.073 | 1.37 | 2,330 | 2,070 | 916 |
| fp32 | 7->8 incr=0 | cubic | 979.4 | 0 / 27 | 42 | 0.071 | 1.37 | 2,330 | 2,070 | 916 |
| fp32 | 8 fresh | cubic | 979.4 | 0 / 27 | 42 | 0.097 | 1.37 | 2,256 | 2,072 | 940 |
| fp32 | 11->12 incr=1 | cubic | 2,352.1 | 50 / 61 | 60 | 0.096 | 1.35 | 5,668 | 3,418 | 926 |
| fp32 | 11->12 incr=0 | cubic | 2,352.1 | 0 / 61 | 90 | 0.127 | 1.34 | 3,752 | 3,418 | 923 |
| fp32 | 12 fresh | cubic | 2,352.1 | 0 / 61 | 90 | 0.151 | 1.34 | 3,630 | 3,418 | 940 |
| fp64 | 7->8 incr=1 | cubic | 2,460.6 | 0 / 27 | 65 | 0.090 | 1.92 | 3,944 | 3,852 | 898 |
| fp64 | 7->8 incr=0 | cubic | 2,460.6 | 0 / 27 | 65 | 0.091 | 1.92 | 3,944 | 3,852 | 897 |
| fp64 | 8 fresh | cubic | 2,460.6 | 0 / 27 | 65 | 0.117 | 1.91 | 3,854 | 3,854 | 901 |
| fp64 | 11->12 incr=1 | quintic | 1,056.8 | 0 / 61 | 34 | 0.591 | 3.57 | 5,352 | 4,656 | 898 |
| fp64 | 11->12 incr=0 | quintic | 1,056.8 | 0 / 61 | 31 | 0.590 | 3.55 | 5,130 | 4,656 | 898 |
| fp64 | 12 fresh | quintic | 1,056.8 | 0 / 61 | 34 | 0.607 | 3.55 | 4,518 | 4,518 | 901 |

- **When rows are reused.** Pairs are copied when the new element leaves the other pairs' column maxima and grids
  unchanged.
  - 11 → 12 elements: 48 of 60 pair tables (Fe, MPA-0) and 50 of 61 (Li, OMAT-0) were copied.
  - 7 → 8 elements: none of the 27 were reused, with either oxygen (MPA-0) or lithium (OMAT-0) as the eighth
    element. Both moved every grid.
  - 29 → 30 with tin (quintic): all 230 tables were reused, because tin adds no new distinct pair table.
  - Cubic → quintic: when adding lithium pushes the OMAT-0 fp64 table over the budget (11 → 12), nothing is reused,
    as expected.
- **Time.** On B200 the device build is already short, so reuse saves tens of milliseconds:
  - search + fill: 75 → 51 ms (MPA-0 fp32, 12 elements), 90 → 60 ms (OMAT-0 fp32, 12) and 79 → 51 ms (MPA-0 fp32,
    30, quintic);
  - the adding call: 0.111 → 0.087 s and 0.127 → 0.096 s.

  Steady-state time is unchanged.
- **Peak VRAM.** Reuse holds the old and new tables at once:
  - fp64 MPA-0, 11 → 12: 8,240 MiB, against 4,992 MiB for a fresh 12-element build (NVML, the host study's
    `device=1` rows below);
  - fp64 29 → 30 (quintic): 8,288 MiB against 6,918 MiB;
  - OMAT-0 fp32, 11 → 12: 5,668 MiB against 3,752 MiB with `TM_TABLE_INCR=0`.

  So adding an element costs up to one extra table of transient device memory, at most the 4 GiB budget. The
  out-of-memory retry exists for cards where that matters. On a B200 it never triggered.

## Host-built tables (`TM_TABLE_DEVICE=0`, #972)

`host`: the default device build (`device=1`) against the host build (`device=0`, 8 OpenMP threads), fresh and with
one added element. MPA-0 medium, VRAM through NVML. The upload column is the `TM_PROFILE` upload time; an added
element has two lines (load, then the addition).

| Precision | Case | Table | Coefficients, MiB | Upload | Device build, ms | First call, s | Steady, ms | RSS after load, MB | RSS after first call, MB | Peak RSS, MB | Peak VRAM, MiB |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 8 fresh device=1 | cubic | 798.9 | — | 41 | 0.09 | 1.37 | 909 | 942 | 940 | 2,076 |
| fp32 | 7->8 device=1 | cubic | 798.9 | — | 74 | 0.07 | 1.37 | 860 | 919 | 917 | 2,146 |
| fp32 | 8 fresh device=0 | cubic | 796.3 | direct fp32 upload 76 ms | — | 10.47 | 1.38 | 909 | 1,885 | 1,918 | 1,884 |
| fp32 | 7->8 device=0 | cubic | 796.3 | direct fp32 upload 57 ms; direct fp32 upload 77 ms | — | 10.02 | 1.38 | 1,585 | 1,916 | 2,561 | 1,882 |
| fp32 | 12 fresh device=1 | cubic | 1,843.5 | — | 85 | 0.14 | 1.36 | 909 | 942 | 939 | 3,120 |
| fp32 | 11->12 device=1 | cubic | 1,843.5 | — | 131 | 0.09 | 1.37 | 862 | 928 | 925 | 4,758 |
| fp32 | 12 fresh device=0 | cubic | 1,837.4 | direct fp32 upload 186 ms | — | 22.82 | 1.38 | 909 | 2,991 | 3,078 | 2,884 |
| fp32 | 11->12 device=0 | cubic | 1,837.4 | direct fp32 upload 152 ms; direct fp32 upload 186 ms | — | 4.94 | 1.37 | 2,603 | 3,077 | 4,702 | 2,884 |
| fp32 | 30 fresh device=1 | quintic | 1,722.7 | — | 112 | 0.80 | 2.47 | 907 | 940 | 938 | 3,876 |
| fp32 | 29->30 device=1 | quintic | 1,722.7 | — | 194 | 0.75 | 2.47 | 883 | 962 | 959 | 4,780 |
| fp32 | 30 fresh device=0 | quintic | 1,663.3 | direct fp32 upload 171 ms | — | 66.28 | 2.47 | 907 | 3,152 | 3,519 | 3,816 |
| fp32 | 29->30 device=0 | quintic | 1,663.3 | direct fp32 upload 167 ms; direct fp32 upload 160 ms | — | 65.62 | 2.46 | 3,094 | 3,559 | 3,959 | 3,816 |
| fp64 | 8 fresh device=1 | cubic | 1,693.5 | — | 59 | 0.10 | 1.94 | 869 | 902 | 900 | 3,044 |
| fp64 | 7->8 device=1 | cubic | 1,693.5 | — | 104 | 0.08 | 1.94 | 872 | 900 | 898 | 3,142 |
| fp64 | 8 fresh device=0 | cubic | 1,592.5 | device layout + upload 309 ms | — | 10.56 | 1.80 | 871 | 2,631 | 4,210 | 2,960 |
| fp64 | 7->8 device=0 | cubic | 1,592.5 | device layout + upload 239 ms; device layout + upload 262 ms | — | 10.84 | 1.80 | 2,185 | 2,671 | 4,260 | 2,958 |
| fp64 | 12 fresh device=1 | cubic | 3,687.1 | — | 84 | 0.40 | 1.99 | 871 | 904 | 902 | 4,992 |
| fp64 | 11->12 device=1 | cubic | 3,687.1 | — | 132 | 0.36 | 1.99 | 872 | 900 | 898 | 8,240 |
| fp64 | 12 fresh device=0 | cubic | 3,674.8 | device layout + upload 539 ms | — | 23.99 | 2.01 | 869 | 4,778 | 8,435 | 5,048 |
| fp64 | 11->12 device=0 | cubic | 3,674.8 | device layout + upload 469 ms; device layout + upload 566 ms | — | 5.32 | 2.01 | 4,096 | 4,868 | 8,540 | 5,048 |
| fp64 | 30 fresh device=1 | quintic | 3,445.4 | — | 114 | 1.91 | 3.70 | 871 | 904 | 901 | 6,918 |
| fp64 | 29->30 device=1 | quintic | 3,445.4 | — | 196 | 1.85 | 3.71 | 872 | 906 | 903 | 8,288 |
| fp64 | 30 fresh device=0 | quintic | 3,326.5 | device layout + upload 473 ms | — | 68.67 | 3.69 | 871 | 4,774 | 8,064 | 6,904 |
| fp64 | 29->30 device=0 | quintic | 3,326.5 | device layout + upload 475 ms; device layout + upload 458 ms | — | 68.07 | 3.69 | 4,733 | 5,168 | 8,504 | 6,904 |

- **Build time.** The host build takes 10–69 s against 0.1–1.9 s on the device. At 30 elements: 66 s (fp32) and 69 s
  (fp64), against 0.8 s and 1.9 s. Energies agree with the device-built tables to 5e-9 eV/atom (fp32) and 1.3e-11
  eV/atom (fp64).
- **Upload.** The fp32 direct upload takes 76–186 ms for 0.8–1.8 GB with no second host table. The fp64 interleave
  plus upload takes 309–539 ms.
- **Host memory.**
  - fp32 keeps about the table's size in host RSS after the build: 3,152 MB after the first call against 907 MB
    after load at 30 elements, with a 3,519 MB peak.
  - fp64 peaks at about 2.4× the table: 8,064 MB for 3.3 GiB, which includes the double-precision interleave.
- **Adding an element on the host.**
  - Cubic, 11 → 12: the add call takes 4.9 s (fp32) and 5.3 s (fp64), against 22.8 s and 24.0 s fresh.
  - Peak RSS holds old and new rows: 4,702 MB against 3,078 MB (fp32).
  - Adding oxygen (7 → 8) saves nothing, as on the device.
  - Quintic (29 → 30) saves nothing either: 65.6 s against 66.3 s fresh.
- **Not done:** the old-against-new comparison across 9f8dbf9e. It needs a second build of the parent commit. These
  rows give the new build's numbers for that comparison.

## Reproduction

```sh
export TM_REPEATED_MPA0=mpa-0-medium.tmace TM_OMAT_TMACE=omat-0-medium.tmace
python -m bench.cuda_spline_tables select $TM_REPEATED_MPA0 --sets 2 8 12 30 --precision fp32 fp64 --output select.json
python -m bench.cuda_spline_tables grow $TM_REPEATED_MPA0 --sets 8 12 30 --precision fp32 fp64 --output grow.json
python -m bench.cuda_spline_tables grow $TM_OMAT_TMACE --sets 8 12 --add 3 --precision fp32 fp64 --output grow-li.json
python -m bench.cuda_spline_tables host $TM_REPEATED_MPA0 --sets 8 12 30 --precision fp32 fp64 --output host.json
python -m bench.cuda_spline_tables select $TM_REPEATED_MPA0 --sets 8 12 30 --precision fp32 fp64 --no-grid-cache --output cold.json
```

The JSON files next to this report hold every case and both runs: [select](b200-spline-tables-970-select.json),
[select, cold searches](b200-spline-tables-970-select-cold.json), [grow](b200-spline-tables-971-grow.json), [grow with lithium](b200-spline-tables-971-grow-omat-li.json) and
[host](b200-spline-tables-972-host.json).

**Not covered here:** A100, which this cluster doesn't have, and the same-hardware 3% gate. The gate is for engine
changes, and these runs change no engine code.
