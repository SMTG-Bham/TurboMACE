# B-spline radial tables

Main at `528f428f` against commit `0ebcf7a8` on the GPU, unless a section names another one,
and its successor on the CPU, 30 December 2026. The model is MACE-MPA-0 medium (1,794 radial
outputs) unless a table says otherwise. The errors of the tables are in
[accuracy](../../docs/accuracy.md#b-spline-tables).

The CPU uses B-splines by default. CUDA uses them when cubic tables exceed
`spline_mem_budget`, before it tries quintic tables. These are measurements on one
B200 and one virtual CPU. No B-spline kernel has run on an A100 yet.

## B200, automatic choice

Random fcc alloys of 1,536 atoms, energy, forces and stress. Each number is the lowest
of four medians, two per process, with the processes in the order main, branch, branch,
main. The peak is sampled by NVML and includes the first call. The kernel
cache is warm for the first calls.

| Precision | Elements | Table | Step, ms | Atom-steps/s, millions | Tables, MiB | Peak GPU, MiB | First call, s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 2 | cubic → cubic | 0.904 → 0.906 | 1.70 → 1.70 | 115 → 115 | 1,390 → 1,390 | 0.06 → 0.06 |
| fp32 | 8 | cubic → cubic | 1.188 → 1.187 | 1.29 → 1.29 | 799 → 799 | 2,074 → 2,074 | 0.09 → 0.09 |
| fp32 | 12 | cubic → cubic | 1.140 → 1.137 | 1.35 → 1.35 | 1,844 → 1,814 | 3,120 → 3,092 | 0.13 → 0.13 |
| fp32 | 30 | quintic → B-spline | 2.279 → 1.463 | 0.67 → 1.05 | 1,723 → 960 | 3,774 → 2,242 | 0.42 → 0.51 |
| fp64 | 2 | cubic → cubic | 1.290 → 1.292 | 1.19 → 1.19 | 323 → 323 | 1,626 → 1,626 | 0.06 → 0.06 |
| fp64 | 8 | cubic → cubic | 1.604 → 1.604 | 0.96 → 0.96 | 1,694 → 1,694 | 2,998 → 2,998 | 0.10 → 0.10 |
| fp64 | 12 | cubic → cubic | 1.914 → 1.915 | 0.80 → 0.80 | 3,687 → 3,628 | 4,992 → 4,934 | 0.27 → 0.26 |
| fp64 | 30 | quintic → B-spline | 3.528 → 2.221 | 0.44 → 0.69 | 3,445 → 1,202 | 6,816 → 2,514 | 0.33 → 0.51 |
| mixed | 2 | cubic → cubic | 0.859 → 0.861 | 1.79 → 1.78 | 115 → 115 | 1,390 → 1,390 | 0.06 → 0.06 |
| mixed | 8 | cubic → cubic | 1.015 → 1.016 | 1.51 → 1.51 | 799 → 799 | 2,456 → 2,456 | 0.09 → 0.09 |
| mixed | 12 | cubic → cubic | 1.093 → 1.093 | 1.40 → 1.41 | 1,844 → 1,814 | 4,224 → 4,174 | 0.14 → 0.13 |
| mixed | 30 | quintic → B-spline | 2.124 → 1.583 | 0.72 → 0.97 | 1,723 → 960 | 3,824 → 2,242 | 0.42 → 0.51 |

With 30 elements a step takes 25 to 37% less time and the peak is 41 to 63% lower.
The first call takes 0.09 to 0.18 s longer, which 110 to 170 steps save again.
Tables that were cubic stay cubic, and their steps take the same time within 0.3%.

### With smaller node arrays

The same cells at `eb98f818`, which places the arrays per atom better and builds
the tables with less temporary memory.

| Precision | Elements | Table | Step, ms | Peak GPU, MiB |
| --- | ---: | --- | ---: | ---: |
| fp32 | 2 | cubic → cubic | 0.91 → 0.91 | 1,390 → 1,086 |
| fp32 | 8 | cubic → cubic | 1.20 → 1.19 | 2,074 → 1,772 |
| fp32 | 12 | cubic → cubic | 1.15 → 1.15 | 3,120 → 2,788 |
| fp32 | 30 | quintic → B-spline | 2.26 → 1.47 | 3,774 → 1,834 |
| fp64 | 2 | cubic → cubic | 1.30 → 1.30 | 1,626 → 1,364 |
| fp64 | 8 | cubic → cubic | 1.60 → 1.60 | 2,998 → 2,916 |
| fp64 | 12 | cubic → cubic | 1.92 → 1.92 | 4,992 → 4,756 |
| fp64 | 30 | quintic → B-spline | 3.51 → 2.21 | 6,816 → 2,210 |

The first call with 30 elements takes 0.42 → 0.55 s in fp32 and 0.34 → 0.57 s in fp64.

## B200, each table by itself

The same cells at `e24604a7`, with the table forced. Cubic tables have a budget
that fits them.

| Precision | Elements | Step, ms: cubic | B-spline | quintic | Tables, MiB: cubic | B-spline | quintic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 2 | 0.90 | 1.20 | 2.02 | 115 | 16 | 25 |
| fp32 | 8 | 1.19 | 1.25 | 2.09 | 799 | 120 | 187 |
| fp32 | 12 | 1.14 | 1.28 | 2.11 | 1,814 | 268 | 423 |
| fp32 | 30 | 1.35 | 1.47 | 2.28 | 6,550 | 951 | 1,534 |
| fp64 | 2 | 1.29 | 1.85 | 3.32 | 323 | 20 | 51 |
| fp64 | 8 | 1.61 | 1.90 | 3.35 | 1,694 | 148 | 373 |
| fp64 | 12 | 1.82 | 1.94 | 3.39 | 3,981 | 332 | 847 |
| fp64 | 30 | 2.05 | 2.22 | 3.54 | 15,764 | 1,195 | 3,068 |
| mixed | 2 | 0.86 | 1.26 | 1.94 | 115 | 16 | 25 |
| mixed | 8 | 1.02 | 1.32 | 2.00 | 799 | 120 | 187 |
| mixed | 12 | 1.09 | 1.34 | 2.01 | 1,814 | 268 | 423 |
| mixed | 30 | 1.25 | 1.50 | 2.13 | 6,550 | 951 | 1,534 |

Cubic tables are the fastest at every size, so CUDA keeps them as long as they fit.
With few elements part of the difference comes from the first layer: its joint basis
products read cubic records only, and B-splines take the general convolution there.

Adding a 30th element to 29 prepared ones reuses all their pairs. The first call
then takes 0.25 s in fp32 and 0.11 s in fp64, against 0.47 and 0.41 s for a rebuild. The
old and the new tables exist together meanwhile, and the peak is 950 and 1,190 MiB higher.

## B200, large cells

SrTiO₃ in cells of 5,000 to 320,000 atoms at `eb98f818`, rattled by 0.05 Å, energy, forces
and stress. The tables are cubic in both builds, so the difference comes from the arrays
per atom, which are placed closer together.

| Precision | Atoms | Step, ms | Atom-steps/s, millions | Peak GPU, MiB | Less per atom, KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 5,000 | 1.92 → 1.92 | 2.60 → 2.60 | 2,257 → 2,153 | 21.3 |
| fp32 | 40,000 | 14.80 → 14.79 | 2.70 → 2.70 | 5,119 → 4,807 | 8.0 |
| fp32 | 320,000 | 117.8 → 117.9 | 2.72 → 2.71 | 27,731 → 25,231 | 8.0 |
| fp64 | 5,000 | 3.37 → 3.38 | 1.48 → 1.48 | 2,871 → 2,793 | 16.0 |
| fp64 | 40,000 | 25.80 → 25.82 | 1.55 → 1.55 | 8,169 → 7,543 | 16.0 |
| fp64 | 320,000 | 205.9 → 206.3 | 1.55 → 1.55 | 50,055 → 45,055 | 16.0 |

With 320,000 atoms the peak is 9 to 10% lower and a step takes the same time within 0.3%.
With `TM_DETERMINISTIC=1` the forces have the same bits for both ways to place the arrays.

## CPU

Four threads of a four-core x86-64 virtual machine with AVX-512, energy, forces and stress.
Alternating processes, four per build with 10 calls each (12 processes with up to 25 calls for MPA-0 in
fp64). The table gives the median of the processes' medians.

| Model | Cell | Precision | Call, ms | First call, s |
| --- | --- | --- | ---: | ---: |
| MPA-0 medium | SrTiO₃, 320 atoms | fp64 | 59.4 → 59.3 | 0.90 → 0.34 |
| MPA-0 medium | SrTiO₃, 320 atoms | fp32 | 34.1 → 31.7 | 0.89 → 0.25 |
| MP-0 medium | SrTiO₃, 320 atoms | fp64 | 83.4 → 79.6 | 0.24 → 0.30 |
| MP-0 medium | SrTiO₃, 320 atoms | fp32 | 32.3 → 29.9 | 0.24 → 0.21 |
| MP-0 small | SrTiO₃, 320 atoms | fp64 | 33.6 → 33.7 | 0.11 → 0.12 |
| MP-0 small | SrTiO₃, 320 atoms | fp32 | 14.4 → 13.6 | 0.10 → 0.08 |
| OFF23 small | water, 648 atoms | fp64 | 24.6 → 23.4 | 0.09 → 0.09 |
| OFF23 small | water, 648 atoms | fp32 | 15.9 → 14.6 | 0.09 → 0.06 |

The fastest call of MPA-0 in fp64 was 2 to 4% slower in these runs and 1% faster in an earlier
one. On one thread with 135 atoms, MPA-0 takes 94.4 → 94.4 ms in fp64 and 52.7 → 46.2 ms in
fp32. Cells of one to five atoms are 1 to 3% slower. With AVX2 the calls are between 1% slower
and 8% faster.

MPA-0 with 12 elements shows the tables at their largest: 2,653 → 304 MB in fp64 and 1,797 →
242 MB in fp32, and a first call of 7.79 → 1.84 s and 8.07 → 1.29 s.

Resident memory of a process that computes SrTiO₃ with 6,655 atoms in fp32, tables of three
elements included: MPA-0 medium 843 → 707 MB, MP-0 medium 808 → 608 MB, MP-0 small 537 → 469 MB.
Of this the arrays per atom are 46 → 46, 52 → 46 and 38 → 31 KB, from placing them better
(`place_lifetimes_best`).

## Reproduction

```
python -m bench.cuda_spline_tables select mpa0.tmace --arms auto --sets 2 8 12 30 --precision fp32 fp64 mixed --repeats 2
python -m bench.cuda_spline_tables select mpa0.tmace --arms cubic bspline quintic --sets 2 8 12 30 --precision fp32 fp64 mixed --repeats 2
python -m bench.cuda_spline_tables grow mpa0.tmace --verify-growth --sets 30 --precision fp32 fp64 --repeats 4
```

Main has no `--arms` option. Its runs used the script of the branch. The CPU cells are
rattled by 0.08 Å.
