# Neighbour-list rebuilds on CUDA, second round (#118)

The measurements behind the second round of #118: where a rebuild's time goes, what each attempt to shorten it did,
and the Verlet skin against size, temperature, system kind, precision, ensemble and device.

- **Hardware:** one A100-SXM4-80GB and 8 cores of an Ice Lake node (BlueBEAR, 17 November 2026); the CPU runs on 16
  cores of a Xeon Platinum 8360Y (`icelake-shared`). Each job ran on one node; the node is in every record (`host`).
- **Code:** main at `e140c456` (`base`) and the branch `cuda-rebuild-118-r2` (`cand`, with switches named in `env` or
  `label`), each in its own build.
- **Model:** MACE-OMAT-0 medium, spline radial functions; fp32 unless stated.
- **Scripts:** `win.py` (the rebuild window), `ab.py` (whole-run A/B), `skinrun.py` with `cases.py` (skins in one
  process, alternated), and the job scripts `j*.sh`. `<project>` stands for the project folder.
- **Rule:** whole-run wall time, alternated in one job, at least two processes per variant; a variant is faster only
  when the ranges of its runs do not overlap. Energies (and MD position checksums) are in every record.

## 1. Where a rebuild's time goes (`windows-*.jsonl`, `win.py`)

`win.py` times each part of a rebuild window three ways: the host time of each part in an undisturbed run; the same
part with `torch.cuda.synchronize()` before and after it (its own wall time: host time plus the GPU time it waits for)
in a separate run; and, in the undisturbed run, a CUDA event recorded at the start of every evaluation, so the GPU
timeline from one evaluation to the next is that step's share of the run's wall time, bubbles included. The wall cost
of a rebuild is (rebuild window - median plain window) + (window after it - median plain window).

The 256-structure relaxation (FIRE + `ExpCell` and L-BFGS + `NoCell`, `refill="eager"`, 500 steps; job 61978202, main;
126-127 of the 189-190 rebuilds of the FIRE runs and 86-90 of 154-165 in L-BFGS are refills, whose windows also hold
the harvest and the merge and are left out here) and 64 small cells in one MD batch (1067 atoms, NVT 600 K, 1 fs,
600 steps), ms:

| | fp32 FIRE ExpCell | fp32 L-BFGS NoCell | fp64 FIRE ExpCell | fp64 L-BFGS NoCell | MD 64 cells NVT |
|---|---|---|---|---|---|
| host window (`build_graph` + `prepare_graph`) | 1.16 | 1.01 | 1.18 | 1.00 | 0.59 |
| - search (host / synchronised) | 0.46 / 0.57 | 0.39 / 0.48 | 0.46 / 0.58 | 0.39 / 0.47 | 0.26 / 0.35 |
| - determinants and inverses (`_host_cell_lin`) | 0.13 | 0.08 | 0.13 | 0.08 | cached |
| - skin reference | 0.21 | 0.19 | 0.21 | 0.18 | 0.12 |
| - `prepare_graph` | 0.18 | 0.18 | 0.19 | 0.17 | 0.18 |
| first engine call after it, synchronised | 3.66 | 1.57 | 6.55 | 2.28 | 3.43 |
| second call (graph capture), synchronised | 2.90 | 1.97 | 5.19 | 3.04 | 3.14 |
| a later call (replay), synchronised | 1.46 | 0.84 | 2.21 | 1.04 | 3.00 |
| **wall cost of a skin rebuild** (event timeline) | **4.08** | **2.40** | **7.24** | **3.14** | **1.00-1.06** |
| skin rebuilds / steps | 47 / 501 | 53 / 501 | 47 / 501 | 64 / 501 | 84 / 600 |

The host window is 25-40% of what a rebuild costs a relaxation. The rest is the engine's first call on the new list,
which runs directly (graph replay needs the second call), and the second, which captures the CUDA graph: the batch
has under 1280 atoms (`TM_GRAPH_MAX`), so a plain step replays. In the MD batch (1067 atoms) the first call is only
0.4 ms slower than a replay and the cost of a rebuild is about its host window plus that. NPT on the same batch
(job 61977375): window 1.02 ms, wall cost 1.18-1.22 ms per rebuild, 96 rebuilds per 600 steps.

The first measurement (job 61977375) labelled the refill steps as rebuilds (the relax driver merges a batch in place),
which made a rebuild look like 5.4-12.8 ms; its per-part host and synchronised times are valid and agree with the
table.

## 2-5. Attempts on the window (`ab-*.jsonl`, `ab.py`)

Every variant ran the four relaxations, the 64-cell batch in NVT and NPT and SrTiO3 135 atoms (NVT 600 K, 2 fs, 1000
steps), three timed runs per process and two processes, in the order main, branch, branch with one switch, ... and
again (job 61978202). Energies and step and rebuild counts are identical in every variant. Fastest run of six, ms:

| Variant | relax fp32 FIRE | relax fp32 L-BFGS | relax fp64 FIRE | relax fp64 L-BFGS | 64 cells NVT | 64 cells NPT | SrTiO3 135 |
|---|---|---|---|---|---|---|---|
| main | 2646 | 1794 | 3721 | 2362 | 1939 (1939-1942) | 1911 (1911-1916) | 855 |
| branch, all four | 2654 | 1804 | 3725 | 2374 | 1945 (1945-1953) | 1919 (1919-1925) | 855 |
| without the one-call search (`TM_NL_ONECALL=0`) | 2642 | 1791 | 3709 | 2360 | 1935 (1935-1940) | 1912 (1912-1917) | 853 |
| without the table reference (`TM_SKIN_TABLE=0`) | 2644 | 1801 | 3720 | 2369 | 1945 | 1918 | 857 |
| without the folded check (`TM_GRAPH_CHECK=0`) | 2648 | 1799 | 3720 | 2368 | 1943 | 1916 | 854 |
| with the search graph (`TM_NL_GRAPH=1`) | 2642 | 1805 | 3719 | 2372 | 1944 | 1918 | 858 |
| with the MD prefetch (`TM_MD_PREFETCH=1`) | 2646 | 1805 | 3732 | 2376 | 1945 | 1923 | 856 |
| all three off | 2655 | 1800 | 3735 | 2372 | 1940 | 1916 | 855 |

- **The one-call search** (avenue 2; prep, count, scan and a capacity-bounded fill launched together on kept buffers,
  one status read after the fill): 0.3-0.5% *slower* in MD (ranges apart) and 0.3-1% in the relaxations. The host
  now waits for the fill before it can do anything else; before, it allocated and launched the fill and went on while
  the GPU ran it. Its own host time rose from 0.46 to 0.57 ms (FIRE) and 0.39 to 0.50 ms (L-BFGS) (windows job
  61978202). Replaying its four launches from a CUDA graph (`TM_NL_GRAPH=1`) saves nothing measurable either. Not kept.
- **The speculative search of MD replay steps** (avenue 3; a chunk that ran out of skin is undone and its failing step
  taken again as a single step, which rebuilds: its search was launched before that step's status read): no change
  (64 cells NVT 1945 against 1945 ms). The GPU runs the search in the same place either way; only a launch latency
  could be hidden. Not kept.
- **Folded graph check and table reference** (avenues 4 and 5): see the A/B of section 2b.

### 2b. Avenues 4 and 5 alone

The branch without the one-call search, the MD prefetch and the adaptive skin (what is committed), against main and
with each of its two switches off, three rounds alternated, three runs per process, nine runs per variant
(`ab-kept-61981311.jsonl`, job 61981311; a first attempt, job 61979535, ran on a node where single runs took up to
eight times as long and was cancelled). Fastest run and median, ms:

| Variant | relax fp32 FIRE | relax fp32 L-BFGS | relax fp64 FIRE | relax fp64 L-BFGS | 64 cells NVT | 64 cells NPT | SrTiO3 135 |
|---|---|---|---|---|---|---|---|
| main | 2631 / 2663 | 1784 / 1790 | 3705 / 3722 | 2353 / 2374 | 1936 / 1938 | 1906 / 1913 | 853.3 / 855.0 |
| branch | 2623 / 2629 | 1781 / 1782 | 3694 / 3699 | 2348 / 2357 | 1933 / 1934 | 1907 / 1908 | 852.1 / 853.8 |
| `TM_SKIN_TABLE=0` | 2641 / 2681 | 1789 / 1794 | 3713 / 3733 | 2357 / 2367 | 1938 / 1940 | 1910 / 1912 | 855.3 / 856.8 |
| `TM_GRAPH_CHECK=0` | 2640 / 2657 | 1789 / 1792 | 3714 / 3719 | 2360 / 2395 | 1935 / 1937 | 1907 / 1913 | 852.4 / 854.0 |

The branch has the lowest median in all seven runs, 0.2-1.3% below main (relaxation fp32 FIRE -1.3%, fp64 FIRE
-0.6%, MD -0.1 to -0.3%), and switching either change off raises it again; in job 61978202 the same two changes
(the row without the one-call search) were also the fastest variant. The full ranges of main and the branch overlap
in five of the seven runs (main's fastest of nine runs reaches the branch's range), so the gain is small: under 1.5%,
bit-identical (the same energies, step and rebuild counts in every run). Both are kept, each behind its switch.
The rebuild window's host time falls by about 0.05 ms (skin reference 0.21 -> 0.17 ms; `prepare_graph` 0.185 -> 0.18
ms), so it stays above 1 ms for the 256-structure relaxation (1.00-1.18 ms on main).

## 6. The search at 500-5000 atoms (`windows-61977375.jsonl`)

SrTiO3 NVT 600 K, 2 fs, skin 0.5 A, synchronised search time per rebuild against the run:

| Atoms | Search, synchronised (ms) | Rebuilds / steps | ms per step | Search share of the run |
|---|---|---|---|---|
| 1080 | 0.30 | 92 / 600 | 3.26 | 1.4% |
| 2560 | 0.50 | 48 / 300 | 6.10 | 1.3% |
| 5000 | 0.66 | 34 / 200 | 11.1 | 1.0% |
| Si 512 (skin 1.0) | 0.26 | 34 / 1000 | 1.34 | 0.7% |

A cluster-pair list could at most remove part of 1-1.4% of a step; the engine needs an explicit edge list sorted by
receiver anyway. Not pursued.

## 7. The skin against size (`skin-map-systems-61977462.jsonl`)

`turbomace.md`, NVT, ms per step (median of four runs: two processes, two runs each), rebuilds in brackets:

| System | Atoms | Run | 0.5 A | 0.75 A | 1.0 A | 1.25 A | 1.5 A |
|---|---|---|---|---|---|---|---|
| SrTiO3 | 135 | 600 K, 2 fs, 1000 steps | 0.946 (135) | 0.902 (83) | 0.861 (44) | **0.822** (8) | 0.848 (1) |
| Si | 216 | 600 K, 2 fs, 1000 | 0.890 (108) | 0.864 (66) | **0.795** (4) | 0.801 (1) | 0.801 (1) |
| SrTiO3 | 320 | 600 K, 2 fs, 1000 | 1.367 (142) | 1.321 (90) | 1.303 (59) | **1.236** (1) | 1.275 (1) |
| Si | 512 | 600 K, 2 fs, 600 | 1.390 (71) | 1.353 (43) | 1.311 (16) | 1.293 (1) | **1.292** (1) |
| Si | 1000 | 600 K, 2 fs, 500 | 2.252 (60) | 2.246 (38) | 2.269 (19) | 2.204 (1) | **2.202** (1) |
| SrTiO3 | 1080 | 600 K, 2 fs, 400 | 3.229 (62) | 3.219 (40) | **3.190** (25) | 3.258 (11) | 3.222 (1) |
| 64 small cells | 1067 | 600 K, 1 fs, 600 | 3.243 (84) | **3.223** (56) | 3.226 (41) | 3.249 (32) | 3.286 (26) |
| SrTiO3 | 2560 | 600 K, 2 fs, 200 | 6.066 (31) | 6.051 (20) | 6.114 (13) | **6.006** (1) | 6.227 (1) |
| SrTiO3 | 320 | 300 K, 1 fs, 1500 | 1.242 (72) | 1.235 (38) | **1.198** (1) | 1.226 (1) | 1.263 (1) |
| Si | 1000 | 300 K, 1 fs, 800 | **2.115** (32) | 2.143 (6) | 2.124 (1) | 2.164 (1) | 2.164 (1) |
| Si, disordered | 216 | 3000 K, 1 fs, 1500 | 0.932 (202) | 0.896 (138) | 0.882 (104) | 0.878 (82) | **0.872** (69) |

SrTiO3 1080 at 1.0 A: the two runs of the second process (the first process had two runs 75-100% slow). The best
skin is the smallest that removes most rebuilds; past it a wider list costs 2-3% per 0.25 A. So the best value depends
on temperature and time step as much as on size: 1.25 A beats 1.0 A by 1.5-5% at 135-1000 atoms at 600 K and 2 fs,
and loses 0.7-2.3% where 1.0 A already removes the rebuilds (Si 216 at 600 K, SrTiO3 320 at 300 K). No rule by size
alone is faster everywhere. Near the 1024-atom limit the skins are within 1% of each other either way (Si 1000: 1.0 A
0.7% slower than 0.5 A at 600 K and 0.4% at 300 K; SrTiO3 1080 and the 64-cell batch, above the limit: 1.0 A 0.5-1%
faster than 0.5 A).

**An adaptive skin** (`TM_SKIN_ADAPT=1`, opt-in prototype, not kept): "auto" under 1024 atoms per call starts at 1.0 A
and widens the skin by 0.25 A, up to 1.5 A, at a rebuild that comes less than 50 steps after the one before (the step
counts are those of the run, so it is deterministic). Against "auto", alternated processes (`adaptive-skin-61978202.jsonl`),
ms per step, four runs each:

| Run | auto | adaptive (skin reached) |
|---|---|---|
| SrTiO3 135, 600 K | 0.862-0.875 (44) | 0.853-0.872 (7; 1.5) |
| Si 216, 600 K | 0.798-0.800 (4) | 0.797-0.799 (3; 1.25) |
| SrTiO3 320, 600 K | 1.307-1.309 (59) | 1.293-1.300 (11; 1.5) |
| Si 512, 600 K | 1.318-1.328 (16) | 1.308-1.315 (5; 1.5) |
| Si 1000, 600 K | 2.270-2.276 (19) | 2.275-2.279 (9; 1.5) |
| SrTiO3 320, 300 K | 1.198 (1) | 1.198-1.202 (1; 1.0) |
| Si 1000, 300 K | 2.115-2.117 (1) | 2.121-2.128 (1; 1.0) |
| Si disordered 216, 3000 K | 0.888-0.889 (104) | 0.879-0.889 (69; 1.5) |
| water, 64 molecules, 300 K, 0.5 fs | 1.084-1.086 (83) | **1.121-1.122** (49; 1.5) |
| Si cluster, 150 atoms | 0.673-0.692 (50) | 0.643-0.651 (28; 1.5) |
| C60 | 0.461-0.467 (4) | 0.466-0.469 (4; 1.0) |
| 8 x C60 | 1.268-1.285 (15) | 1.268-1.273 (9; 1.25) |
| SrTiO3 135 NPT | 1.162-1.194 (56) | 1.128-1.137 (15; 1.5) |
| Si 512 NPT | 1.617-1.624 (25) | 1.566-1.569 (4; 1.5) |
| SrTiO3 135 fp64 | 1.185-1.210 (44) | 1.193-1.205 (7; 1.5) |
| Si 216 fp64 | 1.106 (4) | 1.100-1.101 (3; 1.25) |

It gains 1-5% where rebuilds are frequent (clusters, NPT, crystals at 600 K) and loses 3.5% on liquid water (its
wider list costs more than the rebuilds it saves) and up to 0.5% elsewhere, and it changes results at rounding level.
Not kept; the patch is in the round's notes.

## 8. Systems round 1 did not measure: "auto" against 0.5 A (`skin-map-systems-61977462.jsonl`)

ms per step (or per relaxation step), four runs each, rebuilds in brackets:

| Run | Atoms | 0.5 A | auto (1.0 A) |
|---|---|---|---|
| liquid water, 300 K, 0.5 fs, 2000 steps (after 2000 steps of equilibration) | 192 | 1.096-1.109 (189) | 1.074-1.075 (83) |
| liquid water, 300 K, 0.5 fs, 1000 steps | 648 | 2.399-2.400 (108) | 2.390-2.394 (48) |
| Si cluster (no periodicity), 600 K, 2 fs | 150 | 0.702-0.726 (114) | 0.655-0.667 (50) |
| C60 molecule, 600 K, 1 fs | 60 | 0.513-0.536 (58) | 0.455-0.459 (4) |
| 8 C60 molecules, 600 K, 1 fs | 480 | 1.306-1.309 (81) | 1.266-1.268 (15) |
| SrTiO3 NPT (CRescale), 600 K, 2 fs | 135 | 1.317-1.358 (136) | 1.154-1.178 (56) |
| SrTiO3 NPT | 320 | 1.657-1.674 (143) | 1.548-1.555 (60) |
| Si NPT | 512 | 1.678-1.756 (68) | 1.607-1.625 (25) |
| SrTiO3 fp64, NVT 600 K | 135 | 1.236-1.273 (135) | 1.181-1.193 (44) |
| Si fp64 | 216 | 1.172-1.194 (108; one run 2.00) | 1.101-1.105 (4) |
| SrTiO3 fp64 | 320 | 2.115-2.116 (142) | 2.072-2.074 (59) |
| relaxation SrTiO3 320, rattled 0.3 A, FIRE + ExpCell, fmax 0.005, 445 steps, fp32 | 320 | 2.747-2.769 (11) | 2.724-2.746 (5) |
| the same in fp64 | 320 | 3.061-3.081 (11) | **3.081-3.101** (5) |
| relaxation Si 216, rattled 0.4 A, FIRE, fmax 0.002, 363 steps | 216 | 2.746-3.322 (18) | 2.707-2.712 (9) |
| relaxation Si 512, rattled 0.3 A, L-BFGS, fmax 0.005, 42 steps | 512 | 3.605-3.611 (8) | 3.548-3.555 (5) |
| relaxation of 64 cells (1067 atoms: 0.5 A either way), FIRE, 1001 steps | 1067 | 3.038-3.045 (129) | 3.032-3.041 (129) |

"auto" is faster in every MD run, by 0.3% (648 water atoms) to 12% (C60). One run is slower: the long fp64 relaxation of
320 atoms, by 0.6% (ranges just apart), where the wider list saved only 6 rebuilds in 445 steps. Its fp32 twin is
0.8% faster. A rule that gives that one case 0.5 A (relaxation, fp64, 256-1023 atoms) would rest on one 0.6% point and
make the fp32 case and the shorter relaxations of round 1 no faster; the rule is unchanged and the case is recorded.

## 9. The CPU (`cpu-skin-61977467.jsonl`)

`turbomace.md` on 16 cores of a Xeon 8360Y, NVT 600 K, 2 fs, ms per step, four runs each (two processes of two):

| Run | 0.5 A | 0.75 A | 1.0 A |
|---|---|---|---|
| Si 64 fp64, 400 steps | 4.11-4.26 (37) | 4.09-4.23 (20) | 4.04-4.15 (1) |
| Si 216 fp64, 250 steps | 10.57-11.07 (26) | 10.64-10.93 (16) | 10.57-10.77 (1) |
| SrTiO3 1080 fp64, 100 steps | 74.4-78.5 (15) | 75.2-79.3 (10) | 75.3-79.9 (5) |
| Si 216 fp32 | 6.81-7.10 (26) | 6.81-7.07 (16) | 6.66-6.95 (1) |
| SrTiO3 1080 fp32 | 43.4-44.4 (15) | 43.3-44.5 (10) | 43.7-44.2 (5) |

The ranges overlap everywhere: 1.0 A is 1-2.5% faster at 64-216 atoms within each process and 0-2% slower at 1080 in
fp64. A CPU step is dominated by the pairs, so a rebuild saved is worth about as much as the wider list costs. The rule
keeps 0.5 A on the CPU.
