# MD step graphs for NpT and stateful components, relaxation refills and rebuild calls (#503)

- **Hardware:** one A100-SXM4-80GB on an Ice Lake node of BlueBEAR (8 cores), 24-25 November 2026.
- **Code:** branch `cuda-md-graphs-503` on main `e96bb84b` with the changes of `3125e34f` and `e550767f` in the
  working tree (job 62891252 also has the `TM_GRAPH_FIRST` engine switch, `graph-first-rejected.patch`, reverted
  after it; jobs 62874742 and 62881551 an earlier state of it, which never triggered).
- **Model and systems:** MACE-OMAT-0 medium. MD: rattled SrTiO3 (`bench.plan.probe.perovskite`), fp32, 600 K, 2 fs,
  2000 steps after a 300-step warm-up, log every 100 steps. Relaxation: `bench.plan.drv.relax_set(256)`, `ExpCell`,
  fmax 0.05 eV/A, 500 steps.
- **PyTorch:** job 62891252 ran the module's PyTorch 2.7.1 (recorded in every line). Jobs 62874742 and 62881551
  overwrote `PYTHONPATH` and ran the 2.15 that pip had put in the venv; their records are the refill profile, the
  refill-cost sweep, the launch bounds and the memory check, none of which compare the two PyTorch builds.
- **Scripts:** `mdsmall.py` (MD, configurations interleaved round by round in one process), `relax256.py`
  (relaxation; `MAXATOMS` sets the batch budget), `refillprof.py` (host time of the refill pieces, the evaluations
  and engine calls after a rebuild, synchronised), `gbound.py` (the two launch bounds), job scripts `jfinal.sh`,
  `jall2.sh`, `jall3.sh`, `j2.sh`. Paths are replaced by `<project>`, `<worktree>`, `<account>`.

## Step graphs with a moving cell, component state and Monte-Carlo chunks (`md-62891252.jsonl`)

`off`: `TM_MD_GRAPH_NPT=0 TM_MD_GRAPH_STATE=0 TM_MD_MC_CHUNKS=0` (main's behaviour); `on`: the defaults. Milliseconds
per MD step, three interleaved rounds (median), and whether the final energy, positions and cell agree bit for bit.

| Atoms | Ensemble | off | on | Change | Same bits | Syncs off -> on |
|---|---|---|---|---|---|---|
| 135 | NVT Langevin (control) | 0.873 | 0.873 | 0.0% | yes | 469 -> 469 |
| 135 | Langevin + CRescale | 1.161 | 0.952 | -18.0% | yes | 497 -> 497 |
| 135 | Langevin + MonteCarloBarostat (every 25 steps) | 1.247 | 1.007 | -19.3% | yes | 2001 -> 563 |
| 135 | Langevin + LangevinPiston | 1.331 | 1.018 | -23.5% | yes | 494 -> 494 |
| 135 | NoseHooverChain | 5.031 | 1.442 | -71.3% | yes | 510 -> 510 |
| 135 | NoseHooverChain + CRescale | 5.525 | 1.549 | -72.0% | yes | 503 -> 503 |
| 1080 | NVT Langevin (control) | 3.227 | 3.227 | 0.0% | yes | 1277 -> 1277 |
| 1080 | Langevin + CRescale | 3.374 | 3.224 | -4.5% | yes | 1268 -> 1268 |
| 1080 | Langevin + MonteCarloBarostat | 3.563 | 3.429 | -3.7% | yes | 2001 -> 1313 |
| 1080 | Langevin + LangevinPiston | 3.434 | 3.283 | -4.4% | yes | 1291 -> 1291 |
| 1080 | NoseHooverChain | 5.220 | 3.683 | -29.4% | yes | 1289 -> 1289 |
| 1080 | NoseHooverChain + CRescale | 5.763 | 3.759 | -34.8% | yes | 1285 -> 1285 |

## Relaxation

- **Refill window** (`prof-62881551.jsonl`, default budget, about 4000 atoms per batch; ms, median): FIRE fp32 21
  refills and 149 rebuilds per 500 steps: stash 0.44, merge 0.57, rebuild search 0.87, first engine call on the new
  list 4.39 (second 3.63, replay 1.41); L-BFGS fp32 18 refills, 137 rebuilds: stash 0.44, merge 0.81, search 0.87,
  first call 4.30 (second 1.98, replay 1.21). A refill step is about 7 ms today (it was 15 ms before the
  `refill-auto` work, which also cut the refills from 81-95 to 18-21 per run); what is left is the first engine call
  of the new list, which every skin rebuild pays too.
- **Refill cost model** (`sweep-62874742.jsonl`, `TM_REFILL_COST=refill,rebuild` ms, structure steps per second,
  median of 3): FIRE 2/2: 8376, 4/4 (default): 8371, 8/4: 8350, 12/4: 8342, 16/8: 8294; L-BFGS 2/2: 4011,
  4/4: 4017, 8/4: 4007, 12/4: 3995, 16/8: 3993. Every period is within 1.1% of the default: no constant changes.
- **Capture on the first call after a rebuild** (`TM_GRAPH_FIRST=1`, `graph-first-rejected.patch`; `first-62891252.jsonl`,
  separate processes alternated, 3 rounds): FIRE 8506 -> 8546 and 6044 -> 6037 (1024-atom batches, under
  `TM_GRAPH_MAX`), L-BFGS 3805 -> 3794 and 3104 -> 3107: within 0.5%, the same results. Profile (`prof-62891252.jsonl`,
  L-BFGS, 1024-atom batches): the first call costs 3.08 ms running directly and 3.01 ms capturing, the second 1.62
  (capture) -> 1.49 ms (replay), a replay 1.21 ms. Capturing costs what running directly does, so nothing is won;
  not kept. A graph update when only the edge count changes already happens: a new list marks the executable graph
  stale and the next capture updates it in place (`cudaGraphExecUpdate`), so taking `Ne` out of the key changes nothing.

## Launch bounds (`gbound-62874742.jsonl`)

- The `randn` launch inside the pre graph costs 1.32-1.49 us more than a one-element add (64, 135 and 1080 atoms);
  folding it into `k_md_pre` could save at most that, 0.2% of a 0.56-0.87 ms step at 64-135 atoms. Not built.
- One graph launch less (post graph merged with the next pre graph): 1.85-2.76 us per step, 0.3-0.5%. Not built.

## `_BYTES_PER_ATOM` (`mem-62874742.json`, `bench.memory_breakdown`)

The engine's buffers take 65.8-70.5 KB per atom in fp32 and 125-132 KB in fp64 on SrTiO3 of 1080-20480 atoms (74
edges per atom). The constants (0.3 MB and 1.2 MB per atom, from batched relaxation of mixed small structures with
their per-structure overhead, job 61295275) keep a wide margin; in fp32 the 131072-atom cap binds first on an
A100-80. Unchanged.
