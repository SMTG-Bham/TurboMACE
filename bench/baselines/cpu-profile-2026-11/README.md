# CPU per-op profile of main (#284)

Engine time record (`Engine.set_profiling` / `profile()`) of main at 43d2fdf plus the record itself, on one
exclusive Ice Lake node (Xeon 8360Y, BlueBEAR `bear-pg0207u38a`, job 61593843), one socket pinned
(`numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores OMP_PROC_BIND=close`), `TM_ISA` default (v4).
MACE-OMAT-0 medium (`omat.tmace`), cubic SrTiO3 n x n x n supercells (40, 320, 1080, 10985 atoms, rattled
0.02 A, seed 1), energy + forces + virial, `compute_graph` on a cached graph, fp32 and fp64, 1 and 16 threads.

- `tables.md`: the tables (per-call medians over 50 / 20 / 10 / 4 profiled calls by size): wall time and
  coverage, every op's forward and backward time grouped by op kind, the stages outside the ops, the first
  call's graph build and spline-table preparation, and the conv split of a `TURBOMACE_PROFILE_CONV=ON` build.
- `profiles.jsonl`: one record per case and build (`tag` `main`: normal build; `profconv`: conv-split build),
  with per-op times by op index, unprofiled timing of the same process, the first call and provenance.
- `timing-off.jsonl`: the interleaved base (main) against candidate (this branch, profiling off) timing of
  the same job, 3 rounds (`cpu_case_bench.py` RESULT lines).
- `profile_cases.py`, `tables.py`: the scripts that made them (run with the worktree's venv python; the
  first imports the SrTiO3 builder from the project's `scratch/2026-11/supervisor/cpu_case_bench.py`).

Coverage: the recorded stages and ops are 99.2-100% of the call timed in Python (minimum over calls 98.9%,
fp32 40 atoms 16 threads) and 99.999-100% of the engine's own call time; the rest is the Python front end
(0.02-0.08 ms per call). The conv split build perturbs the conv backward by 7-26% (forward 0-22%, mostly
under 4%); read its parts as shares, not absolute times.
