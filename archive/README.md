# Archive

Frozen experiment output, one-off drivers and superseded reports, kept for the record.
Nothing here is maintained, imported, tested or run by CI. Paths inside these files are the
ones they had when they were written (for example `build/corr/`, `bench/plan/`, `logs/`),
so scripts here will not run as they are. Do not edit the contents; add new current results
under `bench/baselines/<set>/` instead.

The files were moved here with `git mv` in the November 2026 repository cleanup, so
`git log --follow <file>` shows their history at the old path.

| Folder or file | Old path | What it is | From |
|---|---|---|---|
| `ab-experiments/` | `build/{corr,dens,emb,nl,review}/` | A/B drivers and logs of the #23 kernel work: correlation-4 symmetric contraction (`corr`), density blocks (`dens`), joint embedding (`emb`), NonLinear gate fusion (`nl`) and the review re-measurements (`review`) | 3 Nov 2026 |
| `logs/` | `logs/`, `log.lammps` | Probe scripts and logs of the plan-2026-11 benchmark campaign (Symmetrix capacity probes, LAMMPS inputs, summaries) | 3 Nov 2026 |
| `bench-plan-2026-11/` | `bench/plan/` | One-off drivers of the plan-2026-11 benchmark campaign: numbered and rerun shell drivers (`c1_*`, `g1_*`, `k_*`, `r2_*`, `run_*`, `p*.sh`, `t1.sh`, ...), per-case workers (`cpu_case.py`, `md_case.py`, `probe.py`, `fill.py`, ...), the summarisers (`summarize.py`, `summ.py`, `summarize_g1.py`), plotting and duplicate environment scripts, and the reference arrays in `ref/`. The maintained harness (`common.py`, `drv.py`, `kernels.py`, `records.py`) stays in `bench/plan/`; its environment scripts are in `scripts/cluster/envs/`. Reports: `bench/baselines/plan-2026-11/REPORT-*.md` | 3-4 Nov 2026 |
| `cpu-vs-sx/` | `bench/cpu_vs_sx/`, `CPU-SPEEDUP.md` | CPU TurboMACE versus Symmetrix-XL 0.1.1 study (branch `cpu-vs-sx`): A/B and profiling scripts, raw records and the report `CPU-SPEEDUP.md` | 3-4 Nov 2026 |
| `PERF_NOTES-2026-10.md` | `PERF_NOTES.md` | Performance lab notebook: profiles, results and what did not work, from the first CUDA build to the #23 kernel work | 27 Oct - 5 Nov 2026 |
| `reports/` | `docs/workflow/{benchmark-plan,validation-2026-10-28,dispersion-validation,metal-parity,consolidation}.md`, `docs/workflow/validation-2026-10-28.json` | Dated reports and internal plans that were part of the old documentation: the plan-2026-11 benchmark plan, the 28 October 2026 validation follow-up and its JSON record, the D3/D4 dispersion migration validation, the Metal parity notes and the `ls_dev` consolidation report. The user documentation keeps only the current contracts (`docs/accuracy.md`) | 28 Oct - 5 Nov 2026 |
| `consolidation-2026-11-history/` | `bench/baselines/consolidation-2026-11/history/` | Earlier runs of the `ls_dev` consolidation benchmark (`6f03825/`, including `first-pass/`, and `1e1f8bd/`); the final results stay in `bench/baselines/consolidation-2026-11/` | 5 Nov 2026 |
| `cpu-conv-tiles/` | none (written here for #316) | Stand-alone prototype of the edge-tiled forward kernel of the CPU convolution: the present per-edge kernel extracted from main c6f5b6b against kernels that keep the accumulators in registers across 4-16 edges of a node and evaluate the spline weights in the kernel; its numbers, the go decision and the design for the engine are in its `README.md` | 14 Nov 2026 |

The Symmetrix model cache that `bench-plan-2026-11/cpu_case.py` writes to `sxcache/` is
regenerable and git-ignored.
