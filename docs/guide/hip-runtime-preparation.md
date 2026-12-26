# Test experimental HIP execution modes

The default HIP engine uses eager execution and generic kernels. The following opt-ins produced correct outputs in scoped MI210 tests. Replay gave at most a 1% gain across the tested sizes. Radeon and wave32 remain unqualified. See [Run on AMD GPUs with HIP](hip.md) for supported inference and the [MI210 measurement notes](https://github.com/SMTG-Bham/TurboMACE/issues/209#issuecomment-7550407168) for test conditions. The MI210 tests passed for fp64 and fp32, each with exact and spline radials. Generated add was 2.8–3.2% slower in the measured cases. Peak-memory qualification remains pending.

## Try a generated node-add kernel

Set `TM_HIP_RTC_ADD=1` and point `TM_HIP_RTC_LIBRARY` to the absolute path of the pinned HIPRTC provider. An optional absolute `TM_HIP_RTC_CACHE` directory persists compiled code across processes. `TM_JIT=0` disables this path. Only the forward node-add operation is specialised.

Check `model.engine.memory_report()["rtc_add_launches"]` after running a model containing the operation. Compare outputs with the default engine. A successful call can use a generic fallback, so a positive launch count is necessary to demonstrate coverage. The provider and its required embedded compilation inputs must stay fixed over a run.

## Test graph replay

`TM_HIP_EXPERIMENTAL_GRAPH=1` enables an experimental replay path for untiled inference without polar ops, halos, per-atom virials, node inputs, profiling or HIPRTC add. `TM_GRAPH=0` disables it. The first eligible call warms resources. Other schedules use eager execution. Check `experimental_graph_captures` and `experimental_graph_replays` in `memory_report()` and compare changing geometry against eager results. A graph launch failure propagates to the caller.

## Check batched bead forces

Run this qualification tool on an AMD GPU with a local H/O model and a new output directory.

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --output hip-pimd
```

The runner compares HIP bead energies and forces with CPU fp64 and records throughput and peak engine-owned device memory. `--device cpu` exercises the reference check. Add `--resident` to exercise the shared sampler as well.

For experimental sampling, set `TM_HIP_PIMD=1` and pass a model loaded on
`hip:0` to [pimd](pimd.md). This requires ROCm PyTorch and a HIP build with
caller streams, prepared graphs and device neighbour search. Use one card and
a single-head short-range model without dispersion. The sampler uses eager
propagation and synchronises each step by default. A failed allocation splits
a force call between whole bead systems. Multi-device PIMD remains disabled
for HIP. AMD qualification is pending (#269).

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --resident --output hip-pimd-resident
python -m pytest -m hip tests/backends/hip/test_hip_pimd.py
```

The resident check uses four beads and two walkers. It compares full batches,
one bead system per call and a checkpoint restart against a seeded CPU run.
The report includes centroid forces, kinetic estimators, trajectory and
momentum errors, full-call wall times, bead-atom steps/s and peak memory.
These short tests check execution and parity. They leave long-run sampling
statistics and performance qualification to separate measurements.

The i-PI socket client uses the ASE calculator and accepts `--device hip:0`
independently of the sampler switch. To check the socket against an installed
i-PI executable, set `TM_IPI` to its path and `TM_PIMD_MODEL` to a water
program, then run
`python -m pytest -m hip tests/pimd/test_pimd_ipi.py -k client_serves`.
