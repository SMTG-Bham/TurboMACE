# Test experimental HIP execution modes

The default HIP engine uses eager execution and generic kernels. The following opt-ins produced correct outputs in scoped MI210 tests. Replay gave at most a 1% gain across the tested sizes. Radeon and wave32 remain unqualified. See [Run on AMD GPUs with HIP](hip.md) for supported inference and the [MI210 measurement notes](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/AMD_PLAN.md#runtime-preparation-on-the-mi210-20-november-2026) for test conditions. The MI210 tests passed for fp64 and fp32, each with exact and spline radials. Generated add was 2.8–3.2% slower in the measured cases. Peak-memory qualification remains pending.

## Try a generated node-add kernel

Set `TM_HIP_RTC_ADD=1` and point `TM_HIP_RTC_LIBRARY` to the absolute path of the pinned HIPRTC provider. An optional absolute `TM_HIP_RTC_CACHE` directory persists compiled code across processes. `TM_JIT=0` disables this path. Only the forward node-add operation is specialised.

Check `model.engine.memory_report()["rtc_add_launches"]` after running a model containing the operation. Compare outputs with the default engine. A successful call can use a generic fallback, so a positive launch count is necessary to demonstrate coverage. The provider and its required embedded compilation inputs must stay fixed over a run.

## Test graph replay

`TM_HIP_EXPERIMENTAL_GRAPH=1` enables an experimental replay path for untiled inference without halos, per-atom virials, node inputs, profiling or HIPRTC add. `TM_GRAPH=0` disables it. The first eligible call warms resources. Other schedules use eager execution. Check `experimental_graph_captures` and `experimental_graph_replays` in `memory_report()` and compare changing geometry against eager results. A graph launch failure propagates to the caller.

## Check batched bead forces

Run this qualification tool on an AMD GPU with a local H/O model and a new output directory.

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --output hip-pimd
```

The runner compares HIP bead energies and forces with CPU fp64 and records throughput and peak engine-owned device memory. `--device cpu` exercises the reference check. The public PIMD driver remains unavailable for HIP. See the [hardware qualification scripts](https://github.com/SMTG-Bham/TurboMACE/tree/main/scripts/hip).
