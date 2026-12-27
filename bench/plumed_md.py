"""What a PLUMED bias costs an MD or PIMD run end to end (#853, #851).

In classical MD each structure is a periodic water box (``--molecules`` waters at about 1 g/cm^3) run with ``MD`` at fixed cell
(NVT, Langevin). The per-step time is the difference between a long and a short ``run`` of the same configuration
divided by the extra steps, after a discarded warm-up run, so setup (PLUMED's contexts, graph capture) is left
out. The variants:

* ``none``: no bias, with the driver's default speculation (several steps per host sync on CUDA);
* ``eager``: no bias, one host sync per step (``TM_MD_SYNC=1``): what a host bias forces, without the bias;
* ``device``: :class:`turbomace.constraints.Hookean` on the first O-H pair, active above the target distance
  only (any constraint also takes one sync per step);
* ``native``: a two-sided harmonic O-H restraint matching PLUMED, using the packed device CV with graph replay;
* ``plumed``: ``MD.run(bias=PlumedBias(...))`` with DISTANCE + RESTRAINT on the same O-H distance, no output;
* ``plumed-cpp``: the same PLUMED input through the optional C++ host interface (opt-in);
* ``print`` and ``sparse``: output the distance and the bias every step or every 100 steps.
* ``metad``: ``plumed`` plus a direct well-tempered METAD on the distance (PACE=10);
* ``history``: the same METAD continued from 10,000 hills, summed directly at every step (opt-in);
* ``energy``: a passthrough input whose restraint acts on the potential energy (``ENERGY``), which scales the model's
  forces by 1.01, so PLUMED has to wait for them (opt-in).

``--ensemble npt`` adds a barostat (stochastic cell rescaling), which also reads the bias's virial. PLUMED runs on one
thread (``PLUMED_NUM_THREADS=1``). Supply ``--beads 1 8 32`` for PIMD (PILE, 0.25 fs, centroid barostat in NPT).
The PIMD ``device`` control is a DistanceRestraint, and ``native`` uses the same native CV as MD on centroids.
Use ``--checkpoint-interval`` to include checkpoint writes and ``--profile`` for an extra instrumented run.
Use ``--trace-dir DIR`` to trace a separate run of up to five steps with the PyTorch profiler.
Throughput uses the entire long run. Signed setup and step estimates can be noisy for short runs.
Process RSS is the cumulative high-water mark through each case. GPU peaks cover the torch allocator only.

    python -m bench.plumed_md --model MACE-OFF23_small.tmace --device cuda --structures 1 8 32 \\
        --output bench/results/plumed-md.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

VARIANTS = ("none", "eager", "device", "native", "plumed", "print", "metad")
OPT_IN = ("plumed-cpp", "history", "energy", "sparse")
AT, KAPPA, T, DT = 0.96, 20.0, 300.0, 0.5
HILLS = 10_000


def _input(d, variant):
    text = f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2\nr: RESTRAINT ARG=d AT={AT} KAPPA={KAPPA}\n"
    if variant in ("print", "sparse"):
        stride = 1 if variant == "print" else 100
        text += f"PRINT ARG=d,r.bias STRIDE={stride} FILE={d}/COLVAR\n"
    if variant in ("metad", "history"):
        text += f"m: METAD ARG=d SIGMA=0.02 HEIGHT=0.005 PACE=10 BIASFACTOR=8 TEMP={T} FILE={d}/HILLS\n"
    if variant == "energy":
        text = "UNITS LENGTH=A ENERGY=eV TIME=fs\ne: ENERGY\nr: RESTRAINT ARG=e AT=0 KAPPA=0 SLOPE=0.01\n"
    d.mkdir(parents=True, exist_ok=True)
    if variant == "history":
        text = "RESTART\n" + text
        # hills this low leave the dynamics alone
        rows = "".join(f"{10 * i} {AT + 0.05 * math.sin(i):.6f} 0.02 1e-6 8\n" for i in range(1, HILLS + 1))
        (d / "HILLS").write_text("#! FIELDS time d sigma_d height biasf\n#! SET multivariate false\n"
                                 "#! SET kerneltype gaussian\n" + rows)
    p = d / "plumed.dat"
    p.write_text(text)
    return p


def _validate(variant, steps, short, repeats, beads, checkpoint_interval):
    if not 0 <= short < steps or repeats < 1 or checkpoint_interval < 0 or beads < 0:
        raise ValueError("require 0 <= short < steps, positive repeats and nonnegative beads and checkpoint interval")
    if checkpoint_interval and not beads:
        raise ValueError("checkpoint cost requires PIMD (--beads)")
    if variant == "energy" and beads > 1:
        raise ValueError("ENERGY needs classical MD or one bead")


def _restraint(variant, beads):
    if variant in ("none", "eager", "energy"):
        return None
    return "upper-only" if variant == "device" and not beads else "two-sided"


def _bias(variant, n, root, beads):
    from turbomace.pimd import DistanceRestraint, NativeCentroidBias, PlumedBias

    if variant in ("none", "eager"):
        return None
    if variant == "device":
        return DistanceRestraint(0, 1, AT, KAPPA, pbc=True) if beads else None
    if variant == "native":
        from turbomace.cv import Distance
        from turbomace.md import NativeBias, Restraint

        spec = NativeBias(Restraint(Distance(0, 1), AT, KAPPA))
        return NativeCentroidBias(spec) if beads else spec
    return PlumedBias(
        [_input(root / f"s{i}", variant) for i in range(n)],
        backend="native" if variant == "plumed-cpp" else "python",
        policy="passthrough" if variant in ("history", "energy") else "managed",
    )


def _check_finished(results, n, steps, variant):
    if len(results) != n:
        raise RuntimeError(f"{variant} returned {len(results)} of {n} structures")
    for i, r in enumerate(results):
        if r.failed or r.steps != steps or getattr(r, "stopped", False):
            raise RuntimeError(f"{variant} structure {i} stopped at step {r.steps} of {steps}")


def _run(tm, structures, variant, steps, root, ensemble="nvt", *, beads=0, checkpoint_interval=0,
         device="cpu", profile=False):
    from bench.pimd import _sync
    from turbomace.constraints import Hookean
    from turbomace.md import MD, NPT, NVT, CRescale, Langevin
    from turbomace.pimd import PILE, CentroidBarostat, pimd

    bias = _bias(variant, len(structures), root, beads)
    run = dict(steps=steps, temperature=T, bias=bias, return_stats=profile)
    if beads:
        run.update(beads=beads, timestep=0.25, log_interval=max(steps, 1), seed=1, thermostat=PILE(tau=100.0))
        if ensemble == "npt":
            run["barostat"] = CentroidBarostat(pressure=0.0)
        if checkpoint_interval:
            run.update(checkpoint_dir=root / "checkpoint", checkpoint_interval=checkpoint_interval)
    else:
        barostat = CRescale(pressure=0.0, compressibility=0.46, tau=1000)
        kw = dict(ensemble=NVT(Langevin(0.01)) if ensemble == "nvt" else NPT(Langevin(0.01), barostat),
                  timestep=DT, log_interval=max(steps, 1), seed=1)
        if variant == "device":
            kw["constraints"] = Hookean(0, 1, k=KAPPA, rt=AT)
    _sync(device)
    t0 = time.perf_counter()
    result = pimd(structures, tm, **run) if beads else MD(tm, **kw).run(structures, **run)
    _sync(device)
    elapsed = time.perf_counter() - t0
    if profile:
        result, stats = result
    _check_finished(result, len(structures), steps, variant)
    if not profile:
        return elapsed
    counters = ("steps", "host_syncs", "rebuilds", "force_retries", "force_batches", "oom_retries",
                "chunks", "graph_chunks", "replays", "replayed_steps", "times")
    return {key: getattr(stats, key) for key in counters if hasattr(stats, key)}


def _trace_totals(events):
    """Count only copies and synchronization calls actually present in a Kineto trace."""
    copies, waits = {}, {}
    for event in events:
        category = event.get("cat")
        name = event.get("name", "")
        if category == "gpu_memcpy":
            size = event.get("args", {}).get("bytes")
            if isinstance(size, int):
                copies[name] = copies.get(name, 0) + size
        elif category in ("cuda_runtime", "cuda_driver") and "Synchronize" in name and "dur" in event:
            waits[name] = waits.get(name, 0.) + event["dur"]
    return {"copy_bytes": copies, "synchronize_us": waits}


def _trace(one, directory, row, steps):
    import torch

    activity = torch.profiler.ProfilerActivity
    activities = [activity.CPU]
    if row["device"] == "cuda":
        activities.append(activity.CUDA)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filename = "{device}-{driver}-S{structures}-P{beads}-{variant}.json".format(**row)
    path = directory / filename
    with torch.profiler.profile(activities=activities) as trace:
        with torch.profiler.record_function("plumed-md-" + row["variant"]):
            one(steps)
    trace.export_chrome_trace(str(path))
    return dict(path=str(path), steps=steps, **_trace_totals(json.loads(path.read_text())["traceEvents"]))


def measure(tm, structures, variant, steps, short, repeats, ensemble="nvt", *, beads=0,
            checkpoint_interval=0, device="cpu", profile=False, trace_dir=None):
    """Pair short and long runs. Keep signed fit parameters so noisy measurements are visible."""
    import torch
    from bench.suite import _peak_rss_bytes

    _validate(variant, steps, short, repeats, beads, checkpoint_interval)

    def one(count, diagnostic=False):
        with tempfile.TemporaryDirectory() as tmp:
            return _run(tm, structures, variant, count, Path(tmp), ensemble, beads=beads,
                        checkpoint_interval=checkpoint_interval, device=device, profile=diagnostic)

    key = "TM_PIMD_SYNC" if beads else "TM_MD_SYNC"
    previous = os.environ.get(key)
    if variant == "eager":
        os.environ[key] = "1"
    try:
        one(short)  # discard kernel compilation and first allocation
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        timings = [(one(short), one(steps)) for _ in range(repeats)]
        per_step = [(long - brief) / (steps - short) for brief, long in timings]
        wall = statistics.median(t[1] for t in timings)
        atoms = sum(map(len, structures))
        row = dict(variant=variant, device=device, driver="pimd" if beads else "md", structures=len(structures),
                   atoms=atoms, beads=beads or 1, seconds_short_long=timings, wall_s=wall,
                   distance_restraint=_restraint(variant, beads),
                   step_ms=1e3 * statistics.median(per_step), step_ms_range=[1e3 * min(per_step), 1e3 * max(per_step)],
                   setup_fit_ms=1e3 * statistics.median(t[0] - short * dt for t, dt in zip(timings, per_step)),
                   atom_steps_per_s=atoms * steps / wall, bead_atom_steps_per_s=atoms * (beads or 1) * steps / wall,
                   process_peak_rss_bytes=_peak_rss_bytes(),
                   peak_torch_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)
        if profile:
            row["diagnostics"] = one(steps, diagnostic=True)
        if trace_dir is not None:
            row["trace"] = _trace(one, trace_dir, row, min(5, steps))
        return row
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="compiled .tmace program or trusted local .model checkpoint")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--device", nargs="+", default=["cpu"], choices=["cpu", "cuda"])
    p.add_argument("--structures", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--molecules", type=int, default=32)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=(*VARIANTS, *OPT_IN))
    p.add_argument("--ensemble", default="nvt", choices=["nvt", "npt"])
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--short", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--beads", type=int, nargs="+", help="PIMD bead counts (omit for classical MD)")
    p.add_argument("--checkpoint-interval", type=int, default=0, help="PIMD checkpoint stride, 0 disables writes")
    p.add_argument("--profile", action="store_true", help="separate run with return_stats=True")
    p.add_argument("--trace-dir", help="export a separate Chrome trace per case for up to five steps")
    p.add_argument("--output")
    a = p.parse_args(argv)
    if min(a.molecules, *a.structures, *(a.beads or [1])) <= 0:
        p.error("positive bead, structure and molecule counts required")
    for variant in a.variants:
        for beads in a.beads or [0]:
            try:
                _validate(variant, a.steps, a.short, a.repeats, beads, a.checkpoint_interval)
            except ValueError as exc:
                p.error(str(exc))
    os.environ["PLUMED_NUM_THREADS"] = "1"
    import torch

    from bench.pimd import water_box
    from turbomace import load

    meta = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or
            platform.machine(), "threads": torch.get_num_threads(), "model": os.path.basename(a.model),
            "precision": a.precision, "molecules": a.molecules, "steps": [a.short, a.steps], "ensemble": a.ensemble,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "plumed_threads": 1, "repeats": a.repeats, "timestep_fs": 0.25 if a.beads else DT,
            "checkpoint_interval": a.checkpoint_interval, "temperature_K": T,
            "sync": os.getenv("TM_PIMD_SYNC" if a.beads else "TM_MD_SYNC")}
    try:
        from turbomace.pimd.plumed import _binding_version

        meta["plumed_binding"] = _binding_version()
    except Exception:  # noqa: BLE001 - only recorded
        pass
    external = set(a.variants) - {"none", "eager", "device", "native"}
    if external:
        with tempfile.TemporaryDirectory() as tmp:
            probe = _bias(sorted(external)[0], 1, Path(tmp), 0)
            probe.describe()
            meta["plumed"] = probe.versions
    model = a.model
    if Path(model).suffix == ".model":
        from turbomace.export import export_model_file
        model = export_model_file(model)
    rows = []
    for device in a.device:
        tm = load(model, device=device, precision=a.precision)
        for n in a.structures:
            structures = [water_box(a.molecules, seed=s) for s in range(n)]
            for beads in a.beads or [0]:
                cases = [measure(tm, structures, variant, a.steps, a.short, a.repeats, a.ensemble,
                                 beads=beads, checkpoint_interval=a.checkpoint_interval, device=device,
                                 profile=a.profile, trace_dir=a.trace_dir) for variant in a.variants]
                base = next((r["step_ms"] for r in cases if r["variant"] == "none"), None)
                for r in cases:
                    r["over_none_us"] = None if base is None else 1e3 * (r["step_ms"] - base)
                    rows.append(r)
                    lo, hi = r["step_ms_range"]
                    print(f"{device:4s} {r['driver']:4s} P={r['beads']:3d} S={n:3d} {r['variant']:11s} "
                          f"{r['step_ms']:8.3f} ms/step (range {lo:.3f}-{hi:.3f}) "
                          f"{r['wall_s']:.3f} s total {r['bead_atom_steps_per_s']:.0f} bead-atom-steps/s"
                          + (f" ({r['distance_restraint']} restraint)" if r['distance_restraint'] else ""), flush=True)
    if a.output:
        import turbomace._core as core
        from bench.suite import _runtime_metadata

        meta["runtime"] = {d: _runtime_metadata(torch, core, d) for d in a.device}
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
