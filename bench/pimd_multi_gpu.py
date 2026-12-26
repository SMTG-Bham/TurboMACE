"""Path-integral walkers or shared bead forces on one CUDA device against a ``MultiGPU`` pool: throughput, scaling and memory.

Use ``--split-beads`` to measure one ring on several devices (default: 32 beads of 64, 128 and 256 waters).
With ``--walkers 4 --exchange-interval 10``, share the force calculations of one exchange ladder.

Every case runs ``W`` water walkers (``P`` beads each, liquid density, ``bench.pimd.water_box`` with
another seed per walker, keeping boxes whose walkers survive a warm-up) for the same number of steps, first all on
``cuda:0`` and then split over the pool's devices by bead-atom count. Each timing is the best of ``--repeat`` runs
after a warm-up run of the same walkers on
every device. Per-walker centroid-virial kinetic energies of the two runs are compared (same structure IDs and noise
streams, so the trajectories differ only by GEMM rounding from another batch composition).

Reported per case: wall time per step, walker-steps and bead-atom-steps per second, the speed-up of the pool over one
device, the parallel efficiency (speed-up / devices), each device's torch allocator peak and engine buffers, and
the GPU-hours per nanosecond of all walkers. With independent walkers the statistical error of an average over
walkers falls as ``1 / sqrt(W)``, so for a matched error the wall time scales as ``1 / speed-up`` and the GPU-hours
as ``1 / efficiency``.

    python -m bench.pimd_multi_gpu --model ~/.cache/mace/MACE-OFF23_small.tmace --precision fp32 \\
        --molecules 64 --beads 32 --walkers 2 4 8 --steps 100 --output bench/results/pimd-multi-gpu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time

import numpy as np


def _sync_all(devices):
    import torch

    for d in devices:
        torch.cuda.synchronize(d)


def _engine_bytes(model):
    from bench.pimd import engine_device_bytes

    return engine_device_bytes(model)


def usable_boxes(model, n_mol, count, kw, steps):
    """``count`` water boxes from consecutive seeds whose walkers survive ``steps`` warm-up steps with the case's
    settings ``kw``. The random orientations on a grid can put atoms of two molecules very close
    (``water_box(32, seed=4)`` has a 0.67 A contact); at many beads such a walker runs away within ten steps and is
    dropped, which would change the timed work."""
    from bench.pimd import water_box
    from turbomace.pimd import pimd

    boxes, seed = [], 0
    while len(boxes) < count:
        trial = [water_box(n_mol, seed=seed + k) for k in range(count - len(boxes))]
        seed += len(trial)
        runs = pimd(trial, model, steps=steps, **dict(kw, structure_ids=list(range(len(trial)))))
        boxes += [box for box, run in zip(trial, runs) if not run.failed and run.steps == steps]
        if seed > 4 * count + 8:
            raise RuntimeError(f"fewer than {count} usable {n_mol}-molecule water boxes")
    return boxes


def run_case(single, pool, devices, n_mol, beads, walkers, steps, warmup, repeat, skin,
             *, split_beads=False, exchange_interval=0):
    import torch

    from turbomace.pimd import PILE, pimd

    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), skin=skin,
              log_interval=max(1, steps // 4), init="classical")
    boxes = usable_boxes(single, n_mol, walkers, kw, max(warmup, 20))
    kw["structure_ids"] = list(range(walkers))

    def timed(model):
        def run(count):
            extra = {}
            if exchange_interval:
                from turbomace.pimd import ReplicaExchange

                extra.update(temperature=np.linspace(280., 320., walkers), exchange=ReplicaExchange(exchange_interval))
            results = pimd(boxes, model, steps=count, **dict(kw, **extra),
                           split_beads=split_beads and model is pool)
            bad = [r.structure_id for r in results if r.failed or r.steps != count]
            if len(results) != walkers or bad:
                raise RuntimeError(f"incomplete PIMD batch, walkers {bad} stopped before step {count}")
            return results

        run(warmup)  # kernel compilation, spline tables, CUDA graphs
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        best, last = float("inf"), None
        for _ in range(repeat):
            _sync_all(devices)
            t0 = time.perf_counter()
            last = run(steps)
            _sync_all(devices)
            best = min(best, time.perf_counter() - t0)
        peaks = {d: int(torch.cuda.max_memory_allocated(d)) for d in devices}
        return best, last, peaks

    t1, r1, p1 = timed(single)
    tn, rn, pn = timed(pool)
    k1 = np.array([np.mean(r.log["kinetic_cv"]) for r in r1])
    kn = np.array([np.mean(r.log["kinetic_cv"]) for r in rn])
    atoms = len(boxes[0])
    ns = steps * kw["timestep"] * 1e-6  # ns of every walker in one timed run
    speedup = t1 / tn
    return {
        "molecules": n_mol, "atoms": atoms, "beads": beads, "walkers": walkers, "steps": steps,
        "split_beads": split_beads, "exchange_interval": exchange_interval,
        "beads_per_device": ([beads // len(devices) + int(d < beads % len(devices))
                              for d in range(len(devices))] if split_beads else None),
        "max_bead_error_angstrom": max(float(np.abs(a.beads - b.beads).max()) for a, b in zip(r1, rn, strict=True)),
        "exchange_counts_match": all(a.exchanges == b.exchanges for a, b in zip(r1, rn, strict=True)),
        "one_device": {"ms_per_step": 1e3 * t1 / steps, "walker_steps_per_s": walkers * steps / t1,
                       "bead_atom_steps_per_s": walkers * beads * atoms * steps / t1,
                       "gpu_hours_per_walker_ns": t1 / 3600 / (walkers * ns),
                       "peak_torch_bytes": p1[devices[0]], "engine_device_bytes": _engine_bytes(single)},
        "pool": {"devices": len(devices), "ms_per_step": 1e3 * tn / steps,
                 "walker_steps_per_s": walkers * steps / tn,
                 "bead_atom_steps_per_s": walkers * beads * atoms * steps / tn,
                 "gpu_hours_per_walker_ns": len(devices) * tn / 3600 / (walkers * ns),
                 "peak_torch_bytes": pn,
                 "engine_device_bytes": {m.device: _engine_bytes(m) for m in pool.models}},
        "speedup": speedup, "efficiency": speedup / len(devices),
        "kinetic_cv_max_rel_diff": float(np.max(np.abs(kn - k1) / np.abs(k1))),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--devices", nargs="+", help="pool devices (default: every visible CUDA device)")
    p.add_argument("--molecules", type=int, nargs="+")
    p.add_argument("--split-beads", action="store_true", help="share each ring across the pool")
    p.add_argument("--exchange-interval", type=int, default=0, help="steps between exchanges of one ladder")
    p.add_argument("--beads", type=int, nargs="+", default=[32])
    p.add_argument("--walkers", type=int, nargs="+")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--output")
    args = p.parse_args(argv)
    args.molecules = args.molecules or ([64, 128, 256] if args.split_beads else [64])
    args.walkers = args.walkers or ([1] if args.split_beads else [2, 4, 8])
    if min(args.steps, args.repeat, args.warmup, *args.molecules, *args.beads, *args.walkers) < 1:
        p.error("steps, repeats, warmup and all sizes must be positive")
    if args.exchange_interval < 0 or (args.exchange_interval and min(args.walkers) < 2):
        p.error("exchange requires at least two walkers and a positive interval")

    import torch

    from turbomace import load
    from turbomace.multi_gpu import MultiGPU

    devices = args.devices or [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if len(devices) < 2:
        sys.exit(f"needs at least two CUDA devices, found {devices}")
    single = load(args.model, device=devices[0], precision=args.precision)
    pool = MultiGPU.load(args.model, devices=devices, precision=args.precision)
    cases = []
    for n_mol in args.molecules:
        for beads in args.beads:
            for walkers in args.walkers:
                case = run_case(single, pool, devices, n_mol, beads, walkers, args.steps, args.warmup,
                                args.repeat, args.skin, split_beads=args.split_beads,
                                exchange_interval=args.exchange_interval)
                cases.append(case)
                print(f"{n_mol} H2O x {beads} beads x {walkers} walkers: "
                      f"1 GPU {case['one_device']['ms_per_step']:.2f} ms/step, "
                      f"{len(devices)} GPUs {case['pool']['ms_per_step']:.2f} ms/step, "
                      f"speed-up {case['speedup']:.2f} (efficiency {case['efficiency']:.2f}), "
                      f"max |dK_cv|/K_cv {case['kinetic_cv_max_rel_diff']:.1e}", flush=True)
    report = {"benchmark": "pimd_multi_gpu", "model": args.model, "precision": args.precision,
              "devices": [torch.cuda.get_device_name(d) for d in devices], "host": platform.node(),
              "torch": torch.__version__, "cases": cases}
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    main()
