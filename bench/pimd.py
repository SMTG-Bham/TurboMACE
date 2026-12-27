"""Path-integral MD timing: step time, its stages, throughput and memory.

Memory: ``engine_device_bytes`` is what the CUDA engine holds in its planned buffers (graph, edge values, node
arena, workspaces; ``memory_report()``), ``peak_torch_bytes`` torch's allocator peak (the ring-polymer state, CUDA
graphs and the neighbour list; not the engine), and ``device_used_since_start_bytes`` the device-wide change since
before the model was loaded (everything, including spline tables, but also other processes' changes).
``process_peak_rss_bytes`` is the whole process high-water mark, including earlier cases, not a per-case delta.

Times ``turbomace.pimd.pimd`` on boxes of liquid-density water (one walker per box, ``P`` beads) and, for the same
number of bead atoms, classical ``turbomace.md`` on ``P`` replicas, so the ring-polymer overhead (normal modes,
estimators, the two host syncs per step) is visible. ``--plumed`` adds a PLUMED restraint per walker.

    python -m bench.pimd --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda --precision fp32 \\
        --molecules 32 64 --beads 8 32 --steps 200 --output bench/results/pimd-cuda.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def water_box(n_molecules: int, seed: int = 0):
    """``n`` randomly oriented waters on a cubic grid at about 1 g/cm^3 (periodic)."""
    from ase import Atoms
    from ase.build import molecule
    from scipy.spatial.transform import Rotation

    side = int(np.ceil(n_molecules ** (1 / 3)))
    a = (n_molecules * 18.015 / 0.6022) ** (1 / 3)  # A, 1 g/cm^3
    spacing = a / side
    rng = np.random.default_rng(seed)
    w = molecule("H2O")
    w.positions -= w.get_center_of_mass()
    pos, sym = [], []
    for i in range(n_molecules):
        idx = np.array(np.unravel_index(i, (side,) * 3))
        R = Rotation.random(random_state=rng).as_matrix()
        pos.append(w.positions @ R.T + (idx + 0.5) * spacing)
        sym += w.get_chemical_symbols()
    return Atoms(sym, positions=np.concatenate(pos), cell=np.eye(3) * a, pbc=True)


def _sync(device):
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


_ENGINE_DEVICE_KEYS = ("cell_list", "edge_geometry", "edge_values", "graph", "graph_replay_staging", "graph_shifts",
                       "host_offload_cache", "long_range", "node_forces", "node_values", "op_workspaces", "outputs",
                       "radial_exact_scratch", "tile_arena", "tile_edges", "tile_lists")


def engine_device_bytes(model):
    """Device bytes the CUDA engine holds in its planned buffers (``memory_report()``; spline tables and the CUDA
    context are not included), or ``None`` on the CPU."""
    if not getattr(model, "is_cuda", False):
        return None
    rep = model.engine.memory_report()
    return int(sum(rep.get(k, 0) for k in _ENGINE_DEVICE_KEYS))


def check_pimd_run(results, walkers, count, shape, interval):
    """Require the full workload even when two paths happen to omit the same frames."""
    ids = [r.structure_id for r in results]
    bad = [r.structure_id for r in results if r.failed or r.steps != count]
    if ids != list(range(walkers)) or bad:
        raise RuntimeError(f"incomplete PIMD batch at step {count}, got IDs {ids}, failed walkers {bad}")
    # PIMD always includes the last step, even off the regular logging grid.
    expected = [*range(0, count, interval), count]
    for r in results:
        if not np.array_equal(r.log["step"], expected):
            raise RuntimeError(f"incomplete log for PIMD walker {r.structure_id}")
        if r.beads.shape != shape or r.bead_momenta.shape != shape:
            raise RuntimeError(f"unexpected bead shape for PIMD walker {r.structure_id}, expected {shape}")
        if not all(np.isfinite(x).all() for x in (r.beads, r.bead_momenta, r.log["kinetic_cv"], r.log["potential"])):
            raise RuntimeError(f"non-finite PIMD samples for walker {r.structure_id}")


def run_case(model, n_mol, beads, steps, device, plumed, warmup, skin=0.5, repeat=3, used0=None, log_stress=False,
             profile_engine=False, log_interval=1 << 30, walkers=1, mode_state=False, combine_thermostat=False):
    """Wall time per step (best of ``repeat`` runs without ``return_stats``, whose per-stage syncs would slow the
    run), the same atoms as classical MD, and the per-stage times of a separate ``return_stats`` run."""
    import torch

    from turbomace.md import MD, NVT, Langevin
    from turbomace.pimd import PILE, PlumedBias, pimd

    if walkers < 1 or min(n_mol, beads, warmup, steps, repeat) < 1:
        raise ValueError("walkers, molecules, beads, warmup, steps and repeat must be positive")
    if combine_thermostat and not mode_state:
        raise ValueError("combine_thermostat requires mode_state")
    if plumed and (walkers != 1 or mode_state):
        raise ValueError("the PLUMED timing uses one walker in bead coordinates")

    def check_md(runs, expected, count, stage):
        if len(runs) != count:
            raise RuntimeError(f"{stage} returned {len(runs)} of {count} walkers")
        for i, run in enumerate(runs):
            if run.failed or run.steps != expected:
                raise RuntimeError(f"{stage} walker {i} stopped at step {run.steps} of {expected}")

    box = water_box(n_mol)
    shape = (beads, len(box), 3)
    boxes = [box] * walkers
    tmp = tempfile.TemporaryDirectory() if plumed else None

    def bias():
        if not plumed:
            return None
        p = Path(tmp.name) / "plumed.dat"
        p.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                     f"RESTRAINT ARG=d AT=0.97 KAPPA=5.0\nPRINT ARG=d STRIDE=100 FILE={tmp.name}/COLVAR\n")
        return PlumedBias([p])

    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0),
              log_interval=log_interval, skin=skin, log_stress=log_stress, mode_state=mode_state,
              combine_thermostat=combine_thermostat)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    warm = pimd(boxes, model, steps=warmup, bias=bias(), **kw)
    check_pimd_run(warm, walkers, warmup, shape, log_interval)
    walls = []
    for _ in range(repeat):
        _sync(device)
        t0 = time.perf_counter()
        runs = pimd(boxes, model, steps=steps, bias=bias(), **kw)
        _sync(device)
        walls.append(time.perf_counter() - t0)
        check_pimd_run(runs, walkers, steps, shape, log_interval)
    wall = min(walls)
    peak = torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None  # torch's allocator only
    engine_bytes = engine_device_bytes(model)
    used = None
    if device.startswith("cuda") and used0 is not None:  # device-wide, so other processes' changes count too
        free, total = torch.cuda.mem_get_info(device)
        used = int(total - free - used0)
    # Profile the diagnostics pass so engine instrumentation stays outside the timed repeats.
    engine_profile = None
    if profile_engine:
        model.engine.reset_profile()
        model.engine.set_profiling(True)
    try:
        diagnostics, stats = pimd(boxes, model, steps=steps, return_stats=True, bias=bias(), **kw)
        check_pimd_run(diagnostics, walkers, steps, shape, log_interval)
        if profile_engine:
            engine_profile = model.engine.profile()
    finally:
        if profile_engine:
            model.engine.set_profiling(False)
            model.engine.reset_profile()
    classical_md = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=0.25, log_interval=steps)
    reps = boxes * beads
    check_md(classical_md.run(reps, steps=warmup), warmup, len(reps), "MD warm-up")
    classical = []
    for _ in range(repeat):
        _sync(device)
        t0 = time.perf_counter()
        runs = classical_md.run(reps, steps=steps)
        _sync(device)
        classical.append(time.perf_counter() - t0)
        check_md(runs, steps, len(reps), "timed MD")
    if tmp is not None:
        tmp.cleanup()
    n_bead_atoms = walkers * beads * len(box)
    from bench.suite import _peak_rss_bytes

    rss = _peak_rss_bytes()
    return {"molecules": n_mol, "atoms": len(box), "beads": beads, "plumed": plumed, "steps": steps, "skin": skin,
            "walkers": walkers, "mode_state": mode_state, "combine_thermostat": combine_thermostat,
            "wall_s": walls, "classical_wall_s": classical, "bead_atoms": n_bead_atoms,
            "ms_per_step": 1e3 * wall / steps, "bead_atom_steps_per_s": n_bead_atoms * steps / wall,
            "classical_replicas_ms_per_step": 1e3 * min(classical) / steps,
            "overhead_vs_classical": wall / min(classical), "peak_torch_bytes": peak,
            "engine_device_bytes": engine_bytes, "device_used_since_start_bytes": used,
            "process_peak_rss_bytes": rss, "engine_profile": engine_profile,
            "rebuilds": stats.rebuilds, "force_batches": stats.force_batches,
            "step_graph_captures": stats.step_graph_captures, "step_graph_replays": stats.step_graph_replays,
            "step_graph_setup_s": stats.step_graph_setup_s,
            "host_syncs": getattr(stats, "host_syncs", None),
            "stage_ms_per_step": {k: 1e3 * v / max(1, stats.steps) for k, v in stats.times.items()}}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["water"]:
        from bench.pimd_water import main as compare_water

        return compare_water(argv[1:])
    if argv[:1] == ["schedule"]:
        from bench.pimd_schedule import main as compare_schedule

        return compare_schedule(argv[1:])
    if argv[:1] == ["products"]:
        from bench.pimd_products import main as products

        return products(argv[1:])
    if argv[:1] == ["contraction"]:
        from examples.pimd.dispersion_contraction import main as compare_contraction

        return compare_contraction(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                epilog="Use 'water' for timesteps, 'products' for transforms, 'schedule' for OBABO or 'contraction' for D3.")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--molecules", type=int, nargs="+", default=[32, 64])
    p.add_argument("--beads", type=int, nargs="+", default=[8, 32])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--walkers", type=int, default=1, help="independent water boxes per force call")
    p.add_argument("--mode-state", action="store_true", help="keep the integrator state in normal modes")
    p.add_argument("--combine-thermostat", action="store_true", help="join consecutive PILE half-steps")
    p.add_argument("--log-stress", action="store_true", help="measure the per-step strain derivative and pressure")
    p.add_argument("--log-interval", type=int, default=1 << 30, help="steps between log rows (default: first and last)")
    p.add_argument("--profile-engine", action="store_true", help="collect CPU engine stage and operator times in the diagnostics pass")
    p.add_argument("--plumed", action="store_true")
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--neighbor-list", choices=["bead", "centroid"], default="bead",
                   help="Per-bead searches (default), or opt-in shared centroid candidates")
    p.add_argument("--output")
    args = p.parse_args(argv)
    if min(args.log_interval, args.walkers, args.steps, args.warmup, args.repeat, *args.molecules, *args.beads) < 1:
        p.error("all counts and --log-interval must be positive")
    if args.combine_thermostat and not args.mode_state:
        p.error("--combine-thermostat requires --mode-state")
    if args.plumed and (args.walkers != 1 or args.mode_state):
        p.error("--plumed requires a single walker in bead coordinates")
    if args.profile_engine and args.device != "cpu":
        p.error("--profile-engine uses the CPU operator profiler")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ["TM_PIMD_CENTROID"] = "1" if args.neighbor_list == "centroid" else "0"
    import torch

    import turbomace

    used0 = None
    if args.device.startswith("cuda"):
        free, total = torch.cuda.mem_get_info(args.device)
        used0 = int(total - free)  # before the model: the baseline of device_used_since_start_bytes
    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    meta = {"model": args.model, "device": args.device, "precision": args.precision,
            "neighbor_list": args.neighbor_list, "log_stress": args.log_stress, "log_interval": args.log_interval,
            "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
            "turbomace": turbomace.__version__, "torch": torch.__version__}
    rows = []
    for n in args.molecules:
        for P in args.beads:
            r = run_case(model, n, P, args.steps, args.device, args.plumed, args.warmup, args.skin, args.repeat,
                         used0, log_stress=args.log_stress, profile_engine=args.profile_engine,
                         log_interval=args.log_interval, walkers=args.walkers, mode_state=args.mode_state,
                         combine_thermostat=args.combine_thermostat)
            rows.append(r)
            print(json.dumps(r))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
