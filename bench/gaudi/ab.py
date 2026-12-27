"""In-process interleaved A/B timing of two GaudiModel configurations (#153).

Gaudi nodes are shared, so host-side step times drift by about 10% between runs at small sizes. Running the
baseline (A) and the candidate (B) in one process, alternating call by call on the same structure, cancels
most of that drift. Both models load the same program; they differ only in the keyword arguments given.

    python bench/gaudi/ab.py --a '{}' --b '{"symcon_wf": false}' [CASE ...] [--calls 40] [--warmup 6]
    python bench/gaudi/ab.py --b-env TM_SOME_SWITCH=1 ...     # B sees these variables during its calls

    torchrun --standalone --nproc-per-node=2 bench/gaudi/ab.py --halo-cells 32 64

The last form compares host and HCCL domain exchange on one prepared FCC Cu graph per size, with
energy, forces and stress (#433). It requires an HCCL build. Times are the slowest rank per call.
The errors are maxima over all pairs and ranks. The peak RSS is the largest per-rank high-water
mark over both modes. Cases are repetitions of the four-atom conventional cell. Halo comparisons
return nonzero on a parity failure, a slowdown or an inconclusive result (fewer than two pairs
or an interval crossing the slowdown limit).

CASE defaults to mp0_ops_108 mp0_864 mp0_10976 (``build/gaudi/fixtures``). Each structure is rattled per
call (fixed seeds, same for A and B) so geometry-keyed launch plans see new positions, as in MD. Prints one
JSON line per case with the medians, B/A, a bootstrap 95% interval of B/A, and a verdict against
``--threshold`` (default 0.03, the 3% gate): "slower" if the whole interval is above 1 + threshold,
"faster" if below 1 - threshold, "inconclusive" with fewer than two pairs or an interval crossing
the slowdown limit, else "same". Return 1 if slower, inconclusive or outside the G2 limits for any
requested output in any pair. Only ef_steps.py compares to CPU references at the original positions.
``--b-slowdown 0.05`` adds a deliberate 5% to B's calls, to check that the gate catches it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class _Env:
    """Set environment variables for the duration of a block."""

    def __init__(self, pairs):
        self.pairs, self.old = dict(pairs), {}

    def __enter__(self):
        for k, v in self.pairs.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def ratio_interval(a, b, n_boot=2000, seed=0):
    """Median ratio B/A and a bootstrap 95% interval (pairs resampled together: calls were interleaved)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    r = np.median(b[idx], axis=1) / np.median(a[idx], axis=1)
    return float(np.median(b) / np.median(a)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def verdict(lo, hi, threshold, calls):
    if calls < 2 or lo <= 1 + threshold < hi:
        return "inconclusive"
    if lo > 1 + threshold:
        return "slower"
    if hi < 1 - threshold:
        return "faster"
    return "same"


def _halo_differences(pair, owned, atoms):
    """Validate both local results before subtraction. None goes into the collective failure check."""
    import torch

    for result in pair:
        if not isinstance(result, dict) or not isinstance(result.get("energy"), (float, np.floating)):
            return None
        for key, shape in (("forces", (owned, 3)), ("stress", (3, 3))):
            value = result.get(key)
            if (not isinstance(value, torch.Tensor) or value.shape != shape or value.device.type != "cpu"
                    or value.layout != torch.strided or value.dtype not in (torch.float32, torch.float64)):
                return None
    a, b = pair
    diff = [abs(float(a["energy"]) - float(b["energy"])) / atoms]
    for key in ("forces", "stress"):
        delta = (a[key] - b[key]).abs()
        diff.append(float(delta.max()) if delta.numel() else 0.)
    return diff if np.isfinite(diff).all() else None


def _halo_pairs(dom, comm, atoms, warmup, calls, threshold):
    """Compare two transports on the exact same engine, prepared graph and communicator."""
    import resource

    import torch

    transport = dom._hccl
    if int(comm.allreduce(torch.tensor([dom.n_own], dtype=torch.int64))[0]) != atoms:
        raise RuntimeError("total number of owned atoms differs from the requested structure")
    rounds = None
    times = ([], [])
    worst = np.zeros(3)
    dt = [0., 0.]
    try:
        for k in range(warmup + calls):
            pair = [None, None]
            exchanges = [0, 0]
            for j in ((0, 1) if k % 2 == 0 else (1, 0)):
                dom._hccl = transport if j else None
                comm.allreduce(torch.ones(1, dtype=torch.int64))  # barrier outside the timing
                before = transport.calls
                start = time.perf_counter()
                pair[j] = dom.compute()
                dt[j] = time.perf_counter() - start
                exchanges[j] = transport.calls - before
            diff = _halo_differences(pair, dom.n_own, atoms)
            # A local exception here would leave other ranks waiting in the reduction.
            # A fixed graph must send the same number of chunks on every rank in every pair.
            count = exchanges[1]
            bad = (diff is None or exchanges[0] != 0 or count <= 0
                   or not all(np.isfinite(t) and t > 0 for t in dt))
            local = [*dt, *(diff or [0.] * 3), count, -count, int(bad)]
            result = comm.allreduce(torch.tensor(local, dtype=torch.float64), "max").numpy()
            if result[-1] or result[5] != -result[6] or (rounds is not None and rounds != result[5]):
                raise RuntimeError("comparison needs consistent active HCCL exchanges, positive times and "
                                   "complete finite results on every rank")
            rounds = int(result[5])
            if k >= warmup:
                for j in range(2):
                    times[j].append(float(result[j]))
            worst = np.maximum(worst, result[2:5])
    finally:
        dom._hccl = transport

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    peak = float(comm.allreduce(torch.tensor([rss], dtype=torch.float64), "max")[0])
    ratio, lo, hi = ratio_interval(*times)
    med = np.median(times, axis=1)
    decision = verdict(lo, hi, threshold, calls)
    return dict(atoms=atoms, ranks=comm.size, pairs=calls, hccl_exchanges_per_call=rounds,
                host_ms=1.e3 * med[0], hccl_ms=1.e3 * med[1],
                host_atom_steps_s=atoms / med[0], hccl_atom_steps_s=atoms / med[1], peak_rank_rss_mib=peak,
                host_seconds=times[0], hccl_seconds=times[1], warmup=warmup, threshold=threshold,
                hccl_over_host=ratio, ci95=[lo, hi], verdict=decision,
                energy_diff_per_atom=worst[0], force_diff=worst[1], stress_diff=worst[2],
                parity=bool(np.all(worst <= [1.e-6, 2.e-5, 2.e-6])))


def _halo_ranks(dom, comm, local_size):
    """Report the actual modules, rows and retained card buffers after the paired calls."""
    import torch

    memory = dom.tm.memory_report()
    fields = ("module", "owned", "ghosts", "retained_bytes", "send_bytes", "receive_bytes")
    data = torch.zeros(comm.size, len(fields), dtype=torch.int64)
    data[comm.rank] = torch.tensor([dom.tm.rt.module, dom.n_own, dom.n_gh, memory["total"],
                                    memory["buffers"].get("model/halo_send", 0),
                                    memory["buffers"].get("model/halo_recv", 0)], dtype=torch.int64)
    ranks = [dict(zip(fields, values)) for values in comm.allreduce(data).tolist()]
    if (len({(i // local_size, r["module"]) for i, r in enumerate(ranks)}) != comm.size
            or any(r["module"] < 0 or min(r["send_bytes"], r["receive_bytes"]) <= 0
                   or r["send_bytes"] + r["receive_bytes"] > r["retained_bytes"] for r in ranks)):
        raise RuntimeError("expected distinct Gaudi modules and live HCCL send and receive buffers")
    return ranks


def _halo_main(args, path):
    from turbomace.gaudi.multi import pin_rank

    local = int(os.environ["LOCAL_RANK"])
    pin_rank(local, int(os.environ["LOCAL_WORLD_SIZE"]))
    import torch.distributed as dist
    from ase.build import bulk

    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid
    from turbomace.domain_decomposition.driver import check_ids
    from turbomace.gaudi import GaudiModel

    dist.init_process_group("gloo")
    try:
        comm = Comm()
        model = GaudiModel(path, card=local)
        failed = False
        for cells in args.halo_cells:
            atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((cells,) * 3)
            atoms.rattle(args.rattle, seed=1)
            grid = Grid(atoms.cell.array, comm.size, model.r_max)
            owned = DistributedAtoms.from_replicated(atoms, grid, comm.rank, "cpu")
            dom = DomainSystem(model, owned, comm, halo_buffer_mb=args.halo_buffer_mb, halo_transport="hccl")
            try:
                dom.build()
                check_ids(dom.atoms, comm)
                row = _halo_pairs(dom, comm, len(atoms), args.warmup, args.calls, args.threshold)
                row.update(rank_stats=_halo_ranks(dom, comm, int(os.environ["LOCAL_WORLD_SIZE"])),
                           halo_buffer_mb=args.halo_buffer_mb,
                           rattle=args.rattle, grid=list(map(int, grid.dims)))
                if comm.rank == 0:
                    print(json.dumps(row, allow_nan=False), flush=True)
                failed |= not row["parity"] or row["verdict"] in ("slower", "inconclusive")
            finally:
                dom.close()
        return int(failed)
    finally:
        dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", default=["mp0_ops_108", "mp0_864", "mp0_10976"])
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--model", default=None, help="a .tmace file (default: <fixtures>/mp0_medium.tmace)")
    ap.add_argument("--a", default="{}", help="GaudiModel keyword arguments of the baseline, as JSON")
    ap.add_argument("--b", default="{}", help="GaudiModel keyword arguments of the candidate, as JSON")
    ap.add_argument("--b-env", action="append", default=[], metavar="NAME=VALUE",
                    help="environment variable set while B is built and called (repeatable)")
    ap.add_argument("--calls", type=int, default=40, help="timed calls per model and case")
    ap.add_argument("--warmup", type=int, default=6, help="untimed calls per model first (plans, fusion)")
    ap.add_argument("--rattle", type=float, default=0.01, help="Gaussian displacement per call (Å)")
    ap.add_argument("--stress", action="store_true", help="also compute the stress")
    ap.add_argument("--threshold", type=float, default=0.03)
    ap.add_argument("--b-slowdown", type=float, default=0.0, metavar="FRACTION",
                    help="busy-wait this fraction of A's median so far inside B's timed calls (checks the gate)")
    ap.add_argument("--halo-cells", nargs="+", type=int, help="compare domain transports for these Cu sizes")
    ap.add_argument("--halo-buffer-mb", type=float, default=256., help="per-buffer column chunk budget in MiB")
    args = ap.parse_args(argv)
    path = args.model or os.path.join(args.fixtures, "mp0_medium.tmace")
    if args.calls < 1 or args.warmup < 0:
        ap.error("need positive calls and nonnegative warmup")
    if not all(np.isfinite(x) and x >= 0 for x in
               (args.halo_buffer_mb, args.threshold, args.rattle, args.b_slowdown)):
        ap.error("need finite nonnegative halo buffer size, threshold, rattle and slowdown")
    if args.halo_cells:
        if min(args.halo_cells) < 1:
            ap.error("need positive cell repeats")
        if args.a != "{}" or args.b != "{}" or args.b_env or args.b_slowdown:
            ap.error("--halo-cells compares transports on one model with the same settings")
        if "LOCAL_RANK" not in os.environ or "LOCAL_WORLD_SIZE" not in os.environ:
            ap.error("--halo-cells requires torchrun")
        if int(os.environ.get("WORLD_SIZE", os.environ["LOCAL_WORLD_SIZE"])) < 2:
            ap.error("--halo-cells requires at least two ranks")
        return _halo_main(args, path)

    from turbomace.gaudi import GaudiModel

    if __package__:
        from . import ef_steps
    else:  # python bench/gaudi/ab.py
        import ef_steps

    env_b = dict(kv.split("=", 1) for kv in args.b_env)
    model_a = GaudiModel(path, **json.loads(args.a))
    with _Env(env_b):
        model_b = GaudiModel(path, **json.loads(args.b))
    calls = (lambda at: model_a.compute(at, stress=args.stress),
             lambda at: model_b.compute(at, stress=args.stress))
    failed = False
    for case in args.cases:
        with np.load(os.path.join(args.fixtures, case + ".npz")) as z:
            base = ef_steps.structure(z)
        times = ([], [])
        worst = np.zeros(3 if args.stress else 2)
        for k in range(args.warmup + args.calls):
            at = base.copy()
            at.positions += np.random.default_rng(k).normal(0, args.rattle, at.positions.shape)
            order = (0, 1) if k % 2 == 0 else (1, 0)  # alternate who goes first
            res = [None, None]
            for j in order:
                with _Env(env_b if j == 1 else {}):
                    t = time.perf_counter()
                    result = calls[j](at)
                    if j == 1 and args.b_slowdown and times[0]:
                        stop = t + (time.perf_counter() - t) + args.b_slowdown * float(np.median(times[0]))
                        while time.perf_counter() < stop:
                            pass
                    dt = time.perf_counter() - t
                if k >= args.warmup:
                    times[j].append(dt)
                values = ef_steps.outputs(result, len(base), args.stress)
                # Snapshot the first result outside the timer before another call can reuse its storage.
                res[j] = [v.copy() for v in values] if j == order[0] else values
            worst = np.maximum(worst, ef_steps.errors(*res, len(base)))
        r, lo, hi = ratio_interval(times[0], times[1])
        v = verdict(lo, hi, args.threshold, args.calls)
        parity = bool(np.all(worst < ef_steps.LIMITS[:len(worst)]))
        failed |= not parity or v in ("slower", "inconclusive")
        print(json.dumps({"case": case, "atoms": len(base), "a_ms": round(1e3 * float(np.median(times[0])), 3),
                          "b_ms": round(1e3 * float(np.median(times[1])), 3), "b_over_a": round(r, 4),
                          "ci95": [round(lo, 4), round(hi, 4)], "verdict": v,
                          "a_seconds": times[0], "b_seconds": times[1], "warmup": args.warmup,
                          "threshold": args.threshold, "b_slowdown": args.b_slowdown,
                          "energy_diff_per_atom": worst[0], "force_diff": worst[1],
                          "stress_diff": worst[2] if args.stress else None,
                          "parity": parity}, allow_nan=False), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
