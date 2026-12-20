"""The automatic CUDA neighbour list of ``compute(atoms)`` under larger displacements (#1025, from #880).

``model.compute(atoms)`` keeps a padded list between related calls when the sampled motion is small (``_auto_skin``)
and otherwise searches afresh. The #880 measurements used gently moving inputs. This script drives one structure
through two kinds of sequence and compares the default with ``compute(atoms, skin=0)`` (a fresh search every call):

* ``walk``: a cumulative random walk, each atom moving by a Gaussian step of RMS ``d`` per call (an MD-like drift);
* ``jitter``: independent Gaussian displacements of RMS ``d`` around the starting structure every call (a sampler or
  finite-difference loop with large steps).

It reports the total and median call time of each arm, how many calls reused the list, how many lists were built
and the largest energy and force differences between the arms.

    python -m bench.auto_list_displacement $TM_REPEATED_MPA0 --precision fp32 mixed --output autolist.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import numpy as np


def frames(n_rep, mode, d, calls, seed=880):
    from ase.build import bulk

    base = bulk("Si", "diamond", a=5.43, cubic=True) * ((n_rep,) * 3)
    base.rattle(0.02, seed=seed)  # never an exact repeat: the crystal path stays out of the way
    rng = np.random.default_rng(seed + int(1000 * d))
    out, x = [], base.positions.copy()
    for _ in range(calls):
        at = base.copy()
        if mode == "walk":
            x = x + rng.normal(scale=d / np.sqrt(3), size=x.shape)
            at.positions = x
        else:
            at.positions = base.positions + rng.normal(scale=d / np.sqrt(3), size=x.shape)
        out.append(at)
    return out


def run(path, precision, n_rep, mode, d, calls):
    import torch

    from turbomace import load

    seq = frames(n_rep, mode, d, calls)
    warm = frames(n_rep, "jitter", 0.0, 1, seed=1)[0]
    res, outs = {}, {}
    for key in ("default", "fresh"):
        model = load(path, device="cuda", precision=precision)
        for _ in range(3):
            model.compute(warm, forces=True, stress=True, **({} if key == "default" else {"skin": 0}))
        model._auto_nl = None
        model._auto_probe = None
        times, hits, builds, out = [], 0, 0, []
        for at in seq:
            nl0, h0 = getattr(model, "_auto_nl", None), getattr(model, "_auto_hits", 0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = model.compute(at, forces=True, stress=True, **({} if key == "default" else {"skin": 0}))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            nl1, h1 = getattr(model, "_auto_nl", None), getattr(model, "_auto_hits", 0)
            if nl1 is not None and nl1 is nl0 and h1 == h0 + 1:
                hits += 1
            elif nl1 is not None and nl1 is not nl0:
                builds += 1
            out.append(r)
        res[key] = (times, hits, builds)
        outs[key] = out
    de = max(abs(float(a["energy"]) - float(b["energy"])) for a, b in zip(outs["default"], outs["fresh"])) / len(seq[0])
    df = max(float(np.max(np.abs(np.asarray(a["forces"]) - np.asarray(b["forces"]))))
             for a, b in zip(outs["default"], outs["fresh"]))
    (td, hits, builds), (tf, _, _) = res["default"], res["fresh"]
    return {"atoms": len(seq[0]), "precision": precision, "mode": mode, "d": d, "calls": calls,
            "hits": hits, "builds": builds, "default_total_ms": 1e3 * sum(td), "fresh_total_ms": 1e3 * sum(tf),
            "default_median_ms": 1e3 * statistics.median(td), "fresh_median_ms": 1e3 * statistics.median(tf),
            "saved_pct": 100 * (1 - sum(td) / sum(tf)), "de_per_atom": de, "df": df}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="MPA-0 or MP-0 medium .tmace")
    ap.add_argument("--precision", nargs="+", default=["fp32", "mixed"], choices=("fp32", "mixed", "fp64"))
    ap.add_argument("--reps", type=int, nargs="+", default=[2, 4, 8], help="Si conventional cells per axis")
    ap.add_argument("--walk", type=float, nargs="+", default=[0.005, 0.02, 0.05])
    ap.add_argument("--jitter", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--calls", type=int, default=64)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    import torch  # noqa: F401  (import order under CUDA)

    rows = []
    for precision in args.precision:
        for n_rep in args.reps:
            for mode, ds in (("walk", args.walk), ("jitter", args.jitter)):
                for d in ds:
                    row = run(args.model, precision, n_rep, mode, d, args.calls)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if args.output:
                        with open(args.output, "w") as f:
                            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
