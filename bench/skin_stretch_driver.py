"""Measure the packaged CUDA MD switch on matched batches and inspect final outputs.

python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 12

``--batch N`` runs N rattled Si structures per call, cycling through ``--reps`` (default 4x4x2 and 2x2x2, the two
original structures). ``compress`` (CRescale at 5 GPa, tau 100 fs) and ``anneal`` (CRescale at 0 GPa, 1,200 K) are
variable-cell trajectories without imposed motion (#1025).
"""
import argparse
import json
import os
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from bench import skin_stretch
from bench.skin_stretch import run, systems
from turbomace import load
from turbomace.md import MD, NPT, CRescale, Langevin, driver

REAL = {"compress": (5.0, 350.0), "anneal": (0.0, 1200.0)}
WIDEN = False  # --widen: watch every batch, lifting the 2,048-atom and 8-system limits (measurement only)


def batch_systems(reps, count):
    from ase.build import bulk

    def make():
        out = []
        for i in range(count):
            at = bulk("Si", "diamond", a=5.48, cubic=True) * reps[i % len(reps)]
            at.rattle(0.035, seed=960 + i)
            out.append(at)
        return out
    return make


def run_case(model, structures, case, n):
    if case not in REAL:
        return run(model, structures, case, n)
    pressure, temperature = REAL[case]
    ensemble = NPT(Langevin(0.02), CRescale(pressure=pressure, tau=100., compressibility=0.01))
    md = MD(model, ensemble=ensemble, timestep=1., seed=960, skin=0.5, log_interval=32)
    return md.run(structures, steps=n, temperature=temperature, return_stats=True)


def trial(model, case, steps, enabled, *, audit=False):
    structures = skin_stretch.systems()
    counts = dict(activated=0, alternate=0, replay=0)

    class Count(driver.StepGraph):
        def __init__(self, b, *args, **kwargs):
            super().__init__(b, *args, **kwargs)
            if WIDEN:
                self._watch = self.var_cell or not b.fix_com

        def _try_stretch(self, b):
            super()._try_stretch(b)
            counts["activated"] += self._original_pre is not None

        def pre(self):
            counts["replay"] += 1
            counts["alternate"] += self._original_pre is not None
            super().pre()

    with patch.object(driver, "StepGraph", Count if audit or WIDEN else driver.StepGraph), patch.dict(os.environ):
        if enabled:
            os.environ.pop("TM_MD_STRETCH", None)
        else:
            os.environ["TM_MD_STRETCH"] = "0"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result, stats = run_case(model, structures, case, steps)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
    assert all(not r.failed for r in result)
    row = dict(case=case, enabled=enabled, steps=steps, syncs=stats.host_syncs, rebuilds=stats.rebuilds,
               undo=stats.replays, graph_chunks=stats.graph_chunks, elapsed=elapsed, torch_peak=peak,
               throughput=stats.atom_steps / elapsed, structures=len(structures), atoms=sum(len(a) for a in structures))
    if audit:
        row.update(counts)
    return row, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--precision", choices=("fp64", "fp32", "mixed"), default="fp64")
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--cases", nargs="+", default="fixed npt rotation shear translation drift".split(),
                   help="also compress and anneal (variable cell without imposed motion)")
    p.add_argument("--batch", type=int, help="structures per call (default: the two original structures)")
    p.add_argument("--reps", nargs="+", default=["4,4,2", "2,2,2"], help="Si supercells cycled through with --batch")
    p.add_argument("--widen", action="store_true",
                   help="watch batches above 2,048 atoms or 8 systems too (patches StepGraph; measurement only)")
    args = p.parse_args()
    global WIDEN
    WIDEN = args.widen
    if args.batch:
        reps = [tuple(int(x) for x in r.split(",")) for r in args.reps]
        skin_stretch.systems = batch_systems(reps, args.batch)
    model = load(args.model, device="cuda", precision=args.precision, elements=[14])
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__, precision=args.precision)))
    for case in args.cases:
        # Untimed audit, identical initial conditions and random seeds.
        a, ra = trial(model, case, 48, False, audit=True)
        b, rb = trial(model, case, 48, True, audit=True)
        assert not a["activated"]
        if case in ("rotation", "translation", "drift") and not args.batch:
            assert b["alternate"] and b["rebuilds"] < a["rebuilds"], (a, b)
        peak = {}
        for x, y in zip(ra, rb):
            rx, ry = [model.compute(r.atoms, skin=0., stress=True) for r in (x, y)]
            for key in ("energy", "forces", "stress"):
                delta = float(np.abs(rx[key] - ry[key]).max())
                assert np.isfinite(delta)
                peak[key] = max(peak.get(key, 0.), delta)
            peak["position"] = max(peak.get("position", 0.), float(np.abs(x.atoms.positions - y.atoms.positions).max()))
        if args.precision == "fp64":
            assert max(peak.values()) < 1.e-9, peak
        print(json.dumps(dict(audit=case, reference=a, candidate=b, max_difference=peak)), flush=True)
        for i in range(args.rounds):
            for on in (False, True)[::1 if i % 2 == 0 else -1]:
                row, _ = trial(model, case, args.steps, on)
                print(json.dumps(dict(repeat=i, **row)), flush=True)


if __name__ == "__main__":
    main()
