"""Measure the packaged CUDA MD switch on matched batches and inspect final outputs.

python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 12
"""
import argparse
import json
import os
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from bench.skin_stretch import run, systems
from turbomace import load
from turbomace.md import driver


def trial(model, case, steps, enabled, *, audit=False):
    structures = systems()
    counts = dict(activated=0, alternate=0, replay=0)

    class Count(driver.StepGraph):
        def _try_stretch(self, b):
            super()._try_stretch(b)
            counts["activated"] += self._original_pre is not None

        def pre(self):
            counts["replay"] += 1
            counts["alternate"] += self._original_pre is not None
            super().pre()

    with patch.object(driver, "StepGraph", Count if audit else driver.StepGraph), patch.dict(os.environ):
        if enabled:
            os.environ.pop("TM_MD_STRETCH", None)
        else:
            os.environ["TM_MD_STRETCH"] = "0"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        result, stats = run(model, structures, case, steps)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
    assert all(not r.failed for r in result)
    row = dict(case=case, enabled=enabled, steps=steps, syncs=stats.host_syncs, rebuilds=stats.rebuilds,
               undo=stats.replays, graph_chunks=stats.graph_chunks, elapsed=elapsed, torch_peak=peak,
               throughput=stats.atom_steps / elapsed)
    if audit:
        row.update(counts)
    return row, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--precision", choices=("fp64", "fp32", "mixed"), default="fp64")
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--cases", nargs="+", default="fixed npt rotation shear translation drift".split())
    args = p.parse_args()
    model = load(args.model, device="cuda", precision=args.precision, elements=[14])
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__, precision=args.precision)))
    for case in args.cases:
        # Untimed audit, identical initial conditions and random seeds.
        a, ra = trial(model, case, 48, False, audit=True)
        b, rb = trial(model, case, 48, True, audit=True)
        assert not a["activated"]
        if case in ("rotation", "translation", "drift"):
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
