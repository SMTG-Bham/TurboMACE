"""Evaluate the cost of tuning the CUDA MD skin with disposable short runs.

The benchmark uses the public MD configuration, including any implementation
choices coupled to skin="auto". All candidates start from the same ASE
structure, temperature and seed. Only the chosen full run counts as physical
progress. Benchmarking pays for all the discarded pilot calls.
"""

import argparse
import json
import time

import numpy as np
import torch
from ase.build import bulk

from bench.pimd import engine_device_bytes, water_box
from turbomace import load
from turbomace.md import Langevin, MD, NVE, NVT


def choose(samples, margin=.03):
    """Keep the default unless a fixed skin clears the noise margin."""
    best = min(samples, key=samples.get)
    return best if samples[best] < samples["auto"] * (1 - margin) else "auto"


def _structure(name):
    if name == "water":
        return water_box(27), 300., .25
    if name == "al500":
        atoms = bulk("Al", "fcc", a=4.05, cubic=True) * 5
        temp = 1200.
    else:
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (4 if name == "si512" else 8)
        temp = 300. if name == "si512" else 900.
    atoms.rattle(.02, seed=17)
    return atoms, temp, 1.


def _measure(model, atoms, temperature, timestep, ensemble, seed, steps, skin):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = time.perf_counter()
    mode = NVE() if ensemble == "nve" else NVT(Langevin(friction=.01))
    sim = MD(model, skin=skin, timestep=timestep, ensemble=mode, seed=seed,
             log_interval=32, fix_com=ensemble != "nve")
    result, stats = sim.run(atoms, temperature=temperature, steps=steps, return_stats=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - before
    if result.failed or result.steps != steps:
        raise RuntimeError(f"failed at step {result.steps} of {steps} with skin {skin}")
    record = dict(seconds=elapsed, steps=steps, width=stats.skin, rebuilds=stats.rebuilds,
                  replays=stats.replays, graph_chunks=stats.graph_chunks, host_syncs=stats.host_syncs,
                  torch_peak_bytes=torch.cuda.max_memory_allocated(), engine_bytes=engine_device_bytes(model))
    return record, result


def _accuracy(model, result):
    # Fresh neighbours at the actual final geometry, independent of trajectory drift.
    at = result.atoms
    ref = model.compute(at, skin=0.)
    err = [abs(result.energy - ref["energy"]) / len(at),
           np.max(np.abs(at.get_forces() - ref["forces"])),
           np.max(np.abs(at.get_stress(voigt=False) - ref["stress"]))]
    if not np.isfinite(err).all():
        raise RuntimeError("nonfinite end point")
    return list(map(float, err))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--case", choices=("si512", "si4096", "al500", "water"), required=True)
    ap.add_argument("--ensemble", choices=("nve", "nvt"), default="nvt")
    ap.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    ap.add_argument("--widths", type=float, nargs="+", default=[.25, .5, 1.])
    ap.add_argument("--pilot", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.pilot < 128 or args.steps < args.pilot or args.repeats < 1:
        ap.error("need 128 <= pilot <= steps and at least one repeat")

    if len(set(args.widths)) != len(args.widths) or not all(np.isfinite(w) and w > 0 for w in args.widths):
        ap.error("pilot widths must be positive, finite and distinct")
    atoms, temperature, timestep = _structure(args.case)
    model = load(args.model, device="cuda", precision=args.precision, elements=sorted(set(map(int, atoms.numbers))))
    settings = (model, atoms, temperature, timestep, args.ensemble)
    widths = ["auto", *args.widths]
    # Prime the default once. The policy pays for any additional graph setup.
    _measure(*settings, 72, args.pilot, "auto")
    for i in range(args.repeats):
        seed = 73 + i
        order = widths[i % len(widths):] + widths[:i % len(widths)]
        # Interleave the full policy with independent long controls. The
        # decision gets only the pilot durations, never a full control.
        arms = list(reversed(order))
        arms.insert((i * len(widths)) // max(1, args.repeats - 1), "policy")
        records, endpoints = {}, {}
        for arm in arms:
            if arm == "policy":
                torch.cuda.synchronize()
                start = time.perf_counter()
                pilots = {str(w): _measure(*settings, seed, args.pilot, w)[0] for w in order}
                key = choose({w: pilots[str(w)]["seconds"] for w in widths})
                rec, final = _measure(*settings, seed, args.steps, key)
                rec.update(inclusive=time.perf_counter() - start, choice=key, pilots=pilots)
            else:
                rec, final = _measure(*settings, seed, args.steps, arm)
                rec["inclusive"] = rec["seconds"]
            rec["atom_steps_s"] = len(atoms) * args.steps / rec["inclusive"]
            records[str(arm)] = rec
            endpoints[str(arm)] = final
        for name, final in endpoints.items():
            records[name]["errors_efs"] = _accuracy(model, final)
            records[name]["dq_auto"] = float(np.max(np.abs(final.atoms.positions - endpoints["auto"].atoms.positions)))
        print(json.dumps(dict(args=vars(args), device=torch.cuda.get_device_name(), seed=seed,
                              temperature=temperature, timestep=timestep, records=records)), flush=True)


if __name__ == "__main__":
    main()
