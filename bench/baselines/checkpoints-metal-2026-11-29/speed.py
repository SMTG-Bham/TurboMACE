"""Single-structure speed of trained checkpoints: mace-torch CPU fp64 against TurboMACE CPU fp64 / fp32 and Metal fp32.

    python bench/baselines/checkpoints-metal-2026-11-29/speed.py MODEL.model --system diamond|water \
        --sizes 64,216,512 [--head H] [--mace-max-atoms 216] [--rounds 2] -o OUT.json

One structure per call, energy + forces + stress, a fresh 0.002 A displacement each step (the neighbour list is
rebuilt every call, as in MD without a skin), the median of --steps calls after 3 warm-up calls. Tools alternate
within each round; the reported figure is the minimum over rounds of the per-round medians. Metal calls run only
while this process holds the shared GPU timing lock (TM_GPU_LOCK, a directory created with mkdir).
"""

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def diamond(n, z):
    from ase.build import bulk

    rep = max(1, round((n / 8) ** (1 / 3)))
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat((rep,) * 3)
    at.numbers[:] = z
    at.rattle(0.05, seed=0)
    return at


def water(n):
    """A periodic box of n/3 randomly oriented water molecules on a cubic grid at about 1 g/cm3."""
    from ase import Atoms
    from ase.build import molecule

    k = round((n / 3) ** (1 / 3))
    rng = np.random.default_rng(1)
    out = []
    for i in range(k ** 3):
        m = molecule("H2O")
        m.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COM")
        m.translate(np.array([i % k, (i // k) % k, i // (k * k)]) * 3.1 + rng.normal(scale=0.1, size=3) + 1.0)
        out.extend(m)
    return Atoms(out, cell=[3.1 * k] * 3, pbc=True)


@contextlib.contextmanager
def gpu_lock(path):
    if not path:
        yield
        return
    while True:
        try:
            os.mkdir(path)
            break
        except FileExistsError:
            time.sleep(5)
    try:
        Path(path, "owner").write_text("checkpoints-486 speed\n")
        yield
    finally:
        for f in Path(path).iterdir():
            f.unlink()
        os.rmdir(path)


def time_calls(fn, at, steps, warmup=3):
    rng = np.random.default_rng(0)
    base = at.get_positions().copy()
    times = []
    for i in range(warmup + steps):
        at.set_positions(base + rng.normal(scale=0.002, size=base.shape))
        t = time.perf_counter()
        fn(at)
        dt = time.perf_counter() - t
        if i >= warmup:
            times.append(dt)
    at.set_positions(base)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--system", choices=["diamond", "water"], default="diamond")
    ap.add_argument("--sizes", default="64,216,512")
    ap.add_argument("--head", default=None)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--mace-max-atoms", type=int, default=216)
    ap.add_argument("--tools", default="mace:cpu:fp64,turbomace:cpu:fp64,turbomace:cpu:fp32,turbomace:metal:fp32")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    from turbomace import load
    from turbomace.export.mace_export import export_model

    torch.set_num_threads(os.cpu_count() or 1)
    model = torch.load(args.model, map_location="cpu", weights_only=False).double().eval()
    head = args.head or (list(getattr(model, "heads", None) or ["Default"]))[0]
    program = export_model(model, head=head)
    zs = [int(z) for z in model.atomic_numbers]
    lock = os.environ.get("TM_GPU_LOCK")
    tools = {}
    for t in args.tools.split(","):
        name, dev, prec = t.split(":")
        if name == "mace":
            calc = MACECalculator(models=model, device="cpu", default_dtype="float64", head=head)

            def fn(at, calc=calc):
                at.calc = calc
                at.get_potential_energy(); at.get_forces(); at.get_stress()
                at.calc = None
        else:
            tm = load(program, device=dev, precision=prec)

            def fn(at, tm=tm):
                tm.compute([at])
        tools[t] = fn
    rows = []
    for n in map(int, args.sizes.split(",")):
        at = diamond(n, 14 if 14 in zs else 6) if args.system == "diamond" else water(n)
        best = {}
        for rnd in range(args.rounds):
            for t, fn in tools.items():
                if t.startswith("mace") and len(at) > args.mace_max_atoms:
                    continue
                steps = max(3, args.steps // 3) if t.startswith("mace") else args.steps
                with (gpu_lock(lock) if ":metal:" in t else contextlib.nullcontext()):
                    med = time_calls(fn, at, steps)
                best[t] = min(best.get(t, np.inf), med)
                print(f"round {rnd} {len(at):5d} atoms {t:22s} {med * 1e3:10.2f} ms", flush=True)
        for t, s in best.items():
            rows.append(dict(tool=t, atoms=len(at), seconds=s, atom_steps_per_s=len(at) / s))
    meta = dict(model=Path(args.model).name, head=head, system=args.system, steps=args.steps, rounds=args.rounds,
                threads=torch.get_num_threads(), torch=torch.__version__, load=os.getloadavg())
    Path(args.output).write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    by = {}
    for r in rows:
        by.setdefault(r["atoms"], {})[r["tool"]] = r["atom_steps_per_s"]
    for n, d in by.items():
        print(n, {k: f"{v:,.0f}" for k, v in d.items()})


if __name__ == "__main__":
    main()
