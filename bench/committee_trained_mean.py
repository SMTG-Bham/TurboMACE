"""Trained MH-1 means and fitted affine readouts. See bench/baselines/committee-crossover-959.md."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from ase.build import bulk
from turbomace import Committee, Program, load
from turbomace.md import MD, NVE


def structures(seed):
    batch = [bulk("Si", "diamond", a=5.43, cubic=True), bulk("Cu", "fcc", a=3.61, cubic=True)]
    for i, atoms in enumerate(batch):
        atoms.rattle(0.045, seed=seed + i)
    return batch


def export_heads(checkpoint):
    import torch
    from turbomace.export.mace_export import export_model

    source = torch.load(checkpoint, weights_only=False, map_location="cpu")
    print("trained heads", source.heads, flush=True)
    return [export_model(source, head=head) for head in source.heads]


def replace(base, key, weights):
    tensor = np.asarray(base.tensors[key], dtype=float).copy()
    tensor.flat[:len(weights)] = weights
    return Program(dict(base.meta), base.ops, {**base.tensors, key: tensor})


def fit(base, teacher):
    """Distil MH-1 forces into bootstrap fits of 1..4 OMAT weights for five members.

    The fourth independent coefficient can span the entire five-member affine hull.
    These are controlled timing inputs, not DFT labels or new potentials for use.
    """
    energy = next(op for op in base.ops if op.op == "energy")
    key = next(op.params["w0"] for op in base.ops if op.op == "linear" and op.output in energy.inputs)
    original = np.asarray(base.tensors[key], dtype=float).ravel()[:4]
    train = [a for i in range(8) for a in structures(510 + 2*i)]
    options = dict(radial="exact", precision="fp64")
    targets = load(teacher, **options).compute(train, stress=False)["forces"]
    ref = load(base, **options).compute(train, stress=False)["forces"]
    design = []
    for direction in np.eye(4):
        model = load(replace(base, key, original + direction), **options)
        design.append(model.compute(train, stress=False)["forces"] - ref)
    x = np.stack(design, axis=-1)
    rng = np.random.default_rng(959)
    samples = rng.integers(len(ref), size=(5, len(ref)))
    out = {"key": key}
    for width in range(1, 5):
        heads = []
        for ids in samples:
            a = x[ids, :, :width].reshape(-1, width)
            y = (targets - ref)[ids].ravel()
            coeff = np.linalg.solve(a.T @ a + 1e-4 * np.eye(width), a.T @ y)
            heads.append(original[:width] + coeff)
        assert np.linalg.matrix_rank(heads - heads[0]) == width
        out[str(width)] = np.array(heads)
    return out


def prepare(checkpoint, omat, folder):
    folder.mkdir(parents=True, exist_ok=True)
    programs = export_heads(checkpoint)
    for i, p in enumerate(programs):
        p.save(str(folder / f"head-{i}.tmace"))
    # The OMAT-PBE task supplies force labels through TurboMACE.
    teacher = next(p for p in programs if p.meta["head"] == "omat_pbe")
    np.savez(folder / "fits.npz", **fit(Program.load(omat), teacher))
    (folder / "count").write_text(str(len(programs)))


def inputs(folder, omat, width):
    if width == 0:
        return [Program.load(str(folder / f"head-{i}.tmace"))
                for i in range(int((folder / "count").read_text()))]
    base = Program.load(omat)
    with np.load(folder / "fits.npz") as data:
        return [replace(base, data["key"].item(), row) for row in data[str(width)]]


def md(model, batch, steps):
    return MD(model, ensemble=NVE(), seed=791, timestep=0.25, log_interval=1, trajectory_interval=1).run(
        [a.copy() for a in batch], temperature=150, steps=steps)


def compare(ref, actual, keys):
    errors = {}
    for key in keys:
        a, b = np.asarray(actual[key]), np.asarray(ref[key])
        np.testing.assert_allclose(a, b, atol=2e-9, rtol=1e-12, equal_nan=False, err_msg=key)
        errors[key] = float(np.max(abs(a - b)))
    return errors


def finite_difference(model, atoms):
    """Check force and normal strain against a fourth-order energy derivative."""
    result = model.compute(atoms)
    out = {}
    for component in ("x", "strain"):
        h = 1e-4
        values = []
        for i in (-2, -1, 1, 2):
            a = atoms.copy()
            if component == "x":
                a.positions[0, 0] += i * h
                expected = -result["forces"][0, 0]
            else:
                a.set_cell(a.cell.array @ np.diag([1 + i*h, 1, 1]), scale_atoms=True)
                expected = result["stress"][0, 0] * atoms.get_volume()
            values.append(model.compute(a)["energy"])
        observed = np.dot([1, -8, 8, -1], values) / (12*h)
        np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=0, equal_nan=False)
        out[component] = float(abs(observed - expected))
    return out


def validate(models, width, steps):
    """Compare all requested outputs, including dynamic fallbacks at evaluation time."""
    direct = Committee(models)
    candidate = Committee(models, affine=True) if width else direct.mean_model()
    batch = structures(791)
    ref = direct.compute(batch, node_energy=True)
    if width:
        with ExitStack() as stack:
            spies = [stack.enter_context(patch.object(m, "_compute_built", wraps=m._compute_built))
                     for m in models]
            got = candidate.compute(batch, node_energy=True)
        assert got.keys() == ref.keys()
        used = [i for i, spy in enumerate(spies) if spy.called]
        selected = None if candidate._basis is None else candidate._basis[0].tolist()
        print(json.dumps(dict(basis=selected, used=used, direct=len(used) == len(models),
                              errors=compare(ref, got, ref))), flush=True)
    else:
        for order, c in (("forward", candidate), ("reverse", Committee(models[::-1]).mean_model())):
            result = c.compute(batch, node_energy=True)
            keys = ("energy", "forces", "node_energy", "stress")
            print(json.dumps(dict(order=order, errors=compare(ref, result, keys),
                                  fd=[finite_difference(c, a) for a in batch])), flush=True)
    runs = md(direct, batch, steps)
    for a, b in zip(runs, md(candidate, batch, steps)):
        assert a.steps == b.steps == steps and not a.failed and not b.failed
        keys = ["energy", "force_dev"] if width else ["energy"]
        print(json.dumps(dict(positions=compare(vars(a), vars(b), ["trajectory"]),
                              logs=compare(a.log, b.log, keys))), flush=True)
    if width:
        peak = max(r.log["force_dev"].max() for r in runs)
        for limit in (np.nextafter(peak, 0.), peak, np.nextafter(peak, np.inf)):
            a, b = [md(Committee(models, affine=f, max_force_dev=limit), batch, steps)
                    for f in (False, True)]
            for x, y in zip(a, b):
                assert (x.failed, x.steps) == (y.failed, y.steps)
                np.testing.assert_array_equal(x.atoms.positions, y.atoms.positions)
            print(json.dumps(dict(peak=float(peak), limit=float(limit),
                                  stopped=[bool(r.failed) for r in a])), flush=True)


def measure(programs, args):
    """Measure one mode in a fresh Linux process, starting from exported programs."""
    import os
    import resource
    import torch
    from turbomace.committee import mean_model

    def clock():
        if args.device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    batch = structures(791)
    screen = [a for j in range(8) for a in structures(830 + 2*j)]
    t = clock()
    if args.mode == "mean":
        model = mean_model(programs, device=args.device)
    else:
        members = [load(p, device=args.device) for p in programs]
        model = Committee(members, affine=args.mode == "affine")
    start = clock()
    model.compute(batch, node_energy=True)
    first = clock()
    stats = dict(width=args.width, mode=args.mode, device=args.device, pid=os.getpid(),
                 setup=start-t, first=first-start, steps=args.steps, calls=args.calls)
    for name, frames in (("warm", batch), ("screen", screen)):
        model.compute(frames, node_energy=True)
        stats[name] = []
        for _ in range(args.repeats):
            t = clock()
            for _ in range(args.calls):
                model.compute(frames, node_energy=True)
            stats[name].append((clock() - t) / args.calls)
    stats["screen_size"] = len(screen)
    stats["md"] = []
    for _ in range(args.repeats):
        t = clock()
        runs = md(model, batch, args.steps)
        stats["md"].append(clock() - t)
        assert all(r.steps == args.steps and not r.failed for r in runs)
    stats["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="trusted MACE-MH-1 checkpoint for export")
    parser.add_argument("--omat", help="OMAT .tmace program for bootstrap fits")
    parser.add_argument("--cache", type=Path, help="directory for prepared heads and fitted coefficients")
    parser.add_argument("--width", type=int, choices=range(5), default=0,
                        help="zero for trained MH-1 heads or 1..4 for fitted OMAT coefficients")
    parser.add_argument("--mode", choices=("prepare", "validate", "direct", "affine", "mean"),
                        default="validate")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=30)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if min(args.repeats, args.calls, args.steps) < 1:
        parser.error("calls, repeats and steps must be positive")
    if args.mode == "prepare":
        if not (args.checkpoint and args.cache and args.omat):
            parser.error("prepare requires a checkpoint, --cache and --omat")
        return prepare(args.checkpoint, args.omat, args.cache)
    if args.width and (not args.cache or not args.omat):
        parser.error("fitted committees require --cache and --omat")
    if not args.cache and not args.checkpoint:
        parser.error("supply a prepared --cache or a checkpoint")
    programs = inputs(args.cache, args.omat, args.width) if args.cache else export_heads(args.checkpoint)
    if args.mode == "validate":
        validate([load(p, device=args.device) for p in programs], args.width, args.steps)
    else:
        measure(programs, args)


if __name__ == "__main__":
    main()
