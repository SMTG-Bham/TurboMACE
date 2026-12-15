"""Time the moving-host and complete NVE cases of #777 on one CUDA device.

Run python -m bench.moving_graph_777 --model mpa0.tmace. Native host and
prepared calls use the same Verlet search and rebuild rule. For fixed-cell
NVE all host variants use the same Verlet integrator, seed and logging.
"""
import argparse
import json
import resource
import time

import numpy as np
import torch
from ase import units
from ase.build import bulk

import turbomace as tm
from bench.ase_overhead import srtio3
from bench.resident_graph_777 import FixedCellGraph, _errors
from turbomace.md import Langevin, MD, NVE, NVT
from turbomace.neighbors import SkinGraphBuilder, build_graph


class Prepared:
    """Use the ASE engine's integer images and displacement/strain bound."""

    def __init__(self, model, skin=.5):
        self.model = model
        self.skin = skin
        self.builder = SkinGraphBuilder(model.r_max, model.species_of, skin, "cuda", cuda=True)
        self.builder.device_lists = 1 << 18
        self.model._skin_nl = None

    def __call__(self, atoms):
        self.builder._size_skin(atoms)
        out = self.model.compute(atoms, skin=self.builder.skin)
        self.builder = self.model._skin_nl
        return out


def emit(**values):
    free, total = torch.cuda.mem_get_info()
    values.update(peak_torch=torch.cuda.max_memory_allocated(),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  device_used=total - free)
    print(json.dumps(values), flush=True)
    return values


def host(model, g, a):
    out = model.compute_graph(g, forces=True, virial=True)
    return {"energy": out["energy"][0], "forces": out["forces"],
            "stress": out["dE_dstrain"][0] / a.get_volume()}


def validate(model):
    a = srtio3(4)
    a.cell[1, 0] = .4
    test = Prepared(model)
    errors = {}
    for i in range(12):
        a.cell[1, 0] += .001
        a.positions[2] += .002
        if i == 5:
            a.positions[0] += a.cell[1]
        if i == 8:
            a.numbers[[0, 1]] = a.numbers[[1, 0]]
        actual = test(a)
        g, *_ = build_graph([a], model.r_max, model.species_of)
        for key, err in _errors(actual, host(model, g, a), 1e-4 if model.precision == "fp32" else 1e-10).items():
            errors[key] = max(errors.get(key, 0), err)
    assert test.builder.n_builds == 3
    a.positions[0] = a.positions[1]
    # Both a newly built graph and the prepared path must diagnose the
    # collision. An unrelated RuntimeError is a benchmark failure.
    messages = {}
    for name, evaluate in (("fresh", lambda: build_graph([a], model.r_max, model.species_of)),
                           ("prepared", lambda: test(a))):
        try:
            evaluate()
        except (ValueError, RuntimeError) as exc:
            if "coincident" not in str(exc):
                raise
            messages[name] = str(exc)
        else:
            raise AssertionError(f"{name} list accepted coincident atoms")
    return emit(check="deforming", precision=model.precision, errors=errors,
                coincident=messages["prepared"], fresh_coincident=messages["fresh"])


def moving(model, cells, count, *, include_ase=False):
    a = srtio3(cells)
    cell, x = a.cell.array.copy(), a.positions.copy()
    frames = [(cell + np.diag([.006*np.sin(i), 0, 0]), x + .0003*np.cos(i + x)) for i in range(count)]
    # Build the reference independently of every timed skin list.
    ref = {}
    for i in (0, count - 1):
        a.cell, a.positions = frames[i]
        g, *_ = build_graph([a], model.r_max, model.species_of)
        ref[i] = host(model, g, a)
    modes = ("host", "resident", "prepared")
    if include_ase:
        from turbomace.ase import TurboMACECalculator

        modes += ("ase",)
    rows = []
    for order in (modes, reversed(modes)):
        for mode in order:
            builder = Prepared(model)
            if mode == "host":
                builder.builder.device_lists = 0
            elif mode == "ase":
                a.calc = TurboMACECalculator(model, skin=builder.skin)
            device_graph = None
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            samples, transfer, check = [], 0, {}
            for i, (c, pos) in enumerate(frames):
                a.cell = c
                a.positions = pos
                t = time.perf_counter()
                if mode == "prepared":
                    out = builder(a)
                    transfer += pos.nbytes + c.nbytes
                elif mode == "ase":
                    out = {"energy": a.get_potential_energy(), "forces": a.get_forces(),
                           "stress": a.get_stress(voigt=False)}
                    transfer += pos.nbytes + c.nbytes
                elif mode == "host":
                    g, *_ = builder.builder(a)
                    out = host(model, g, a)
                    transfer += pos.nbytes + g.shifts.nbytes
                else:
                    rec, _, _, _ = builder.builder.topology(a)
                    if device_graph is None or device_graph.version != rec["version"]:
                        g, *_ = builder.builder(a)
                        device_graph = model.device_graph(g, repeated=False)
                        device_graph.version = rec["version"]
                        images = torch.as_tensor(rec["S"], device=model.device, dtype=torch.float64)
                    device_graph.positions = a.positions
                    device_graph.shifts = images @ torch.as_tensor(c, device=model.device)
                    out = host(model, device_graph, a)
                    transfer += pos.nbytes + c.nbytes
                samples.append(1000*(time.perf_counter()-t))
                if i in (0, count-1):
                    check[i] = out
            wall = time.perf_counter() - start
            tol = 1e-4 if model.precision == "fp32" else 1e-10
            errors = [_errors(y, ref[i], tol) for i, y in check.items()]
            builds = a.calc.neighbors.n_builds if mode == "ase" else builder.builder.n_builds
            rows.append(emit(mode=mode, atoms=len(a), ms=wall*1000/count, median_ms=float(np.median(samples)),
                             atom_s=len(a)*count/wall, rebuilds=builds,
                             geometry_bytes_per_call=transfer//count, errors=errors, samples=samples))
            a.calc = None
    return rows


def dynamics(model, a, tag, temperature, steps):
    rng = np.random.default_rng(7)
    m = a.get_masses()[:, None]
    v = rng.normal(size=a.positions.shape) * np.sqrt(units.kB*temperature/m)
    v -= (m*v).sum(0)/m.sum()
    a.set_velocities(v)
    dt = .5 * units.fs
    modes = ("driver", "prepared", "outer", "direct", "pruned")
    gold = None
    # Warm driver setup once. Both timed runs still start from scratch.
    MD(model, ensemble=NVE(), timestep=.5, log_interval=10).run(a, temperature=temperature, steps=10)
    for order in (modes, reversed(modes)):
        for name in order:
            b = a.copy()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            builds = prunes = None
            if name == "driver":
                out = MD(model, ensemble=NVE(), timestep=.5, log_interval=10).run(
                    b, temperature=temperature, steps=steps)
                assert not out.failed and out.steps == steps
                final = out.atoms.positions.copy()
                energies = out.log["conserved"]
            else:
                if name == "prepared":
                    graph = Prepared(model, "auto")
                else:
                    graph = FixedCellGraph(model, b, .14 if name == "direct" else .5,
                                           .14 if name == "pruned" else None)
                vel = v.copy()
                energies = []
                for i in range(steps+1):
                    if i:
                        vel += .5*dt*res["forces"]/m
                        b.positions += dt*vel
                    res = graph(b) if name == "prepared" else host(model, graph.graph(b.positions), b)
                    if i:
                        vel += .5*dt*res["forces"]/m
                    if i % 10 == 0 or i == steps:
                        energies.append(res["energy"] + .5*np.sum(m*vel**2))
                final = b.positions.copy()
                builds = graph.builder.n_builds if name == "prepared" else graph.rebuilds
                prunes = getattr(graph, "prunes", 0)
            torch.cuda.synchronize()
            wall = time.perf_counter()-t
            if gold is None:
                gold = final
            err = float(np.max(np.abs(final-gold)))
            emit(mode=name, phase=tag, atoms=len(a), temperature=temperature, steps=steps,
                 seconds=wall, steps_s=steps/wall, atom_s=steps*len(a)/wall, rebuilds=builds,
                 prunes=prunes, position_error=err, energy_range_atom=float(np.ptp(energies)/len(a)))
            assert np.isfinite(err) and err < .002


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    for precision in ("fp64", "fp32"):
        model = tm.load(args.model, device="cuda", precision=precision)
        validate(model)
    if args.profile:
        moving(model, 8, 4)
        return
    for cells in (2, 8, 20):
        moving(model, cells, 40)
    crystal = srtio3(12)
    melt = bulk("Al", "fcc", a=4.25, cubic=True) * 9
    warm = MD(model, ensemble=NVT(Langevin(friction=.02)), timestep=1., seed=42).run(
        melt, temperature=2400., steps=1200)
    assert not warm.failed
    delta = warm.atoms.positions - melt.positions
    emit(check="melt", msd=float(np.mean(np.sum(delta**2, axis=1))))
    liquid = warm.atoms.copy()
    for a, tag, temp in [(crystal, "oxide", 300), (crystal, "oxide", 1200),
                         (liquid, "Al", 1400), (liquid, "Al", 2400)]:
        dynamics(model, a, tag, temp, args.steps)


if __name__ == "__main__":
    main()
