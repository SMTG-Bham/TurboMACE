"""Deterministic CUDA inference workload matrix. See bench/README.md for scope."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import traceback

import numpy as np


@dataclass(frozen=True)
class Case:
    system: str
    n: int
    motion: str = "smooth"
    api: str = "list"
    outputs: str = "efs"
    batch: int = 1


# Incomplete cells remove the last site. The two upper boundaries add an
# interstitial instead, keeping the same volume on both sides of the cut.
CELLS = {
    8: (1, 1, 1), 32: (2, 2, 1), 63: (2, 2, 2), 64: (2, 2, 2), 96: (3, 2, 2),
    127: (4, 2, 2), 128: (4, 2, 2), 192: (4, 3, 2), 215: (3, 3, 3), 216: (3, 3, 3),
    255: (4, 4, 2), 256: (4, 4, 2), 384: (4, 4, 3), 512: (4, 4, 4),
    1000: (5, 5, 5), 1728: (6, 6, 6), 4096: (8, 8, 8), 8000: (10, 10, 10),
    13824: (12, 12, 12), 13825: (12, 12, 12), 14976: (12, 12, 13),
    17576: (13, 13, 13), 17577: (13, 13, 13), 32768: (16, 16, 16),
}


# Each batch has four Si128 systems. Keep the compressed structure
# at position zero identical as ambient neighbours are replaced.
DENSITY = {f"Si-batch-{k}": k for k in range(5)}
DENSITY.update({"Si-compressed": 1, "Si-contact": 1})


def matrix(section):
    if section == "mixed-density":
        return [Case(f"Si-batch-{k}", 128, "static", "device_graph", "efs+node", batch=4) for k in range(5)] + [
            Case("Si-contact", 512, "static", "device_graph", "efs+node"),
            *(Case("Si-compressed", n, "static", "device_graph", "efs+node") for n in (512, 1000, 4096))]
    if section == "scale":
        return [Case("MgO", n) for n in CELLS]
    if section == "systems":
        return [Case(k, n) for k, ns in {
            "Si": [8, 64, 216, 512, 1000, 1728, 4096, 8000, 32768],
            "Cu": [32, 256, 864, 2048, 4000],
            "NiAl": [32, 256, 864, 2048, 4000],
            "SrTiO3": [40, 320, 1080, 2560, 5000],
            "LiH": [64, 216, 512, 1000, 4096],
            "sheet": [32, 128, 512, 2048, 8192],
            "slab": [128, 512, 2048],
            "cluster": [32, 256, 864],
            "sheared": [64, 512, 1000, 4096],
            "vacancies": [60, 480, 960, 3840],
        }.items() for n in ns]
    if section == "motion":
        return [Case("MgO", n, mode, api)
                for n in (64, 216, 1000, 4096)
                for mode in ("smooth", "strain", "jump", "fast")
                for api in ("list", "fresh", "skin")]
    if section == "interfaces":
        cases = [Case("MgO", n, api=api)
                 for n in (64, 128, 512, 1000, 4096)
                 for api in ("list", "bare", "ase", "host_graph", "device_graph")]
        cases += [Case("MgO", n, outputs=o)
                  for n in (64, 1000, 4096) for o in ("e", "ef")]
        cases += [Case("MgO", n, "static", api)
                  for n in (64, 1000, 4096) for api in ("list", "bare")]
        cases += [Case("MgO", n, "ideal", api)
                  for n in (64, 1000, 4096) for api in ("list", "bare")]
        cases += [Case("MgO", 64, api=api, batch=b)
                  for b in (2, 4, 8, 16, 32) for api in ("batch", "serial")]
        return cases
    if section == "models":
        return [Case(k, n) for k in ("Si", "MgO") for n in (32, 64, 128, 216, 512, 1000, 4096, 8000)] + [
            Case("SrTiO3", 1080), Case("Cu", 864), Case("sheet", 512),
            Case("MgO", 1000, "jump"), Case("MgO", 1000, "strain"), Case("MgO", 1000, api="ase")]
    if section == "precision":
        return [Case(s, n) for s, n in (("Si", 64), ("MgO", 64), ("MgO", 512),
                                         ("MgO", 1000), ("SrTiO3", 320), ("sheet", 512))]
    if section == "public":
        return [Case("MgO", n, motion, api)
                for n in (64, 216, 512, 1000, 1728, 4096)
                for motion, api in (("smooth", "list"), ("smooth", "ase"))] + [
                    Case("MgO", 1000, mode) for mode in ("strain", "jump", "fast")]
    if section == "public-large":
        return [Case("MgO", n) for n in (8, 128, 256, 8000, 17576, 17577, 32768)]
    if section == "public-materials":
        return [Case(s, n) for s, n in (
            ("Si", 64), ("Si", 1000), ("Si", 4096), ("Cu", 864), ("NiAl", 864),
            ("SrTiO3", 1080), ("LiH", 1000), ("sheared", 1000), ("vacancies", 960),
            ("sheet", 512), ("slab", 512), ("cluster", 256))]
    if section == "smoke":
        return [Case("MgO", 64, api=api) for api in ("list", "bare", "host_graph", "device_graph", "ase", "skin")] + [
            Case("MgO", 64, outputs="e"), Case("MgO", 64, outputs="ef"),
            Case("MgO", 64, api="batch", batch=2), Case("MgO", 64, api="serial", batch=2),
            Case("sheet", 32), Case("cluster", 32), Case("MgO", 64, "strain")]
    raise ValueError(section)


def fixture(c, j=0):
    from ase import Atoms, Atom
    from ase.build import bulk, graphene

    s, n = c.system, c.n
    if s in DENSITY:
        a = bulk("Si", "diamond", a=4.20 if j < DENSITY[s] else 5.43, cubic=True) * CELLS[n]
        a.rattle(.02, seed=917 + j)
        if s == "Si-contact":
            delta = a.positions[1] - a.positions[0]
            a.positions[1] = a.positions[0] + delta * (1.30 / np.linalg.norm(delta))
        return a
    if s in ("Si", "MgO", "sheared", "LiH", "vacancies"):
        material = "MgO" if s in ("sheared", "vacancies") else s
        size = {60: 64, 480: 512, 960: 1000, 3840: 4096}.get(n, n)
        lattice = {"Si": 5.43, "MgO": 4.21, "LiH": 4.08}[material]
        a = bulk(material, "diamond" if s == "Si" else "rocksalt",
                 a=lattice, cubic=True) * CELLS[size]
        if s == "vacancies":
            del a[np.random.default_rng(5).choice(len(a), len(a) - n, replace=False)]
        elif len(a) > n:
            del a[-1]
        elif len(a) < n:
            a.append(Atom("O", [lattice / 4] * 3))
        if s == "sheared":
            a.set_cell(a.cell.array @ np.array([[1., .18, 0.], [0., 1., .07], [0., 0., 1.]]),
                       scale_atoms=True)
    elif s in ("Cu", "NiAl", "slab", "cluster"):
        a = bulk("Cu" if s != "NiAl" else "Ni", "fcc", a=3.61, cubic=True)
        if s == "slab":
            d = round((n / 8)**.5)
            a = a * (d, d, 2)
            a.pbc[2] = False
            a.center(vacuum=9., axis=2)
        else:
            a = a * round((n / 4)**(1 / 3))
            if s == "NiAl":
                a.numbers[np.random.default_rng(71).permutation(n)[:n // 4]] = 13
            if s == "cluster":
                a.pbc = False
                a.center(vacuum=9.)
    elif s == "SrTiO3":
        a = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0],
                                              [.5, 0, .5], [0, .5, .5]],
                  cell=[3.905] * 3, pbc=True) * round((n / 5)**(1 / 3))
    elif s == "sheet":
        d = round((n / 2)**.5)
        a = graphene(a=2.46, size=(d, d, 1), vacuum=10.)
    else:
        raise ValueError(s)
    if len(a) != n:
        raise ValueError(f"unexpected size for {s}, got {len(a)} instead of {n}")
    if c.motion != "ideal":
        a.rattle(.015, seed=13+j)
    return a


def frames(a, motion, j=0):
    """32-frame periodic replay. Smooth residuals fit inside a 0.04 Å skin."""
    rng = np.random.default_rng(29 + j)
    t = np.arange(32) * (2*np.pi/32)
    u = rng.uniform(-1., 1., (2, len(a), 3))
    cells = np.repeat(a.cell.array[None], len(t), axis=0)
    xyz = np.repeat(a.positions[None], len(t), axis=0)
    if motion == "jump":
        xyz += rng.uniform(-.12, .12, size=xyz.shape)
    elif motion not in ("static", "ideal"):
        if motion == "strain":
            cells[:, 0, 1] += .024 * np.sin(t)
            cells[:, 2, 2] += .018 * np.cos(t)
            xyz = a.get_scaled_positions(wrap=False) @ cells
        scale = .09 if motion == "fast" else .005
        xyz += scale * (np.sin(t)[:, None, None]*u[0] + np.cos(t)[:, None, None]*u[1])
    # Keep cross-version hashes stable at a precision well below the input noise.
    return np.round(xyz, 11), np.round(cells, 11)



def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def packed(result, c, a):
    from ase.stress import voigt_6_to_full_3x3_stress

    if isinstance(result, tuple):
        energy, forces, v, _ = result
        xx, yy, zz, xy, xz, yz = v
        stress = -np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) / a.get_volume()
    else:
        energy, forces = result["energy"], result.get("forces")
        stress = result.get("stress")
        if "dE_dstrain" in result:
            stress = result["dE_dstrain"] / a.get_volume()
        if stress is not None and np.shape(stress) == (6,):
            stress = voigt_6_to_full_3x3_stress(stress)
    values = [np.asarray(energy, dtype=float).reshape(-1) / c.n]
    if "f" in c.outputs:
        if forces is None:
            raise ValueError("missing forces")
        values.append(np.asarray(forces).reshape(-1, 3))
    if "s" in c.outputs:
        if stress is None:
            raise ValueError("missing stress")
        values.append(np.asarray(stress).reshape(-1, 3, 3))
    return tuple(x.copy() for x in values)


def errors(x, y):
    if len(x) != len(y) or any(a.shape != b.shape for a, b in zip(x, y)):
        raise ValueError("output shape mismatch")
    values = [float(np.abs(a-b).max()) for a, b in zip(x, y)]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite outputs")
    return values


def _density_values(out, c, volumes):
    """Preserve system boundaries for both local quantities and virials."""
    n, b = c.n, c.batch
    energy, site, forces, virial = (np.asarray(out[k]) for k in ("energy", "node_energy", "forces", "dE_dstrain"))
    if (energy.shape, site.shape, forces.shape, virial.shape) != ((b,), (b*n,), (b*n, 3), (b, 3, 3)):
        raise ValueError("unexpected density output shape")
    values = (energy[:, None] / n, site.reshape(b, n), forces.reshape(b, 3*n), virial.reshape(b, 9) / volumes[:, None])
    if not all(np.isfinite(a).all() for a in values):
        raise ValueError("nonfinite density outputs")
    return tuple(a.copy() for a in values)


def density_case(model, oracle, c, repeats=3):
    """Accuracy only. Use the same ordered graph for both precisions."""
    from turbomace.neighbors import build_graph

    aa = [fixture(c, j) for j in range(c.batch)]
    volumes = np.array([a.get_volume() for a in aa])
    g, *_ = build_graph(aa, model.r_max + .015, model.species_of)
    counts = np.bincount(g.system[g.receiver], minlength=c.batch)
    if not (g.system[g.sender] == g.system[g.receiver]).all():
        raise ValueError("edge crosses systems in a density batch")
    h = hashlib.sha256()
    for a in (g.positions, g.species, g.system, g.sender, g.receiver, g.shifts, volumes):
        h.update(a.tobytes())
    ref_graph = oracle.device_graph(g, repeated=False)
    ref = _density_values(oracle.compute_graph(ref_graph, node_energy=True), c, volumes)
    dg = model.device_graph(g, repeated=False)
    trials = []
    for _ in range(repeats):
        got = _density_values(model.compute_graph(dg, node_energy=True), c, volumes)
        # A close contact in one system must not dilute errors in the others.
        trials.append([np.max(np.abs(x - y), axis=1) for x, y in zip(got, ref)])
    peak = np.max(trials, axis=0)
    keys = ("energy_ev_atom", "site_ev", "force_ev_a", "stress_ev_a3")
    return dict(**asdict(c), atoms=c.n*c.batch, edges=len(g.sender), fixture=h.hexdigest(),
                edges_per_atom=len(g.sender)/(c.n*c.batch), edges_by_system=counts.tolist(), volume_a3=volumes.tolist(),
                repeats=repeats, max_abs_error={key: v.tolist() for key, v in zip(keys, peak)},
                spline_error=model.spline_error, notices=list(model.notices))


def case_run(model, c, competitor=None, oracle=None, blocks=None):
    import resource
    import torch
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    sync = torch.cuda.synchronize
    aa = [fixture(c, j) for j in range(c.batch)]
    a = aa[0]
    data = [frames(x, c.motion, j) for j, x in enumerate(aa)]
    h = hashlib.sha256()
    for x, (positions, cells) in zip(aa, data):
        for array in (x.numbers.astype("<i4"), x.pbc, positions, cells):
            h.update(array.tobytes())

    def move(i):
        for x, (positions, cells) in zip(aa, data):
            x.positions[:] = positions[i]
            if c.motion == "strain":
                x.cell[:] = cells[i]

    move(0)
    n = c.n * c.batch
    # The topology count is taken outside the timed section at the physical cutoff.
    start = time.perf_counter()
    graph, *_ = build_graph(aa, model.r_max, model.species_of)
    graph_ms = (time.perf_counter()-start)*1e3
    edges = len(graph.sender)
    if c.api in ("host_graph", "device_graph"):
        if c.motion != "smooth":
            raise ValueError("graph benchmark requires bounded displacement")
        graph, *_ = build_graph(aa, model.r_max + .04, model.species_of)
        if c.api == "device_graph":
            graph = model.device_graph(graph, repeated=False)
    else:
        del graph
    kw = dict(forces="f" in c.outputs, stress="s" in c.outputs)
    if c.api == "ase":
        calculator = TurboMACECalculator(model)
    numbers = np.asarray(a.numbers, dtype=np.int32)
    pbc = np.asarray(a.pbc, dtype=bool)
    props = ["energy", "forces", "stress"]
    skin = {"fresh": 0., "skin": .16}.get(c.api)

    def turbo():
        if c.api == "ase":
            calculator.calculate(a, properties=props)
            return calculator.results
        if c.api in ("host_graph", "device_graph"):
            graph.positions = a.positions
            return model.compute_graph(graph, forces=True, virial=True)
        if c.api == "serial":
            return [model.compute([x], **kw) for x in aa]
        return model.compute(a if c.api == "bare" else aa, skin=skin, **kw)

    def other():
        if c.api == "ase":
            competitor.calculate(a, properties=props)
            return competitor.results
        return competitor.evaluator.compute(a.positions, numbers, a.cell.array, pbc)

    def output(result):
        if c.api == "serial":
            return tuple(np.concatenate(items) for items in zip(*(packed(r, c, x) for r, x in zip(result, aa))))
        return packed(result, c, a)

    count = blocks or (3 if n >= 8000 else 5)
    calls = {"tm": turbo}
    if competitor is not None:
        calls["sx"] = other
        count = blocks or 6
    times = {key: [] for key in calls}
    first = {}
    model._auto_nl = model._auto_probe = None
    torch.cuda.reset_peak_memory_stats()
    used = []

    def snapshot():
        free, total = torch.cuda.mem_get_info()
        used.append(total - free)

    for key, call in calls.items():
        move(0)
        sync()
        start = time.perf_counter_ns()
        call()
        sync()
        first[key] = (time.perf_counter_ns()-start)/1e6
        for i in range(32):
            move(i)
            call()
        sync()
        snapshot()

    for block in range(count):
        for key in (list(calls) if block % 2 == 0 else list(calls)[::-1]):
            call = calls[key]
            sync()
            start = time.perf_counter_ns()
            for i in range(32):
                move(i)
                call()
            sync()
            times[key].append((time.perf_counter_ns()-start)/32e6)
            snapshot()

    row = dict(**asdict(c), atoms=n, edges=edges, fixture=h.hexdigest(), graph_build_ms=graph_ms,
               first_ms=first, samples_ms=times, peak_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
               torch_peak_B=torch.cuda.max_memory_allocated(), device_used_B=max(used))
    # Copy the sampled results before another call can recycle output storage.
    observed = {}
    hits = 0
    for i in range(32):
        move(i)
        old = model._auto_nl
        result = turbo()
        hits += int(old is not None and old is model._auto_nl)
        if i in (0, 15, 31):
            observed[i] = {"tm": output(result)}
    if competitor is not None:
        for i in range(32):
            move(i)
            result = other()
            if i in observed:
                observed[i]["sx"] = output(result)
    diffs = {k: [] for k in calls}
    cpu = []
    for i, values in observed.items():
        move(i)
        ref = packed(model.compute(aa, skin=0., **kw), c, a)
        for key in calls:
            diffs[key].append(errors(values[key], ref))
        if oracle is not None and i == 0:
            cpu = errors(values["tm"], packed(oracle.compute(aa, **kw), c, a))
    row["fresh_max"] = {k: np.max(v, axis=0).tolist() for k, v in diffs.items()}
    row["cpu_max"] = cpu
    row["notices"] = list(model.notices)
    row["hits"] = hits if c.api in ("list", "bare") and "f" in c.outputs else None
    return row


def selected(sections, systems=None):
    cases = [(section, c) for section in sections for c in matrix(section)
             if not systems or c.system in systems]
    if not cases or (systems and set(systems) - {c.system for _, c in cases}):
        raise ValueError("system absent from selected sections")
    return cases


def load_model(path, revision, script, precision="fp32", radial="spline"):
    import ase
    import torch
    import turbomace

    pkg = Path(turbomace.__file__).parent
    meta = dict(gpu=torch.cuda.get_device_name(), host=platform.node(), revision=revision,
                job=os.environ.get("SLURM_JOB_ID"), model_sha=digest(path),
                extension_sha=digest(next(pkg.glob("_core*.so"))), driver_sha=digest(script),
                workload_sha=digest(__file__),
                api_sha=digest(pkg/"model.py"), policy_sha=digest(pkg/"_auto_skin.py"),
                precision=precision, radial=radial, torch=torch.__version__, ase=ase.__version__,
                numpy=np.__version__, cuda=torch.version.cuda, python=platform.python_version())
    start = time.perf_counter()
    model = turbomace.load(str(path), device="cuda", precision=precision, radial=radial)
    torch.cuda.synchronize()
    meta["load_s"] = time.perf_counter()-start
    meta["budget_B"] = model.spline_mem_budget
    return model, meta


def main():
    import torch
    import turbomace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--section", required=True, nargs="+")
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp64", "mixed"))
    parser.add_argument("--radial", default="spline", choices=("spline", "exact"))
    parser.add_argument("--public-model", type=Path)
    parser.add_argument("--systems", nargs="+", help="limit to listed fixture names")
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    density = "mixed-density" in args.section
    if density and (len(args.section) != 1 or args.precision != "mixed" or args.radial != "spline"):
        parser.error("run mixed-density separately with --precision mixed --radial spline")
    public = [s.startswith("public") for s in args.section]
    if any(public) != bool(args.public_model) or (any(public) and not all(public)):
        parser.error("run public sections separately and supply --public-model for these only")
    if args.public_model and (args.precision != "fp32" or args.radial != "spline"):
        parser.error("public comparisons require fp32 spline")
    try:
        cases = selected(args.section, args.systems)
    except ValueError as exc:
        parser.error(str(exc))
    if args.blocks is not None and args.blocks < 1:
        parser.error("blocks must be positive")
    model, meta = load_model(args.model, args.revision, __file__, args.precision, args.radial)
    sx = None
    if args.public_model:
        from importlib.metadata import version
        from symmetrix.experimental import MACEFoundation

        sx = MACEFoundation(str(args.public_model), device="cuda", dtype="float32")
        meta.update(public_sha=digest(args.public_model), public_version=version("symmetrix"))
    if density:
        switches = ("TM_LIN_SMALL_N", "TM_MX_BFWD", "TM_MX_K32", "TM_DETERMINISTIC", "TM_CONV_ATOMIC", "TM_GRAPH")
        meta.update(reference="CUDA fp64 exact", selectors={k: os.getenv(k) for k in switches})
    print(json.dumps({"metadata": meta}), flush=True)
    oracle = None
    if density:
        oracle = turbomace.load(str(args.model), device="cuda", precision="fp64", radial="exact")
    elif "precision" in args.section:
        oracle = turbomace.load(str(args.model), device="cpu", precision="fp64", radial="exact")
    failures = 0
    for section, c in cases:
        try:
            if density:
                result = density_case(model, oracle, c, args.blocks or 3)
            else:
                result = case_run(model, c, sx if section.startswith("public") else None,
                                  oracle if section == "precision" else None, args.blocks)
            print(json.dumps(dict(section=section, **result), allow_nan=False), flush=True)
        except Exception as exc:
            failures += 1
            traceback.print_exc()
            print(json.dumps(dict(section=section, **asdict(c), error=str(exc))), flush=True)
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"{failures} failed cases")


if __name__ == "__main__":
    main()
