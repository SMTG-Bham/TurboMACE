"""Which decimal-lattice crystals and workflow frames the exact CUDA crystal path accepts (#1024, from #788).

``model.compute`` on SM100 recognises a cell that is an exact ASE repeat of a small unit (``_crystal.try_crystal``,
4,096 to 131,072 atoms) and evaluates only the unit. Acceptance is bitwise: every position must equal the unit
translated, with at most one ulp of slack per axis on diagonal cells, and later frames must be exact affine images
of the reference. This script measures two things on one GPU:

* ``build``: how often decimal lattice constants survive common ways of building a crystal: ASE repeats with
  cubic and unequal repeat counts, orthorhombic cells with unequal edge vectors, skew primitive cells,
  ``make_supercell``, file round trips (extxyz, VASP POSCAR, CIF) and scaling by ``set_cell(scale_atoms=True)``;
* ``workflow``: the fraction of calls accepted in an equation-of-state scan, homogeneous strains for elastic
  constants, a cell relaxation of the perfect crystal, finite-displacement phonon frames and a rattled MD frame,
  and whether the same frames reach the check at all through the ASE calculator;
* ``reject``: the warm-call cost of the check on static structures it rejects (a file round trip, a scaled cell, a
  rattled cell) at 4,096 and 32,768 atoms;
* ``sequence`` (#1025, from #877): 200-frame sequences of exact repeats of a moving unit (internal motion, homogeneous
  strain, both) and alternations between two motifs, with the host time spent in ``_PreparedCell.match``,
  ``_motif`` and ``_basis_graph`` per frame;
* ``defect`` (#1025, from #877): a vacancy in 32,768-site Si hopping every 1, 4, 16 or 64 calls (the static-defect
  path, ``try_subset``) and two Si slabs alternating every 1 or 8 frames;
* ``strain`` (#1025, from #877): which path ``prepare_crystal_strain`` takes (direct periodic basis, resident
  classifier or an error) on several cell layouts, its preparation and call times, and its error against ``compute``
  on the deformed cell for random deformations with ``|F - I|_2 = 0.019``.

For every accepted call the result is compared with ``TM_CRYSTAL_AUTO=0`` on the same structure, and both are timed
(first call on a fresh model, then the median of ``--calls`` repeats).

    python -m bench.crystal_admission $TM_REPEATED_MPA0 --precision fp64 --output crystal.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time

import numpy as np

SI = (5.43, 5.431, 5.4307, 5.43095, 5.468728)
AL = (4.05, 4.0496, 4.04958)


def _ase_repeat(sym, lattice, a, reps):
    from ase.build import bulk

    return bulk(sym, lattice, a=a, cubic=True) * reps


def builds():
    """(label, atoms) for each construction route."""
    from ase.build import bulk, make_supercell
    from ase.io import read, write

    out = []
    for a in SI:
        out.append((f"Si a={a} cubic*8", _ase_repeat("Si", "diamond", a, (8, 8, 8))))
    for a in AL:
        out.append((f"Al a={a} cubic*11", _ase_repeat("Al", "fcc", a, (11, 11, 11))))
    out.append(("Si a=5.431 cubic*(8,8,10)", _ase_repeat("Si", "diamond", 5.431, (8, 8, 10))))
    out.append(("Si a=5.431 cubic*(8,10,12)", _ase_repeat("Si", "diamond", 5.431, (8, 10, 12))))
    ortho = bulk("Si", "diamond", a=5.431, cubic=True)
    ortho.set_cell(np.diag([5.431, 5.4311, 5.4313]), scale_atoms=True)
    out.append(("Si orthorhombic 5.431/5.4311/5.4313 *8", ortho * (8, 8, 8)))
    out.append(("Si primitive a=5.431 *16", bulk("Si", "diamond", a=5.431) * (16, 16, 16)))
    out.append(("Al primitive a=4.0496 *16", bulk("Al", "fcc", a=4.0496) * (16, 16, 16)))
    prim = bulk("Si", "diamond", a=5.431)
    p = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 8
    out.append(("Si make_supercell(conventional*8)", make_supercell(prim, p)))
    base = _ase_repeat("Si", "diamond", 5.431, (8, 8, 8))
    for fmt, ext in (("extxyz", "xyz"), ("vasp", "vasp"), ("cif", "cif")):
        buf = io.BytesIO() if fmt == "cif" else io.StringIO()  # ASE's CIF writer wants a binary file
        kw = {"direct": True} if fmt == "vasp" else {}
        write(buf, base, format=fmt, **kw)
        buf.seek(0)
        out.append((f"Si a=5.431 cubic*8 via {fmt}", read(io.StringIO(buf.getvalue().decode()) if fmt == "cif"
                                                         else buf, format=fmt)))
    unit_file = io.StringIO()
    write(unit_file, bulk("Si", "diamond", a=5.431, cubic=True), format="vasp", direct=True)
    unit_file.seek(0)
    out.append(("Si unit via vasp, then *8", read(unit_file, format="vasp") * (8, 8, 8)))
    scaled = base.copy()
    scaled.set_cell(base.cell * 1.01, scale_atoms=True)
    out.append(("Si a=5.431 cubic*8, set_cell(x1.01, scale_atoms)", scaled))
    return out


def workflows():
    """(workflow, [atoms per call]) for each workflow."""
    from ase.build import bulk

    base = _ase_repeat("Si", "diamond", 5.431, (8, 8, 8))
    eos = []
    for s in np.linspace(0.97, 1.03, 7):
        at = base.copy()
        at.set_cell(base.cell * s, scale_atoms=True)
        eos.append(at)
    strain = []
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        for e in (-0.01, 0.01):
            eps = np.zeros((3, 3))
            eps[i, j] = eps[j, i] = e / (1 if i == j else 2)
            at = base.copy()
            at.set_cell(base.cell @ (np.eye(3) + eps), scale_atoms=True)
            strain.append(at)
    phonon = []
    for k in range(6):
        at = base.copy()
        at.positions[0, k // 2] += 0.01 * (1 if k % 2 == 0 else -1)
        phonon.append(at)
    rattled = base.copy()
    rattled.rattle(0.01, seed=7)
    prim = bulk("Si", "diamond", a=5.431, cubic=True)
    return [("eos (7 volumes)", eos), ("eos after the unscaled repeat (1 + 7)", [base] + eos),
            ("strain (12 frames)", strain), ("strain after the unstrained repeat (1 + 12)", [base] + strain),
            ("relax", "relax"),
            ("phonon (6 displacements)", phonon), ("rattled frame", [rattled] * 3),
            ("static repeat (8 calls)", [base] * 8), ("unit-cell relax then *8", prim)]


HITS = {"tried": 0, "accepted": 0, "last": False}


def _count_crystal():
    """Wrap ``_crystal.try_crystal`` (``model.compute`` imports it per call) to count attempts and acceptances."""
    from turbomace import _crystal

    if getattr(_crystal.try_crystal, "_counted", False):
        return
    original = _crystal.try_crystal

    def counted(*args, **kwargs):
        out = original(*args, **kwargs)
        HITS["tried"] += 1
        HITS["accepted"] += out is not None
        HITS["last"] = out is not None
        return out

    counted._counted = True
    _crystal.try_crystal = counted
    subset = _crystal.try_subset

    def counted_subset(*args, **kwargs):
        out = subset(*args, **kwargs)
        HITS["subset"] = HITS.get("subset", 0) + (out is not None)
        HITS["last"] = HITS["last"] or out is not None
        return out

    _crystal.try_subset = counted_subset


def call(model, atoms, auto: bool):
    import torch

    os.environ["TM_CRYSTAL_AUTO"] = "1" if auto else "0"
    HITS["last"] = False
    t0 = time.perf_counter()
    out = model.compute(atoms, forces=True, stress=True)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0, HITS["last"]


def compare(a, b, n):
    return {"de_per_atom": abs(float(a["energy"]) - float(b["energy"])) / n,
            "df": float(np.max(np.abs(np.asarray(a["forces"]) - np.asarray(b["forces"])))),
            "ds": float(np.max(np.abs(np.asarray(a["stress"]) - np.asarray(b["stress"]))))}


def run_build(path, precision, label, atoms, calls):
    from turbomace import load

    row = {"study": "build", "label": label, "atoms": len(atoms), "precision": precision}
    outs = {}
    for key in ("auto", "off"):
        model = load(path, device="cuda", precision=precision)
        out, first, ok = call(model, atoms, key == "auto")
        rest = [call(model, atoms, key == "auto") for _ in range(calls)]
        row[f"{key}_first_ms"] = 1e3 * first
        row[f"{key}_median_ms"] = 1e3 * statistics.median(r[1] for r in rest)
        if key == "auto":
            row["accepted_first"], row["accepted_repeats"] = ok, sum(r[2] for r in rest)
        outs[key] = out
    row.update(compare(outs["auto"], outs["off"], len(atoms)))
    return row


def _relax(path, precision, atoms, fmax, steps, pressure=0.0):
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    atoms.calc = TurboMACECalculator(load(path, device="cuda", precision=precision))
    frames = []
    opt = FIRE(FrechetCellFilter(atoms, scalar_pressure=pressure), logfile=None)  # BFGS: a dense 3N+9 Hessian
    opt.attach(lambda: frames.append(atoms.copy()))
    before = dict(HITS)
    opt.run(fmax=fmax, steps=steps)
    through_ase = HITS["tried"] - before["tried"]
    for f in frames:
        f.calc = None
    atoms.calc = None
    return frames, through_ase


def run_workflow(path, precision, name, frames):
    from turbomace import load

    ase_tries = None
    if name.startswith("relax"):  # the frames of an ASE FIRE cell relaxation of the perfect crystal under 1.6 GPa
        frames, ase_tries = _relax(path, precision, _ase_repeat("Si", "diamond", 5.431, (8, 8, 8)), 1e-3, 12, 0.01)
    elif name.startswith("unit"):  # relax the 8-atom cell through ASE, then repeat the result
        unit, _ = _relax(path, precision, frames.copy(), 1e-4, 50)
        frames = [unit[-1] * (8, 8, 8)] * 3
    auto_model = load(path, device="cuda", precision=precision)
    off_model = load(path, device="cuda", precision=precision)
    hits, auto_ms, off_ms, worst = [], [], [], {"de_per_atom": 0.0, "df": 0.0, "ds": 0.0}
    for at in frames:
        out_a, ta, ok = call(auto_model, at, True)
        out_o, to, _ = call(off_model, at, False)
        hits.append(bool(ok))
        auto_ms.append(1e3 * ta)
        off_ms.append(1e3 * to)
        err = compare(out_a, out_o, len(at))
        worst = {k: max(worst[k], err[k]) for k in worst}
    if ase_tries is None:  # the same frames through the ASE calculator: does it reach the crystal path at all?
        from turbomace.ase import TurboMACECalculator

        calc = TurboMACECalculator(auto_model)
        before = HITS["tried"]
        for at in frames:
            at = at.copy()
            at.calc = calc
            at.get_forces()
            at.get_stress()
        ase_tries = HITS["tried"] - before
    return {"study": "workflow", "label": name, "atoms": len(frames[0]), "precision": precision,
            "calls": len(frames), "accepted": int(sum(hits)), "pattern": "".join("x" if h else "." for h in hits),
            "auto_total_ms": sum(auto_ms), "off_total_ms": sum(off_ms), "ase_crystal_tries": ase_tries, **worst}


def run_reject(path, precision, label, atoms, calls):
    """Warm calls on a static structure the crystal check rejects: TM_CRYSTAL_AUTO on against off, in AB/BA order."""
    from turbomace import load

    times = {"auto": [], "off": []}
    for order in (("auto", "off"), ("off", "auto")):
        for key in order:
            model = load(path, device="cuda", precision=precision)
            for _ in range(6):
                call(model, atoms, key == "auto")
            times[key].append(1e3 * statistics.median(call(model, atoms, key == "auto")[1] for _ in range(calls)))
    auto, off = statistics.mean(times["auto"]), statistics.mean(times["off"])
    return {"study": "reject", "label": label, "atoms": len(atoms), "precision": precision, "auto_ms": auto,
            "off_ms": off, "extra_ms": auto - off, "extra_pct": 100 * (auto - off) / off}


def rejects():
    from ase.io import read, write

    out = []
    for reps in (8, 16):
        base = _ase_repeat("Si", "diamond", 5.431, (reps,) * 3)
        buf = io.StringIO()
        write(buf, base, format="extxyz")
        buf.seek(0)
        scaled = base.copy()
        scaled.set_cell(base.cell * 1.01, scale_atoms=True)
        rattled = base.copy()
        rattled.rattle(0.01, seed=7)
        out += [("extxyz round trip", read(buf, format="extxyz")), ("set_cell(x1.01, scale_atoms)", scaled),
                ("rattled 0.01", rattled)]
    return out


def sequences(frames=200):
    """(name, [atoms]) sequences of exact ASE repeats of a moving unit, and alternations between two motifs."""
    from ase.build import bulk

    unit0 = bulk("Si", "diamond", a=5.431, cubic=True)
    rng = np.random.default_rng(877)
    direction = rng.normal(size=(len(unit0), 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]

    def frame(t, internal, strain):
        u = unit0.copy()
        if strain:
            e = 0.005 * np.sin(2 * np.pi * t / 70)
            u.set_cell(unit0.cell.array @ np.diag([1 + e, 1 - e / 2, 1 + e / 3]), scale_atoms=True)
        if internal:
            u.positions += 0.05 * np.sin(2 * np.pi * t / 50 + np.arange(len(u)))[:, None] * direction
        return u * (8, 8, 8)

    out = [(f"{name} ({frames} frames)", [frame(t, i, h) for t in range(frames)])
           for name, i, h in (("internal motion", True, False), ("homogeneous strain", False, True),
                              ("internal + strain", True, True))]
    a = unit0 * (8, 8, 8)
    b = bulk("Si", "diamond", a=5.431) * (16, 16, 16)
    for k in (1, 8):
        out.append((f"alternate two motifs every {k} ({frames} frames)", [a if (t // k) % 2 == 0 else b
                                                                         for t in range(frames)]))
    return out


TIMERS = {}


def _time_crystal():
    """Accumulate host time in the crystal path's verification and topology steps."""
    from turbomace import _crystal

    def wrap(owner, name):
        original = getattr(owner, name)
        if getattr(original, "_timed", False):
            return

        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                TIMERS[name] = TIMERS.get(name, 0.0) + time.perf_counter() - t0
                TIMERS[name + "_n"] = TIMERS.get(name + "_n", 0) + 1

        timed._timed = True
        setattr(owner, name, timed)

    wrap(_crystal, "_motif")
    wrap(_crystal, "_basis_graph")
    wrap(_crystal._PreparedCell, "match")


def defect_sequences(calls=64):
    """A vacancy in 32,768-site Si that hops every k calls, and two Si slabs that alternate (#877)."""
    base = _ase_repeat("Si", "diamond", 5.431, (16, 16, 16))
    rng = np.random.default_rng(877)
    sites = rng.choice(len(base), size=calls, replace=False)

    def vacancy(j):
        at = base.copy()
        del at[int(j)]
        return at

    out = []
    for k in (1, 4, 16, 64):
        cache = {}
        frames = []
        for t in range(calls):
            j = sites[t // k]
            if j not in cache:
                cache[j] = vacancy(j)
            frames.append(cache[j])
        out.append((f"vacancy hopping every {k} calls ({calls} calls)", frames))
    slab_a = _ase_repeat("Si", "diamond", 5.431, (12, 8, 8))
    slab_a.pbc = (True, True, False)
    slab_b = _ase_repeat("Si", "diamond", 5.431, (12, 8, 6))
    slab_b.pbc = (True, True, False)
    for k in (1, 8):
        out.append((f"alternate two slabs every {k} ({calls * 2} frames)",
                    [slab_a if (t // k) % 2 == 0 else slab_b for t in range(calls * 2)]))
    return out


def run_sequence(path, precision, name, frames):
    from turbomace import load

    _time_crystal()
    res = {}
    for key in ("off", "auto"):
        model = load(path, device="cuda", precision=precision)
        call(model, frames[0], key == "auto")  # tables and kernels; the sequence starts warm
        TIMERS.clear()
        hits, times = [], []
        for at in frames:
            _, dt, ok = call(model, at, key == "auto")
            hits.append(bool(ok))
            times.append(1e3 * dt)
        res[key] = (times, hits, dict(TIMERS))
    (t_off, _, _), (t_on, hits, timers) = res["off"], res["auto"]
    n = len(frames)
    return {"study": "sequence", "label": name, "atoms": len(frames[0]), "precision": precision, "frames": n,
            "auto_ms": t_on, "off_ms": t_off, "pattern": "".join("x" if h else "." for h in hits),
            "accepted": int(sum(hits)), "off_median_ms": statistics.median(t_off),
            "auto_median_ms": statistics.median(t_on), "off_total_ms": sum(t_off), "auto_total_ms": sum(t_on),
            "match_ms": 1e3 * timers.get("match", 0.0) / n, "motif_ms": 1e3 * timers.get("_motif", 0.0) / n,
            "motif_calls": timers.get("_motif_n", 0), "basis_ms": 1e3 * timers.get("_basis_graph", 0.0) / n,
            "basis_calls": timers.get("_basis_graph_n", 0)}


def strain_layouts():
    """(label, atoms) cell layouts for prepare_crystal_strain (#877)."""
    from ase import Atoms
    from ase.build import bulk

    ortho = bulk("Si", "diamond", a=5.431, cubic=True)
    ortho.set_cell(np.diag([5.431, 5.4311, 5.4313]), scale_atoms=True)
    bto = Atoms("BaTiO3", cell=np.eye(3) * 4.0, pbc=True,
                scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * (16, 16, 16)
    slab = _ase_repeat("Si", "diamond", 5.431, (12, 8, 6))
    slab.pbc = (True, True, False)
    rattled = _ase_repeat("Si", "diamond", 5.431, (8, 8, 8))
    rattled.rattle(0.01, seed=7)
    small = _ase_repeat("Si", "diamond", 5.431, (4, 4, 4))
    return [("Si cubic ×8", _ase_repeat("Si", "diamond", 5.431, (8, 8, 8))),
            ("Si cubic ×(8,10,12)", _ase_repeat("Si", "diamond", 5.431, (8, 10, 12))),
            ("Si orthorhombic ×8", ortho * (8, 8, 8)),
            ("Si primitive (skew) ×16", bulk("Si", "diamond", a=5.431) * (16, 16, 16)),
            ("Al fcc cubic ×11", _ase_repeat("Al", "fcc", 4.0496, (11, 11, 11))),
            ("BaTiO₃ ×16", bto),
            ("Al primitive ×16 (unit vector 2.02 Å)", bulk("Al", "fcc", a=4.0496) * (16, 16, 16)),
            ("Si cubic ×4 (512 atoms)", small),
            ("Si slab (z non-periodic)", slab),
            ("Si cubic ×8 rattled", rattled)]


def run_strain(path, precision, label, atoms, calls):
    """Path taken by prepare_crystal_strain, its cost, and its error against compute on the deformed cell."""
    import torch

    from turbomace import _crystal, load

    used = []
    original = _crystal.prepare_basis_strain

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        used.append(out is not None)
        return out

    _crystal.prepare_basis_strain = spy
    row = {"study": "strain", "label": label, "atoms": len(atoms), "precision": precision}
    try:
        model = load(path, device="cuda", precision=precision)
        model.compute(atoms, forces=True, stress=True) if atoms.pbc.all() else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            scan = model.prepare_crystal_strain(atoms, max_strain=0.02)
        except ValueError as exc:
            row.update(path="error", error=str(exc)[:120])
            return row
        torch.cuda.synchronize()
        row["prepare_ms"] = 1e3 * (time.perf_counter() - t0)
        row["path"] = "basis" if used and used[-1] else "classifier"
        rng = np.random.default_rng(11)
        mats = []
        for _ in range(calls):
            a = rng.normal(size=(3, 3))
            m = np.eye(3) + 0.019 * a / np.linalg.norm(a, ord=2)
            mats.append(m)
        times, worst = [], {"de_per_atom": 0.0, "df": 0.0, "ds": 0.0}
        os.environ["TM_CRYSTAL_AUTO"] = "0"
        ref_model = load(path, device="cuda", precision=precision)
        ref_times = []
        for k, m in enumerate(mats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = scan(m)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            deformed = atoms.copy()
            deformed.set_cell(atoms.cell.array @ m, scale_atoms=False)
            deformed.positions = atoms.positions @ m
            t0 = time.perf_counter()
            ref = ref_model.compute(deformed, forces=True, stress=True)
            torch.cuda.synchronize()
            ref_times.append(time.perf_counter() - t0)
            if k < 4:
                vol = abs(np.linalg.det(deformed.cell.array))
                worst["de_per_atom"] = max(worst["de_per_atom"], abs(float(np.asarray(out["energy"]).sum()) - float(ref["energy"])) / len(atoms))
                worst["df"] = max(worst["df"], float(np.max(np.abs(np.asarray(out["forces"]) - np.asarray(ref["forces"])))))
                worst["ds"] = max(worst["ds"], float(np.max(np.abs(np.asarray(out["dE_dstrain"]).reshape(-1)[:9].reshape(3, 3) / vol
                                                                    - np.asarray(ref["stress"]).reshape(3, 3)))))
        row.update(call_ms=1e3 * statistics.median(times[2:]), compute_ms=1e3 * statistics.median(ref_times[2:]), **worst)
        return row
    finally:
        _crystal.prepare_basis_strain = original
        os.environ.pop("TM_CRYSTAL_AUTO", None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="MPA-0 or MP-0 medium .tmace (r_max 6)")
    ap.add_argument("--precision", nargs="+", default=["fp64"], choices=("fp32", "mixed", "fp64"))
    ap.add_argument("--study", nargs="+", default=["build", "workflow"], choices=("build", "workflow", "reject", "sequence", "defect", "strain"))
    ap.add_argument("--only", nargs="+", help="workflow: run only the workflows whose names start with these")
    ap.add_argument("--calls", type=int, default=5, help="build: repeat calls after the first (reject: 40)")
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    import torch  # noqa: F401  (import order under CUDA)

    _count_crystal()
    rows = []
    for precision in args.precision:
        todo = []
        if "build" in args.study:
            todo += [(run_build, label, at, args.calls) for label, at in builds()]
        if "workflow" in args.study:
            todo += [(run_workflow, name, frames) for name, frames in workflows()
                     if not args.only or name.startswith(tuple(args.only))]
        if "sequence" in args.study:
            todo += [(run_sequence, name, frames) for name, frames in sequences()]
        if "strain" in args.study:
            todo += [(run_strain, label, at, max(args.calls, 12)) for label, at in strain_layouts()]
        if "defect" in args.study:
            todo += [(run_sequence, name, frames) for name, frames in defect_sequences()]
        if "reject" in args.study:
            todo += [(run_reject, label, at, max(args.calls, 40)) for label, at in rejects()]
        for fn, *rest in todo:
            row = fn(args.model, precision, *rest)
            rows.append(row)
            print(json.dumps(row), flush=True)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
