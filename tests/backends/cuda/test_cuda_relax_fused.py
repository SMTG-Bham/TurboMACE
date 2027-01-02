"""The fused L-BFGS and FIRE steps (cpp/src/cuda/cuda_relax.cu, turbomace.relax._fused, TM_RELAX_FUSED) against the torch
kernels they replace, step by step and over whole relaxations, with a fixed and a variable cell."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import turbomace._core as core
from support.devices import cuda_available

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (cuda_available() and hasattr(core, "relax_step")), reason="needs CUDA build and device")]

FIELDS = ("s", "steps", "done", "converged", "failed", "energy", "forces")


def _batch(counts, opt, g):
    from turbomace.relax.optimizers import Layout

    dev, S, N = torch.device("cuda"), len(counts), sum(counts)
    host = np.repeat(np.arange(S), counts)
    system = torch.from_numpy(host).to(dev)
    s = torch.randn(N, 3, generator=g, dtype=torch.float64, device=dev)
    z = lambda dt=torch.bool: torch.zeros(S, dtype=dt, device=dev)  # noqa: E731
    return SimpleNamespace(
        counts=counts, n_atoms=N, system=system, relax_cell=False, cons=None, node_e=None, s=s, pbc=None, x_cell=None, cf=None,
        ref_cell=torch.eye(3, dtype=torch.float64, device=dev).repeat(S, 1, 1), stress=None, retreated=z(),
        steps=z(torch.int64), done=z(), converged=z(), failed=z(), energy=z(torch.float64), forces=torch.zeros_like(s),
        layout=Layout(system, S, system, max(counts)).plan_from_host(host),
        opt_state=opt.new_state(N, S, max(counts), s), nl={"version": 1, "ref": {"mode": "free", "pos": s.clone()}})


def _optimizer(name, **kw):
    """An optimiser class by name, with or without keywords. ``FIRE*`` options make the uncommon branches common."""
    import turbomace.relax as relax

    return getattr(relax, name)(**kw)


FIRES = [("FIRE", {}), ("FIRE", dict(dt=0.3, n_min=1, finc=1.4, astart=0.3, maxstep=0.4)), ("FIRE2", {}),
         ("FIRE2", dict(dt=0.3, dtmin=0.2, n_min=3, finc=1.4)),
         ("FIRE2", dict(dt=0.2, n_min=2, reevaluate=False, initial_delay=False))]


@pytest.mark.parametrize("name,options", [("LBFGS", dict(memory=m)) for m in (1, 5, 20, 32)] + FIRES, ids=str)
def test_fused_step_matches_torch(name, options):
    """Every field and the whole optimiser state after each of 40 steps, each from the same state: systems of one to 1,500
    atoms, a history that wraps around, rejected pairs, and systems that converge, reach the step limit or fail."""
    from turbomace.neighbors import skin_bound
    from turbomace.relax.driver import _advance_once
    from turbomace.relax._fused import fused_step

    memory = options.get("memory", 1)
    g = torch.Generator(device="cuda").manual_seed(memory)
    counts = [40, 1, 257, 320, 7, 1500, 256, 64]
    opt = _optimizer(name, **options)
    a, b = _batch(counts, opt, g), None
    a.steps[6] = 30
    k = torch.rand(a.n_atoms, 3, generator=g, dtype=torch.float64, device="cuda") * 8 + 0.2
    ref = a.s.clone()
    fused = fused_step(a, opt, 0.02, 45, 5.0)
    assert fused is not None
    rejected, seen = 0, []
    for step in range(40):
        noise = torch.randn(a.s.shape, generator=g, dtype=torch.float64, device="cuda") * (0.3 if step % 9 == 4 else 0.0)
        f = -k * a.s * (1 + 0.3 * a.s ** 2) + noise
        e = torch.zeros(len(counts), dtype=torch.float64, device="cuda").index_add_(0, a.system, (k * a.s ** 2).sum(-1))
        if step == 12:
            e[3] = float("nan")
        if step == 20:
            f[-1, 1] = float("inf")
        b = SimpleNamespace(**{**vars(a), **{n: getattr(a, n).clone() for n in FIELDS},
                               "opt_state": {n: t.clone() for n, t in a.opt_state.items()}})
        res = {"energy": e, "forces": f}
        live = ~a.done
        _advance_once(b, res, b.s, b.ref_cell, opt, b.layout, 0.02, 45)
        fused.step(res)
        for n in FIELDS:
            x, y = getattr(a, n), getattr(b, n)
            if x.dtype == torch.float64:
                assert torch.allclose(x, y, rtol=1e-9, atol=1e-11, equal_nan=True), (step, n)
            else:
                assert torch.equal(x, y), (step, n)
        on = ~a.done  # (the history of a finished system is not used again)
        if name == "LBFGS":
            rejected += int((live & on & ~a.opt_state["valid"][(a.opt_state["head"] - 1) % memory,
                                                               torch.arange(len(counts), device="cuda")]).sum())
        else:
            seen.append(a.opt_state["n"][on].tolist() if name == "FIRE" else a.opt_state["pend"][on].tolist())
        for n, tag in opt.tags.items():
            x, y = a.opt_state[n], b.opt_state[n]
            keep = on[a.system] if tag.endswith("row") else on
            x, y = (t[:, keep] if tag.startswith("hist") else t[keep] for t in (x, y))
            if x.dtype == torch.float64:
                scale = float(y.abs().max()) if y.numel() else 0.0
                assert torch.allclose(x, y, rtol=1e-7, atol=1e-9 * scale + 1e-300), (step, n)
            else:
                assert torch.equal(x, y), (step, n)
        bound, atoms = fused.read()
        want = float(skin_bound(a.s, a.ref_cell, {"mode": "free", "pos": ref}, 5.0))
        assert bound == pytest.approx(want, rel=1e-14, nan_ok=True) and atoms == int(on[a.system].sum())
    assert bool(a.failed[3]) and bool(a.failed[7]) and bool(a.done[6])
    if name == "LBFGS":
        assert rejected > 0
    else:  # both signs of the power, and FIRE2's extra evaluations where it takes them
        seen = sum(seen, [])
        assert (0 in seen[len(counts):] and max(seen) > 0) if name == "FIRE" else any(seen) == opt.reevaluate


def _cell_batch(counts, opt, cellf, g):
    """A batch with a variable cell and the neighbour list's reference at a slightly strained geometry."""
    from turbomace.neighbors import skin_reference
    from turbomace.relax.driver import _geometry
    from turbomace.relax.optimizers import Layout

    b = _batch(counts, opt, g)
    dev, S, N = b.s.device, len(counts), b.n_atoms
    r = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float64, device=dev)  # noqa: E731
    b.cellf, b.relax_cell, b.cf = cellf, True, torch.tensor(counts, dtype=torch.float64, device=dev)
    b.ref_cell = 6 * torch.eye(3, dtype=torch.float64, device=dev) + 0.4 * r(S, 3, 3)
    b.x_cell = b.cf[:, None, None] * cellf.project(0.02 * r(S, 3, 3))
    b.stress = torch.zeros((S, 3, 3), dtype=torch.float64, device=dev)
    b.pbc = torch.ones((S, 3), dtype=torch.bool, device=dev)
    rows = np.concatenate([np.repeat(np.arange(S), counts), np.repeat(np.arange(S), 3)])
    row_sys = torch.from_numpy(rows).to(dev)
    b.layout = Layout(row_sys, S, row_sys, max(counts) + 3).plan_from_host(rows)
    b.layout.step_scale = cellf._step_scale(b.cf, N, opt.maxstep)
    b.opt_state = opt.new_state(N + 3 * S, S, max(counts) + 3, b.s)
    pos, cell = _geometry(b)
    b.nl = {"version": 1, "ref": skin_reference(pos, cell, b.pbc, b.system)}
    return b


@pytest.mark.parametrize("name,cell", [
    *(("LBFGS", c) for c in ({}, {"pressure": 0.02}, {"mask": [1, 1, 0, 0, 0, 1]}, {"hydrostatic_strain": True},
                             {"constant_volume": True}, {"cell_factor": "sqrt"}, {"max_strain": 0.01})),
    ("FIRE", {}), ("FIRE", {"max_strain": 0.05}), ("FIRE2", {"cell_factor": "sqrt"}), ("FIRE2", {"max_strain": 0.05})], ids=str)
def test_fused_cell_step_matches_torch(name, cell):
    """As :func:`test_fused_step_matches_torch` with a variable cell: also the geometry of the next evaluation, the
    stress and the strain's part of the skin bound. The volume of the one-atom system leaves its range."""
    from turbomace.neighbors import skin_bound
    from turbomace.relax import ExpCell
    from turbomace.relax._fused import fused_step
    from turbomace.relax.driver import _advance_once, _geometry

    g = torch.Generator(device="cuda").manual_seed(5)
    counts, fields = [40, 1, 257, 320, 7, 300, 256, 64], (*FIELDS, "x_cell", "stress")
    opt, cellf = _optimizer(name, **({"memory": 5} if name == "LBFGS" else {"n_min": 3})), ExpCell(**cell)
    a = _cell_batch(counts, opt, cellf, g)
    a.steps[6] = 30
    S, r = len(counts), lambda *shape: torch.randn(shape, generator=g, dtype=torch.float64, device="cuda")  # noqa: E731
    k, stiff = r(a.n_atoms, 3).abs() * 4 + 0.2, 20 * a.cf[:, None, None] * (1 + r(S, 3, 3).abs())
    fused = fused_step(a, opt, 0.02, 45, 6.0)
    assert fused is not None
    for step in range(40):
        pos, h = _geometry(a)
        for x, y in ((fused.pos, pos), (fused.cell, h)):
            assert torch.allclose(x, y, rtol=1e-12, atol=1e-13), step
        strain = torch.linalg.solve(a.ref_cell, h) - torch.eye(3, dtype=torch.float64, device="cuda")
        w = stiff * (strain + strain.transpose(-1, -2)) + (0.3 if step % 9 == 4 else 0.0) * r(S, 3, 3)
        w[1] = -50 * torch.eye(3, dtype=torch.float64, device="cuda")
        f = -k * pos * (1 + 0.3 * pos ** 2)
        e = torch.zeros(S, dtype=torch.float64, device="cuda").index_add_(0, a.system, (k * pos ** 2).sum(-1))
        if step == 12:
            e[3] = float("nan")
        if step == 20:
            w[7, 0, 1] = float("inf")
        b = SimpleNamespace(**{**vars(a), **{n: getattr(a, n).clone() for n in fields},
                               "opt_state": {n: t.clone() for n, t in a.opt_state.items()}})
        res = {"energy": e, "forces": f, "dE_dstrain": w}
        _advance_once(b, res, pos, h, opt, b.layout, 0.02, 45)
        fused.step(res)
        for n in fields:
            x, y = getattr(a, n), getattr(b, n)
            if x.dtype == torch.float64:
                assert torch.allclose(x, y, rtol=1e-9, atol=1e-10, equal_nan=True), (step, n)
            else:
                assert torch.equal(x, y), (step, n)
        on = ~a.done
        for n, tag in opt.tags.items():
            x, y = a.opt_state[n], b.opt_state[n]
            keep = on[a.layout.row_sys] if tag.endswith("row") else on
            x, y = (t[:, keep] if tag.startswith("hist") else t[keep] for t in (x, y))
            if x.dtype == torch.float64:
                scale = float(y.abs().max()) if y.numel() else 0.0
                assert torch.allclose(x, y, rtol=1e-7, atol=1e-9 * scale + 1e-300), (step, n)
            else:
                assert torch.equal(x, y), (step, n)
        bound, atoms = fused.read()
        want = float(skin_bound(*_geometry(b), a.nl["ref"], 6.0))
        assert bound == pytest.approx(want, rel=1e-9) and atoms == int(on[a.system].sum())
    assert a.failed.tolist() == [False, not cellf.constant_volume, False, True, False, False, False, True]
    assert bool(a.done[6]) and float(a.stress.abs().max()) > 0


@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


def _structures():
    from support.helpers import sample_structures

    out = []
    for k, a in enumerate([s for s in sample_structures() if s.pbc.all()][:2] + [sample_structures()[0]]):
        for reps in ((1, 1, 1), (2, 2, 2)):
            b = a * reps if a.pbc.all() else a.copy()
            b.rattle(0.03, seed=10 * k + reps[0])
            out.append(b)
    return out


def _run(tm, atoms, monkeypatch, on, cell=None, optimizer="LBFGS", steps=60, **kw):
    from turbomace.relax import NoCell, Relaxation
    from turbomace.relax import _fused

    made = []
    real = _fused.FusedStep.__init__
    monkeypatch.setattr(_fused.FusedStep, "__init__", lambda self, *a: made.append(1) or real(self, *a))
    monkeypatch.setenv("TM_RELAX_FUSED", on)
    out = Relaxation(tm, optimizer=_optimizer(optimizer), cell=cell or NoCell(), **kw).run(atoms, fmax=0.05, steps=steps)
    monkeypatch.undo()
    assert bool(made) == (on == "1")
    return out


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_fused_relaxations_match_torch(program, monkeypatch, precision):
    """Whole relaxations, one structure at a time, together, and refilled two at a time."""
    from turbomace import load

    tm = load(program, device="cuda", precision=precision)
    atoms = _structures()
    tol = 1e-6 if precision == "fp64" else 2e-3
    for kw in ({"batching": "serial"}, {}, {"max_systems": 2, "refill": "eager"}):
        want, got = (_run(tm, atoms, monkeypatch, on, **kw) for on in "01")
        again = _run(tm, atoms, monkeypatch, "1", **kw)
        for a, x, y, z in zip(atoms, want, got, again):
            assert (x.converged, x.failed) == (y.converged, y.failed)
            assert abs(x.steps - y.steps) <= (0 if precision == "fp64" else 3)
            assert y.energy == pytest.approx(x.energy, abs=tol * len(a))
            assert y.steps == z.steps and y.energy == z.energy
            assert np.array_equal(y.atoms.positions, z.atoms.positions)
            assert np.array_equal(y.atoms.get_forces(), z.atoms.get_forces())


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_fused_cell_relaxations_match_torch(program, monkeypatch, precision):
    """Whole relaxations of positions and cell, under pressure, a slab with its open axis fixed among them."""
    from turbomace import load
    from turbomace.relax import ExpCell, FrechetCell

    tm = load(program, device="cuda", precision=precision)
    atoms = [a for a in _structures() if a.pbc.all()]
    slab = atoms[0].copy()
    slab.set_cell(np.diag(slab.cell.lengths() + [0, 0, 8]))
    slab.pbc = (True, True, False)
    tol = 1e-6 if precision == "fp64" else 2e-3
    for cell, structures, kw in ((ExpCell(pressure=0.01), atoms, {}),
                                 (FrechetCell(), atoms, {"max_systems": 2, "refill": "eager"}),
                                 (ExpCell(mask=[1, 1, 0, 0, 0, 1]), [slab, *atoms], {"batching": "serial"})):
        want, got, again = (_run(tm, structures, monkeypatch, on, cell=cell, **kw) for on in "011")
        for a, x, y, z in zip(structures, want, got, again):
            assert (x.converged, x.failed) == (y.converged, y.failed)
            assert abs(x.steps - y.steps) <= (0 if precision == "fp64" else 3)
            assert y.energy == pytest.approx(x.energy, abs=tol * len(a))
            assert np.allclose(x.atoms.cell.array, y.atoms.cell.array, atol=1e-5 if precision == "fp64" else 2e-2)
            assert y.steps == z.steps and y.energy == z.energy
            assert np.array_equal(y.atoms.positions, z.atoms.positions)
            assert np.array_equal(y.atoms.cell.array, z.atoms.cell.array)
            assert np.array_equal(y.atoms.get_stress(), z.atoms.get_stress())


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_fused_relaxations_with_fixed_atoms(program, monkeypatch, precision):
    """Some structures of the batch have fixed atoms: with a variable cell these keep their fractional coordinates."""
    from ase.constraints import FixAtoms

    from turbomace import load
    from turbomace.relax import ExpCell, NoCell

    tm = load(program, device="cuda", precision=precision)
    atoms = [a for a in _structures() if a.pbc.all()]
    for a, fixed in zip(atoms, ([0], range(3, 11), [])):
        a.set_constraint(FixAtoms(fixed))
    tol = 1e-6 if precision == "fp64" else 2e-3
    for cell, kw in ((NoCell(), {}), (NoCell(), {"max_systems": 2, "refill": "eager"}), (ExpCell(), {}),
                     (NoCell(), {"optimizer": "FIRE"})):
        want, got = (_run(tm, atoms, monkeypatch, on, cell=cell, **kw) for on in "01")
        for a, x, y in zip(atoms, want, got):
            assert (x.converged, x.failed) == (y.converged, y.failed)
            assert abs(x.steps - y.steps) <= (0 if precision == "fp64" else 3) and y.steps > 0
            assert y.energy == pytest.approx(x.energy, abs=tol * len(a))
            i = a.constraints[0].index if a.constraints else []
            assert not y.atoms.get_forces(apply_constraint=False)[i].any()
            assert np.allclose(y.atoms.positions[i], a.positions[i] @ np.linalg.solve(a.cell.array, y.atoms.cell.array),
                               rtol=0, atol=1e-12)


_LINEAR = [("UnitCell", {}), ("UnitCell", dict(mask=[1, 1, 0, 0, 0, 1])), ("UnitCell", dict(constant_volume=True)),
           ("StrainCell", {}), ("StrainCell", dict(hydrostatic_strain=True))]
_FREE = [("NoCell", {}), ("ExpCell", dict(pressure=0.01)), ("ExpCell", dict(mask=[1, 1, 0, 0, 0, 1])), _LINEAR[0]]


@pytest.mark.parametrize("name,cells", [
    *((n, _FREE) for n in ("BFGS", "CellAwareBFGS", "MDMin", "GradientDescent", "LBFGSLineSearch", "BFGSLineSearch",
                           "ConjugateGradient")),
    *((n, _LINEAR) for n in ("LBFGS", "FIRE", "FIRE2"))], ids=str)
@pytest.mark.parametrize("fixed", [False, True])
def test_replayed_steps_keep_their_bits(program, monkeypatch, name, cells, fixed):
    """Steps that no kernel takes, replayed as a CUDA graph (TM_RELAX_GRAPH) and launched one by one: together, and refilled
    two at a time; some structures with fixed atoms, a plane and a bond length."""
    import turbomace.relax as relax
    from turbomace import load
    from turbomace.constraints import FixAtoms, FixBondLengths, FixedPlane
    from turbomace.relax import _stepgraph

    tm = load(program, device="cuda", precision="fp64")
    atoms = [a for a in _structures() if a.pbc.all()]
    constraints = [[FixAtoms([0]), FixedPlane([1], (1, 2, 0))], [FixBondLengths([(0, 1)])], [], [FixAtoms([2])]] * 2
    made, real = [], _stepgraph.GraphStep.__init__
    monkeypatch.setattr(_stepgraph.GraphStep, "__init__", lambda self, *a: made.append(1) or real(self, *a))
    for cell, options in cells:
        if fixed and cell == "StrainCell":  # (its atoms follow the cell)
            continue
        for kw in ({}, {"max_systems": 2, "refill": "eager"}):
            out = {}
            for on in "01":
                made.clear()
                monkeypatch.setenv("TM_RELAX_GRAPH", on)
                out[on] = relax.Relaxation(
                    tm, optimizer=_optimizer(name), cell=getattr(relax, cell)(**options), **kw,
                    **({"constraints": constraints[:len(atoms)]} if fixed else {})).run(atoms, fmax=0.05, steps=30)
                assert bool(made) == (on == "1"), (cell, kw)
            for x, y in zip(out["0"], out["1"]):
                assert (x.converged, x.failed, x.steps) == (y.converged, y.failed, y.steps), (cell, kw)
                assert np.array_equal(x.energy, y.energy, equal_nan=True), (cell, kw)
                assert np.array_equal(x.atoms.positions, y.atoms.positions, equal_nan=True), (cell, kw)
                assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array, equal_nan=True), (cell, kw)


def _symmetric():
    """Crystals with free internal and cell parameters, out of equilibrium."""
    from ase.build import bulk
    from ase.spacegroup import crystal

    rutile = crystal(["C", "O"], [(0, 0, 0), (0.29, 0.29, 0)], spacegroup=136, cellpar=[4.1, 4.1, 2.8, 90, 90, 90])
    wurtzite = bulk("CO", "wurtzite", a=2.7, c=4.6, u=0.4)
    return [rutile, wurtzite, wurtzite * (2, 2, 1)]


@pytest.mark.parametrize("kind", ["symmetry", "symmetry-cell", "symmetry-hydrostatic", "plane", "line", "component",
                                  "com", "com-cell", "apart", "restraints", "restraints-cell"])
def test_fused_relaxations_with_linear_constraints(program, monkeypatch, kind):
    """Constraints that are linear projections, and restraints, act on the forces before the kernel. Structures without
    them share the batch."""
    from turbomace import load
    from turbomace.constraints import (ExternalForce, FixAtoms, FixCartesian, FixCom, FixedLine, FixedPlane,
                                       FixSymmetry, Hookean)
    from turbomace.relax import ExpCell, NoCell

    name, _, cell = kind.partition("-")
    cons = {"symmetry": [FixSymmetry()], "plane": [FixedPlane([0, 1], (1, 2, 0))], "line": [FixedLine([1], (1, 1, 1))],
            "component": [FixCartesian([0, 2], (True, False, True))], "com": [FixCom()],
            "apart": [FixAtoms([0, 3]), FixedLine([1], (1, 1, 1)), FixedPlane([2], (0, 0, 1))],
            "restraints": [Hookean(0, 1, 2.0, 1.0), Hookean(1, (0.0, 0.0, 0.0), 1.0), ExternalForce(0, 2, 0.3)]}[name]
    tm = load(program, device="cuda", precision="fp64")
    atoms = _symmetric() if name == "symmetry" else [a for a in _structures() if len(a) > 2 and a.pbc.all()]
    per = [cons] * (len(atoms) - 1) + [[]]
    cell = {"": NoCell(), "cell": ExpCell(pressure=0.02), "hydrostatic": ExpCell(hydrostatic_strain=True)}[cell]
    for optimizer in ("LBFGS", "FIRE"):
        # L-BFGS amplifies rounding. In the last ten of 60 steps one structure of com-cell reaches the limit on the
        # positions: starts 1e-13 A apart end 2e-4 A apart with the torch steps alone.
        steps = 50 if (kind, optimizer) == ("com-cell", "LBFGS") else 60
        want, got = (_run(tm, atoms, monkeypatch, on, cell=cell, optimizer=optimizer, steps=steps, constraints=per)
                     for on in "01")
        assert not all(x.failed for x in want)
        for a, x, y in zip(atoms, want, got):
            assert (x.converged, x.failed, x.steps) == (y.converged, y.failed, y.steps) and x.steps > 3
            if x.failed:  # (atoms of the test model can collapse in a hydrostatic cell)
                continue
            assert x.symmetry_kept == y.symmetry_kept
            assert y.energy == pytest.approx(x.energy, abs=1e-6 * len(a))
            assert np.allclose(x.atoms.get_positions(), y.atoms.get_positions(), atol=1e-5)
            assert np.allclose(x.atoms.get_forces(apply_constraint=False), y.atoms.get_forces(apply_constraint=False), atol=1e-4)
            assert np.allclose(x.atoms.cell.array, y.atoms.cell.array, atol=1e-5)
            if kind.partition("-")[2]:
                assert np.allclose(x.atoms.get_stress(), y.atoms.get_stress(), atol=1e-6)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("optimizer", ["FIRE", "FIRE2"])
def test_fused_fire_relaxations_match_torch(program, monkeypatch, precision, optimizer):
    """Whole relaxations with the FIRE optimisers, with a fixed and a variable cell, refilled two at a time."""
    from turbomace import load
    from turbomace.relax import ExpCell, NoCell

    tm = load(program, device="cuda", precision=precision)
    atoms = _structures()
    tol = 1e-6 if precision == "fp64" else 2e-3
    for cell, structures, kw in ((NoCell(), atoms, {}), (NoCell(), atoms, {"max_systems": 2, "refill": "eager"}),
                                 (ExpCell(), [a for a in atoms if a.pbc.all()], {"max_systems": 2, "refill": "eager"})):
        want, got, again = (_run(tm, structures, monkeypatch, on, cell, optimizer, **kw) for on in "011")
        for a, x, y, z in zip(structures, want, got, again):
            assert (x.converged, x.failed) == (y.converged, y.failed)
            assert abs(x.steps - y.steps) <= (0 if precision == "fp64" else 3) and y.steps > 0
            assert y.energy == pytest.approx(x.energy, abs=tol * len(a))
            assert y.steps == z.steps and y.energy == z.energy
            assert np.array_equal(y.atoms.positions, z.atoms.positions)


def test_fused_relaxations_with_dispersion(program, monkeypatch):
    """The engine adds D3 to the results in the fused step's buffers."""
    from turbomace import Dispersion, load

    tm = load(program, device="cuda", precision="fp64", dispersion=Dispersion(model="d3", method="pbe"))
    atoms = _structures()
    want, got = (_run(tm, atoms, monkeypatch, on) for on in "01")
    for a, x, y in zip(atoms, want, got):
        assert (x.converged, x.failed, x.steps) == (y.converged, y.failed, y.steps)
        assert y.energy == pytest.approx(x.energy, abs=1e-6 * len(a))
        assert np.allclose(x.atoms.positions, y.atoms.positions, atol=1e-6)


def test_fused_step_leaves_other_relaxations_alone(program, monkeypatch):
    """Another cell filter, bond lengths and several constraints of an atom, another optimiser, a replaced step and systems
    over the limit keep the torch kernels."""
    from ase.constraints import FixAtoms
    from ase.constraints import FixedPlane as AsePlane

    from turbomace import load
    from turbomace.constraints import FixBondLengths, FixedPlane, FixSymmetry
    from turbomace.relax import BFGS, FIRE2, LBFGS, ExpCell, NoCell, Relaxation, UnitCell, _fused

    def fail(*a, **k):
        raise AssertionError("fused")

    monkeypatch.setattr(_fused.FusedStep, "__init__", fail)
    tm = load(program, device="cuda", precision="fp64")
    a = [s for s in _structures() if s.pbc.all()][1]
    fixed = a.copy()
    fixed.set_constraint([FixAtoms([0, 1]), AsePlane([1], (0, 0, 1))])
    Relaxation(tm, optimizer=LBFGS(), cell=UnitCell()).run(a, steps=3)
    for optimizer in (BFGS(), FIRE2(abc=True)):
        Relaxation(tm, optimizer=optimizer, cell=NoCell()).run(a, steps=3)
    Relaxation(tm, optimizer=LBFGS(), cell=NoCell()).run(fixed, steps=3)
    for cons, cell in ((FixBondLengths([(0, 1)]), NoCell()), (FixedPlane([1], (0, 0, 1)), ExpCell()),
                       (FixSymmetry(adjust_cell=False), ExpCell()), (FixSymmetry(), ExpCell(mask=[1, 1, 0, 0, 0, 1]))):
        Relaxation(tm, optimizer=LBFGS(), cell=cell, constraints=[cons]).run(a, steps=3)
    calls = []
    for cls, cell in ((LBFGS, NoCell()), (LBFGS, ExpCell()), (FIRE2, NoCell())):
        hooked, real = cls(), cls.step

        def step(self, *args, real=real):
            calls.append(1)
            return real(self, *args)

        hooked.step = step.__get__(hooked)  # a step replaced on the object, then on the class
        Relaxation(tm, optimizer=hooked, cell=cell).run(a, steps=3)
        assert calls
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(cls, "step", step)
            Relaxation(tm, optimizer=cls(), cell=cell).run(a, steps=3)
        assert calls
        calls.clear()
    monkeypatch.setattr(_fused, "MAX_ATOMS", len(a) - 1)
    Relaxation(tm, optimizer=LBFGS(), cell=NoCell()).run(a, steps=3)
