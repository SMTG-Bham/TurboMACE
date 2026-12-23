"""The fused fixed-cell L-BFGS step (cpp/src/cuda/cuda_relax.cu, turbomace.relax._fused, TM_RELAX_FUSED) against the torch
kernels it replaces, step by step and over whole relaxations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import turbomace._core as core
from support.devices import cuda_available

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (cuda_available() and hasattr(core, "relax_lbfgs")), reason="needs CUDA build and device")]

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


@pytest.mark.parametrize("memory", [1, 5, 20, 32])
def test_fused_step_matches_torch(memory):
    """Every field and the whole optimiser state after each of 40 steps, each from the same state: systems of one to 1,500
    atoms, a history that wraps around, rejected pairs, and systems that converge, reach the step limit or fail."""
    from turbomace.neighbors import skin_bound
    from turbomace.relax import LBFGS
    from turbomace.relax.driver import _advance_once
    from turbomace.relax._fused import fused_step

    g = torch.Generator(device="cuda").manual_seed(memory)
    counts = [40, 1, 257, 320, 7, 1500, 256, 64]
    opt = LBFGS(memory=memory)
    a, b = _batch(counts, opt, g), None
    a.steps[6] = 30
    k = torch.rand(a.n_atoms, 3, generator=g, dtype=torch.float64, device="cuda") * 8 + 0.2
    ref = a.s.clone()
    fused = fused_step(a, opt, 0.02, 45)
    assert fused is not None
    rejected = 0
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
        rejected += int((live & on & ~a.opt_state["valid"][(a.opt_state["head"] - 1) % memory,
                                                           torch.arange(len(counts), device="cuda")]).sum())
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
    assert bool(a.failed[3]) and bool(a.failed[7]) and bool(a.done[6]) and rejected > 0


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


def _run(tm, atoms, monkeypatch, on, **kw):
    from turbomace.relax import LBFGS, NoCell, Relaxation
    from turbomace.relax import _fused

    made = []
    real = _fused.FusedStep.__init__
    monkeypatch.setattr(_fused.FusedStep, "__init__", lambda self, *a: made.append(1) or real(self, *a))
    monkeypatch.setenv("TM_RELAX_FUSED", on)
    out = Relaxation(tm, optimizer=LBFGS(), cell=NoCell(), **kw).run(atoms, fmax=0.05, steps=60)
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
    """A variable cell, constraints, another optimiser and systems over the limit keep the torch kernels."""
    from ase.constraints import FixAtoms

    from turbomace import load
    from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell, Relaxation, _fused

    def fail(*a, **k):
        raise AssertionError("fused")

    monkeypatch.setattr(_fused.FusedStep, "__init__", fail)
    tm = load(program, device="cuda", precision="fp64")
    a = [s for s in _structures() if s.pbc.all()][1]
    fixed = a.copy()
    fixed.set_constraint(FixAtoms([0]))
    Relaxation(tm, optimizer=LBFGS(), cell=ExpCell()).run(a, steps=3)
    Relaxation(tm, optimizer=FIRE(), cell=NoCell()).run(a, steps=3)
    Relaxation(tm, optimizer=LBFGS(), cell=NoCell()).run(fixed, steps=3)
    monkeypatch.setattr(_fused, "MAX_ATOMS", len(a) - 1)
    Relaxation(tm, optimizer=LBFGS(), cell=NoCell()).run(a, steps=3)
