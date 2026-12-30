"""Local relaxation uses a full energy offset, complete receiver rows and only mobile forces."""

import os

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.constraints import FixAtoms

from support.devices import requires_cuda
from turbomace import load
from turbomace.relax import LBFGS, LBFGSLineSearch, NoCell, Relaxation
from turbomace.relax import driver
from turbomace.relax._local import _extract


def test_local_graphs_keep_the_usual_list(monkeypatch):
    """The graph of a few mobile atoms grows with the list, so those runs do not take the wide automatic skin."""
    from types import SimpleNamespace

    asked = []
    monkeypatch.setattr(driver, "packed_skin", lambda model, n, cells, pbc, dev, atoms, numbers: asked.append(
        (n, len(cells), pbc.shape, atoms.tolist(), len(numbers))) or 2.0)

    def item(n, cons=()):
        return SimpleNamespace(n=n, cell=np.eye(3), pbc=np.ones(3, bool), numbers=np.ones(n, int), cons=cons)

    gpu = torch.device("cuda")
    assert driver._packed_skin("auto", [item(4096), item(8, ["fixed"])], gpu, None, 4104) == 2.0
    assert asked == [(4104, 2, (2, 3), [4096, 8], 4104)]
    assert driver._packed_skin("auto", [item(4096, ["fixed"]), item(8)], gpu, None, 4104) == 0
    assert driver._packed_skin(1.0, [item(8)], gpu, None, 8) == 0
    assert driver._packed_skin("auto", [item(8)], torch.device("cpu"), None, 8) == 0


def test_dependency_rows_and_periodic_images():
    # A periodic chain with one extra pair of edges between the same sites.
    n = 24
    i = torch.arange(n, dtype=torch.int32)
    s = torch.cat([i, i.roll(1), i[:1], i[1:2]])
    r = torch.cat([i.roll(1), i, i[1:2], i[:1]])
    shifts = torch.zeros(len(s), 3, dtype=torch.int32)
    shifts[-2:, 0] = torch.tensor([1, -1])
    g = dict(sender=s, receiver=r, shifts_idx=shifts)
    p = _extract(g, i, i * 0, torch.tensor([0]))
    assert p.target.tolist() == [0, 1, 2, 22, 23]
    assert p.keep.tolist() == [0, 1, 2, 3, 4, 20, 21, 22, 23]
    rows = torch.isin(r, torch.tensor([0, 1, 2, 3, 21, 22, 23]))
    assert torch.equal(p.keep[p.edges[0]], s[rows])
    assert torch.equal(p.keep[p.edges[1]], r[rows])
    assert torch.equal(p.edges[2], shifts[rows])
    assert _extract(g, i, i * 0, i[::2].long()) is None
    assert _extract({"counts_only": True}, i, i * 0, torch.tensor([0])) is None


@pytest.fixture(scope="module", params=["TM_LOCAL_MP0", "TM_LOCAL_MPA0"])
def model(request):
    source = os.getenv(request.param)
    if not source and request.param == "TM_LOCAL_MPA0":
        pytest.skip("set TM_LOCAL_MPA0 to an exported MPA-0 model")
    if not source:
        pytest.importorskip("mace")
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model

        source = export_model(make_model(seed=9, zs=(6, 14), num_interactions=2,
                                         avg_num_neighbors=50., r_max=6.))
    return load(source, device="cuda", precision="fp64")


def _crystal(n=10):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * n
    a.rattle(.01, seed=8)
    a.positions[0, 0] = .01
    a.set_constraint(FixAtoms(indices=np.arange(1, len(a))))
    return a


@pytest.mark.cuda
@requires_cuda
def test_periodic_crossing_rebuild_and_gradient(model, monkeypatch):
    # Prescribe unwrapped trials that cross x=0 and later leave the skin twice.
    h = .0001
    moves = [-.04, h, -2 * h, h, -.13, .03, .08, .06, .01]
    records = []

    def trial(self, st, lay, x, f, live, energy):
        dx = torch.zeros_like(x)
        if len(records) < len(moves):
            dx[0, 0] = moves[len(records)]
        records.append((energy.item(), f[0, 0].item()))
        return dx

    monkeypatch.setattr(LBFGS, "needs_energy", True)
    monkeypatch.setattr(LBFGS, "step", trial)
    run = Relaxation(model, optimizer=LBFGS(), cell=NoCell(), skin=.25)
    a = _crystal()
    for enabled in ("0", "1"):
        monkeypatch.setenv("TM_RELAX_LOCAL", enabled)
        records.clear()
        result, stats = run.run(a, fmax=1e-15, steps=len(moves), return_stats=True)
        assert not result.failed and result.steps == len(moves)
        assert np.array_equal(result.atoms.positions[1:], a.positions[1:])
        assert not result.atoms.calc.results["forces"][1:].any()
        if enabled == "0":
            assert not stats.local_steps
            ref = np.array(records)
    assert stats.local_rebuilds == stats.rebuilds == 3
    assert stats.local_steps == len(moves) + 1 - stats.rebuilds
    np.testing.assert_allclose(records, ref, rtol=0, atol=2e-9)
    fd = (records[3][0] - records[2][0]) / (2 * h)
    assert abs(fd - records[1][1]) < 1e-5


@pytest.mark.cuda
@requires_cuda
def test_line_search_and_rebinding(model, monkeypatch):
    a = _crystal(11)
    run = Relaxation(model, optimizer=LBFGSLineSearch(alpha=.5, maxstep=.12), cell=NoCell(), skin=.5)
    for site in (0, 23):
        if site:
            a.set_constraint(FixAtoms(mask=np.arange(len(a)) != site))
            a.numbers[site + 1] = 6
            a.set_cell(a.cell.array * 1.001, scale_atoms=True)
        monkeypatch.setenv("TM_RELAX_LOCAL", "0")
        ref = run.run(a, fmax=1.e-12, steps=8)
        monkeypatch.setenv("TM_RELAX_LOCAL", "1")
        got, stats = run.run(a, fmax=1.e-12, steps=8, return_stats=True)
        assert not got.failed and not ref.failed
        assert stats.local_rebuilds and stats.local_steps
        assert abs(got.energy - ref.energy) < 1.e-7
        np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, rtol=0, atol=2.e-6)
        np.testing.assert_allclose(got.atoms.calc.results["forces"], ref.atoms.calc.results["forces"],
                                   rtol=0, atol=2.e-5)


@pytest.mark.cuda
@requires_cuda
def test_other_constraints_keep_full_graph(model, monkeypatch):
    from ase.constraints import FixCartesian

    a = _crystal()
    a.set_constraint([*a.constraints, FixCartesian(0, mask=(True, False, False))])
    monkeypatch.setenv("TM_RELAX_LOCAL", "1")
    run = Relaxation(model, optimizer=LBFGS(), cell=NoCell(), skin=.5)
    result, stats = run.run(a, fmax=1.e-12, steps=6, return_stats=True)
    assert not result.failed and not stats.local_steps
    assert result.atoms.positions[0, 0] == a.positions[0, 0]
