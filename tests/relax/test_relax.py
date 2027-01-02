"""Batched relaxation (turbomace.relax): maths, optimisers against ASE, refill, guards, engine wiring.

Optimiser behaviour is checked on a smooth Lennard-Jones potential with TurboMACE's evaluation
interface (``relax_helpers.LJModel``), whose minima are well defined; the engine wiring (shifts,
stress, species, graph versions) is checked with a synthetic MACE model.
"""

from functools import lru_cache

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS as ASE_BFGS
from ase.optimize import FIRE as ASE_FIRE
from ase.optimize.fire2 import FIRE2 as ASE_FIRE2

from support.devices import requires_cuda
from support.relax_helpers import LJCalculator, LJModel, RC, argon_cluster as cluster, strained_argon as argon
from turbomace.neighbors import batched_neighbor_list, skin_bound, skin_reference
from turbomace.relax import BFGS, FIRE, FIRE2, LBFGS, ExpCell, LBFGSLineSearch, NoCell, Relaxation, UnitCell
from turbomace.relax.cell import cell_gradient, det33, expm, frechet_basis, inv33

torch.set_default_dtype(torch.float64)

def make(name, **kw):
    """The optimiser object of a test id."""
    if name == "abc_fire":
        return FIRE2(abc=True, **kw)
    return {"fire": FIRE, "fire2": FIRE2, "lbfgs": LBFGS, "bfgs": BFGS}[name](**kw)


def ase_minimum(atoms, opt_cls=ASE_BFGS, cell=True, fmax=1e-4, **kw):
    b = atoms.copy()
    b.calc = LJCalculator()
    target = FrechetCellFilter(b) if cell else b
    opt = opt_cls(target, logfile=None, **kw)
    opt.run(fmax=fmax, steps=5000)
    return b, opt.nsteps


# ---------------------------------------------------------------- maths

def test_expm_matches_torch():
    g = torch.Generator().manual_seed(0)
    for n in (3, 6):
        a = (torch.rand((64, n, n), generator=g) * 4 - 2) / (1 if n == 3 else 2)
        assert torch.allclose(expm(a), torch.linalg.matrix_exp(a), atol=1e-12, rtol=1e-12)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_graphed_lbfgs_step_is_bit_identical():
    """The L-BFGS step replays as a CUDA graph per batch shape (turbomace._graphed, W4): the same kernels, so the same
    bits as running it op by op, also with other shapes captured in between and after its history wraps around."""
    from turbomace.relax.optimizers import LBFGS, Layout, _lbfgs_compact

    g = torch.Generator().manual_seed(2)
    for counts in ((3, 5), (4,), (3, 5), (2, 2, 6)):
        dev = torch.device("cuda")
        row_sys = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts)).to(dev)
        lay = Layout(row_sys, len(counts), row_sys, max(counts))
        opt = LBFGS(memory=3)
        like = torch.zeros(1, dtype=torch.float64, device=dev)
        st_graph = opt.new_state(sum(counts), len(counts), max(counts), like)
        st_plain = {k: v.clone() for k, v in st_graph.items()}
        x = torch.rand((sum(counts), 3), generator=g, dtype=torch.float64).to(dev)
        live = torch.ones(len(counts), dtype=torch.bool, device=dev)
        keys = tuple(LBFGS.compact_tags)
        assert set(keys) == set(st_graph)
        for _ in range(6):
            f = (torch.rand((sum(counts), 3), generator=g, dtype=torch.float64) - 0.5).to(dev) - 0.3 * x
            dr = opt.step(st_graph, lay, x, f, live)
            out = _lbfgs_compact(lay, tuple(st_plain[k] for k in keys), x, f, live, (opt.h0, opt.maxstep), False)
            st_plain.update(zip(keys, out[:-1]))
            assert torch.equal(dr, out[-1])
            for k in keys:
                assert torch.equal(st_graph[k], st_plain[k]), k
            x = x + dr


def _lbfgs_shifted(lay, state, x, f, live, p):
    """The earlier L-BFGS step (history shifted newest first by torch.cat every step), kept as the reference
    for the ring-buffer step."""
    from turbomace.relax.optimizers import CURVATURE_EPS, cap_rows

    hs, hy, hrho, hgamma, hvalid, prev_x, prev_g, has_prev = state
    h0, maxstep = p
    g = -f
    s, y = x - prev_x, g - prev_g
    sy, yy = lay.sdot(s, y), lay.sdot(y, y)
    ok = live & has_prev & (sy > CURVATURE_EPS)
    rho = torch.where(ok, 1.0 / torch.where(ok, sy, torch.ones_like(sy)), 0.0)
    gam = torch.where(ok, sy / yy.clamp_min(1e-300), 0.0)
    hs, hy = torch.cat([s[None], hs[:-1]]), torch.cat([y[None], hy[:-1]])
    hrho, hgamma = torch.cat([rho[None], hrho[:-1]]), torch.cat([gam[None], hgamma[:-1]])
    hvalid = torch.cat([ok[None], hvalid[:-1]])
    m = hs.shape[0]
    q = g.clone()
    alphas = []
    for j in range(m):
        a = torch.where(hvalid[j], hrho[j] * lay.sdot(hs[j], q), 0.0)
        alphas.append(a)
        q = q - lay.rows(a) * hy[j]
    gamma = torch.full_like(sy, h0)
    for j in reversed(range(m)):
        gamma = torch.where(hvalid[j], hgamma[j], gamma)
    r = lay.rows(gamma) * q
    for j in reversed(range(m)):
        b = torch.where(hvalid[j], hrho[j] * lay.sdot(hy[j], r), 0.0)
        r = r + lay.rows(alphas[j] - b) * hs[j]
    dr = cap_rows(lay, -r, maxstep) * lay.rows(live)
    lv = lay.rows(live)
    return (hs, hy, hrho, hgamma, hvalid, torch.where(lv, x, prev_x), torch.where(lv, g, prev_g), has_prev | live,
            dr)


@pytest.mark.parametrize("device", ["cpu", "native", pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device")])])
@pytest.mark.parametrize("lean", ["0", "1"])
def test_lbfgs_ring_matches_shifted_history(monkeypatch, device, lean):
    """The ring-buffer L-BFGS step (graphed, or in place with TM_LBFGS_LEAN=1) gives the same steps bit for bit
    as the shifted history it replaced, through wrap-around, systems that stop and a merged batch whose systems'
    rings start at different slots. The native CPU step gives them to rounding, as PyTorch's row norms depend on the
    processor."""
    from turbomace.relax import _host
    from turbomace.relax.optimizers import LBFGS, Layout

    same = torch.equal
    if device == "native":
        device, same = "cpu", lambda a, b: torch.allclose(a, b, rtol=1e-12, atol=1e-14)
    else:
        monkeypatch.setattr(_host, "on_host", lambda *tensors: False)
    monkeypatch.setenv("TM_LBFGS_LEAN", lean)
    monkeypatch.setenv("TM_LBFGS_COMPACT", "0")
    dev = torch.device(device)
    g = torch.Generator().manual_seed(5)
    counts = (3, 5, 4)
    R, S = sum(counts), len(counts)
    row_sys = torch.repeat_interleave(torch.arange(S), torch.tensor(counts)).to(dev)
    lay = Layout(row_sys, S, row_sys, max(counts))
    opt = LBFGS(memory=3)
    like = torch.zeros(1, dtype=torch.float64, device=dev)
    st = opt.new_state(R, S, max(counts), like)
    st["head"] = torch.tensor([0, 2, 1], device=dev)  # as after a merge: each system's ring at its own slot
    ref = (st["s"].clone(), st["y"].clone(), st["rho"].clone(), st["gamma"].clone(), st["valid"].clone(),
           st["prev_x"].clone(), st["prev_g"].clone(), st["has_prev"].clone())
    x = torch.rand((R, 3), generator=g, dtype=torch.float64).to(dev)
    for i in range(9):
        f = (torch.rand((R, 3), generator=g, dtype=torch.float64) - 0.5).to(dev) - 0.3 * x
        live = torch.tensor([True, i < 6, i % 3 != 1], device=dev)
        dr = opt.step(st, lay, x, f, live)
        *ref, dr_ref = _lbfgs_shifted(lay, tuple(ref), x, f, live, (opt.h0, opt.maxstep))
        assert same(dr, dr_ref), i
        assert same(st["prev_x"], ref[5]) and same(st["prev_g"], ref[6])
        x = x + dr


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device")])])
@pytest.mark.parametrize("lean", ["0", "1"])
def test_lbfgs_compact_matches_two_loop(monkeypatch, device, lean):
    """The compact form's steps are the two-loop recursion's to rounding: through wrap-around, pairs without positive
    curvature, systems that stop, and rings that start at different slots."""
    from turbomace.relax.optimizers import LBFGS, Layout

    monkeypatch.setenv("TM_LBFGS_LEAN", lean)
    dev = torch.device(device)
    g = torch.Generator().manual_seed(7)
    counts = (3, 5, 4, 1)
    R, S = sum(counts), len(counts)
    row_sys = torch.repeat_interleave(torch.arange(S), torch.tensor(counts)).to(dev)
    lay = Layout(row_sys, S, row_sys, max(counts))
    opt, ref = LBFGS(memory=4, maxstep=5.0), LBFGS(memory=4, maxstep=5.0)
    like = torch.zeros(1, dtype=torch.float64, device=dev)
    monkeypatch.setenv("TM_LBFGS_COMPACT", "1")
    st = opt.new_state(R, S, max(counts), like)
    monkeypatch.setenv("TM_LBFGS_COMPACT", "0")
    st_ref = ref.new_state(R, S, max(counts), like)
    assert "rinv" in st and "rinv" not in st_ref and "rinv" not in LBFGS.tags
    for d in (st, st_ref):
        d["head"] = torch.tensor([0, 2, 1, 3], device=dev)
    k = (0.5 + torch.rand((R, 3), generator=g, dtype=torch.float64)).to(dev)
    x = torch.rand((R, 3), generator=g, dtype=torch.float64).to(dev)
    seen = []
    for i in range(14):
        sign = torch.ones(S, dtype=torch.float64, device=dev)
        sign[1] = -1.0 if i in (3, 4, 9) else 1.0  # uphill curvature: pairs that must be skipped
        f = -lay.rows(sign) * k * x + 0.02 * (torch.rand((R, 3), generator=g, dtype=torch.float64) - 0.5).to(dev)
        live = torch.tensor([True, True, i % 5 != 2, i < 7], device=dev)
        dr, want = opt.step(st, lay, x, f, live), ref.step(st_ref, lay, x, f, live)
        assert torch.allclose(dr, want, rtol=1e-9, atol=1e-13), i
        assert torch.equal(st["valid"], st_ref["valid"]) and torch.equal(st["head"], st_ref["head"])
        seen.append(st["valid"].all(0))
        x = x + want
    assert torch.stack(seen).any(0)[0] and not st["valid"].all()


@pytest.mark.parametrize("cell", [NoCell(), ExpCell()], ids=["fixed", "cell"])
def test_lbfgs_compact_relaxes_batches_like_the_two_loop(monkeypatch, cell):
    """The same minima, energies and step counts with either form over a batch whose finished systems leave and are
    replaced (the small matrices follow their systems)."""
    out = {}
    for form in ("0", "1"):
        monkeypatch.setenv("TM_LBFGS_COMPACT", form)
        out[form] = Relaxation(LJModel(), optimizer=LBFGS(memory=6), cell=cell, max_systems=3).run(
            argon(7), fmax=1e-4, steps=300)
    for a, b in zip(out["0"], out["1"]):
        assert a.converged and b.converged and a.steps == b.steps
        assert abs(a.energy - b.energy) < 1e-9 and np.allclose(a.atoms.positions, b.atoms.positions, atol=1e-7)


@pytest.mark.parametrize("cell", [NoCell(), ExpCell(pressure=0.01), ExpCell(mask=[1, 1, 0, 0, 0, 1]),
                                  UnitCell(max_strain=0.02)], ids=["fixed", "cell", "mask", "unit"])
@pytest.mark.parametrize("opt", [FIRE(), LBFGS(memory=4), LBFGSLineSearch(memory=4)], ids=["fire", "lbfgs", "lbfgs_ls"])
def test_native_cpu_step_gives_the_pytorch_relaxation(monkeypatch, opt, cell):
    """The native loops of the CPU step (cpp/src/cpu/relax_host.cpp) against the PyTorch operations they replace."""
    from turbomace.relax import _host

    systems = argon(5, seed=3)

    def run():
        return Relaxation(LJModel(), optimizer=opt, cell=cell, max_systems=3, refill="eager").run(
            systems, fmax=1e-3, steps=60)

    native = run()
    asked = []
    monkeypatch.setattr(_host, "on_host", lambda *t: asked.append(t))
    plain = run()
    assert asked
    # (the same bits on most machines, but PyTorch's row norms and small matrix products depend on the processor)
    for a, b in zip(native, plain):
        assert (a.steps, a.converged, a.failed) == (b.steps, b.converged, b.failed)
        for x, y in ((a.atoms.positions, b.atoms.positions), (a.atoms.cell.array, b.atoms.cell.array),
                     (a.atoms.get_forces(), b.atoms.get_forces()), (a.energy, b.energy)):
            assert np.allclose(x, y, rtol=1e-9, atol=1e-9)


def test_native_cpu_step_refuses_arrays_it_cannot_write():
    from turbomace import _core
    from turbomace.relax import _host
    from turbomace.relax.optimizers import Layout

    def step(row_sys=(0, 0, 1), rows=3, view=lambda t: t, head=0):
        opt, sysi, x = LBFGS(memory=2), torch.tensor(row_sys), torch.zeros(rows, 3)
        st = opt.new_state(3, 2, 2, x)
        st["head"] += head
        return _host.lbfgs_step(opt, st, Layout(sysi, 2, sysi, 2), view(x), x, torch.ones(2, dtype=torch.bool), 1e-12)

    assert step().shape == (3, 3)
    with pytest.raises(IndexError):
        step(row_sys=(0, 0, 2))
    with pytest.raises(IndexError):
        step(head=2)
    with pytest.raises(ValueError):
        step(rows=4)
    with pytest.raises(TypeError):  # never a converted copy
        step(view=lambda t: t.to(torch.float32))
    with pytest.raises(ValueError):
        _core._relax_expm(np.zeros((2, 4, 4)), np.zeros((2, 4, 4)))
    assert _host.on_host(torch.zeros(3)) and not _host.on_host(torch.zeros(3, 3).t(), torch.zeros(3))
    assert not _host.on_host(torch.zeros(3, requires_grad=True))
    a = torch.eye(3)[None].requires_grad_()
    assert torch.autograd.grad(expm(a).sum(), a)[0].abs().sum() > 0  # autograd keeps the tensor operations


def test_frechet_basis_matches_finite_difference():
    g = torch.Generator().manual_seed(1)
    L = torch.rand((5, 3, 3), generator=g) - 0.5
    basis = frechet_basis(L)
    h = 1e-6
    for k in range(9):
        E = torch.zeros(9)
        E[k] = 1
        E = E.view(3, 3)
        fd = (torch.linalg.matrix_exp(L + h * E) - torch.linalg.matrix_exp(L - h * E)) / (2 * h)
        assert torch.allclose(basis[:, k], fd, atol=1e-8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device")])])
@pytest.mark.parametrize("pressure", [0.0, -0.02, 0.03])
def test_cell_adjoint_matches_nine_directions(monkeypatch, device, pressure):
    """Noncommuting, nonsymmetric inputs distinguish transposing the strain from transposing the load."""
    from turbomace.relax import cell

    gen = torch.Generator().manual_seed(19)
    L = torch.rand((7, 3, 3), generator=gen, dtype=torch.float64) - 0.5
    L[0].zero_()
    L[1] = torch.tensor([[1.99, -1.95, 1.98], [0.2, -1.8, 1.0], [1.0, 0.0, -0.3]])
    L = L.to(device)
    F = expm(L)
    w = torch.randn(L.shape, generator=gen, dtype=L.dtype).to(device)
    w *= L.new_tensor([1.0, 1.0, 0.0, 1e-120, 1e6, 1e60, 1e200])[:, None, None]
    vol = L.new_tensor([5, 70, 60, 1, 200, 1e8, 1e40])
    load = (w + pressure * vol[:, None, None] * torch.eye(3, device=device, dtype=L.dtype)) @ inv33(F).mT
    want = (frechet_basis(L) * load[:, None]).sum((-2, -1)).reshape_as(L)
    blocks = []

    def record(block):
        blocks.append(block)
        return expm(block)

    monkeypatch.setattr(cell, "expm", record)
    got = cell_gradient(L, F, w, vol, pressure)
    assert len(blocks) == 1 and blocks[0].shape == (len(L), 6, 6)
    assert blocks[0].abs().sum(-1).amax() <= 7
    scale = load.abs().amax((-2, -1), keepdim=True).clamp_min(1e-200)
    torch.testing.assert_close(got / scale, want / scale, rtol=2e-12, atol=2e-13)


def test_cell_adjoint_exceptional_loads_stay_local():
    """A nonfinite system remains detectable. A finite row can have an overflowing absolute sum."""
    L = torch.zeros((4, 3, 3), dtype=torch.float64)
    w = torch.ones_like(L)
    w[0, 1, 2] = torch.inf
    w[1, 2, 0] = torch.nan
    w[2] *= 0.6 * torch.finfo(w.dtype).max
    got = cell_gradient(L, expm(L), w, torch.ones(len(L)))
    assert (~torch.isfinite(got[:2])).flatten(1).any(1).all()
    torch.testing.assert_close(got[2:], w[2:], rtol=1e-14, atol=0)


def test_inv33_and_det33():
    m = torch.rand((20, 3, 3), generator=torch.Generator().manual_seed(2)) + torch.eye(3)
    assert torch.allclose(det33(m), torch.linalg.det(m), atol=1e-12)
    assert torch.allclose(inv33(m), torch.linalg.inv(m), atol=1e-10)


def _lj_energy(atoms_pos, cell):
    pos, cell = torch.as_tensor(atoms_pos), torch.as_tensor(cell)[None]
    sysi = torch.zeros(len(pos), dtype=torch.int64)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, torch.ones((1, 3), dtype=torch.bool), RC, sysi, 1)
    return LJModel().compute_torch(pos, None, sysi.to(torch.int32), snd, rcv, sh @ cell[0], 1)


def test_cell_gradient_matches_finite_difference():
    pressure = 0.01
    a = argon(1)[0]
    s, c0 = torch.as_tensor(a.positions), torch.as_tensor(np.array(a.cell))
    g = torch.Generator().manual_seed(3)
    L = 0.03 * (torch.rand((3, 3), generator=g) - 0.5)

    def enthalpy(L):
        F = torch.linalg.matrix_exp(L)
        cell = c0 @ F.T
        e = _lj_energy(s @ F.T, cell)["energy"][0]
        return e + pressure * torch.linalg.det(cell).abs()

    F = expm(L[None])
    cell = c0 @ F[0].T
    res = _lj_energy(s @ F[0].T, cell)
    grad = cell_gradient(L[None], F, res["dE_dstrain"], torch.linalg.det(cell).abs()[None], pressure)[0]
    h = 1e-5
    for k in range(3):
        for m in range(3):
            d = torch.zeros(3, 3)
            d[k, m] = h
            fd = (enthalpy(L + d) - enthalpy(L - d)) / (2 * h)
            assert abs(float(fd - grad[k, m])) < 1e-7, (k, m)


def test_skin_reuse_never_misses_a_pair():
    """Whenever the strain-aware bound allows reuse, the old list holds every current pair."""
    rng = np.random.default_rng(4)
    skin, reused = 0.5, 0
    for trial in range(40):
        a = argon(1, seed=trial)[0]
        pos0, cell0 = torch.as_tensor(a.positions), torch.as_tensor(np.array(a.cell))[None]
        pbc = torch.ones((1, 3), dtype=torch.bool)
        sysi = torch.zeros(len(a), dtype=torch.int64)
        old = batched_neighbor_list(pos0, cell0, pbc, RC + skin, sysi, 1)
        old_set = {(int(i), int(j), *map(int, s)) for i, j, s in zip(old[0], old[1], old[3])}
        ref = skin_reference(pos0, cell0, pbc, sysi)
        strain = torch.as_tensor(np.eye(3) + rng.normal(scale=rng.uniform(0, 0.012), size=(3, 3)))
        cell = cell0 @ strain.T
        pos = pos0 @ strain.T + torch.as_tensor(rng.normal(scale=rng.uniform(0, 0.05), size=pos0.shape))
        if not bool(skin_bound(pos, cell, ref, RC + skin) < skin):
            continue
        reused += 1
        new = batched_neighbor_list(pos, cell, pbc, RC, sysi, 1)
        new_set = {(int(i), int(j), *map(int, s)) for i, j, s in zip(new[0], new[1], new[3])}
        assert new_set <= old_set, trial
    assert reused >= 5


# ---------------------------------------------------------------- optimisers against ASE

@pytest.fixture(scope="module")
def variable_cell_reference():
    structures = argon(3)
    minima = [ase_minimum(atoms, fmax=1e-5)[0] for atoms in structures]
    return structures, minima


@pytest.fixture(scope="module")
def fixed_cell_reference():
    structures = argon(2) + [cluster()]
    minima = [ase_minimum(atoms, cell=False)[0] for atoms in structures]
    return structures, minima


@pytest.mark.parametrize("opt", ["fire", "lbfgs"])
def test_variable_cell_reaches_ase_minimum(opt, variable_cell_reference):
    # Soft argon: at fmax 1e-4 the cell lengths of two converged runs still differ by ~2e-3 A
    # (the gap shrinks ~10x per decade of fmax), so compare at 1e-5.
    initial, minima = variable_cell_reference
    structures = [atoms.copy() for atoms in initial]
    res = Relaxation(LJModel(), optimizer=make(opt)).run(structures, fmax=1e-5, steps=20000)
    for ref, r in zip(minima, res):
        assert r.converged and not r.failed
        assert abs(r.energy - ref.get_potential_energy()) / len(ref) < 1e-8
        assert np.allclose(r.atoms.cell.cellpar()[:3], ref.cell.cellpar()[:3], atol=5e-4)
        f = np.linalg.norm(r.atoms.get_forces(), axis=1).max()
        assert f < 1e-5


@pytest.mark.parametrize("opt,ase_cls,kw", [("fire", ASE_FIRE, {}), ("fire2", ASE_FIRE2, {}),
                                            ("abc_fire", ASE_FIRE2, {"use_abc": True}),
                                            ("bfgs", ASE_BFGS, {})])
def test_step_counts_follow_ase(opt, ase_cls, kw):
    """Same algorithm, same parameters: the step counts are comparable to ASE's."""
    a = argon(1)[0]
    r = Relaxation(LJModel(), optimizer=make(opt)).run([a], fmax=1e-3, steps=5000)[0]
    _, n_ase = ase_minimum(a, ase_cls, fmax=1e-3, **kw)
    assert r.converged and 0.3 * n_ase <= r.steps <= 3 * n_ase + 5, (r.steps, n_ase)


def test_fixed_cell_reaches_ase_minimum(fixed_cell_reference):
    initial, minima = fixed_cell_reference
    structures = [atoms.copy() for atoms in initial]
    model = LJModel()
    flags = []
    orig = model.compute_torch
    model.compute_torch = lambda *a, **k: (flags.append(k.get("virial")), orig(*a, **k))[1]
    res = Relaxation(model, optimizer=LBFGS(), cell=NoCell()).run(structures, fmax=1e-4, steps=5000)
    assert not any(flags)  # positions only: no virial work
    for a, ref, r in zip(structures, minima, res):
        assert r.converged
        assert np.array_equal(np.array(r.atoms.cell), np.array(a.cell))
        assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-6


def test_relax_cell_needs_full_periodicity():
    with pytest.raises(ValueError, match="periodic"):
        Relaxation(LJModel()).run([cluster()])


# ---------------------------------------------------------------- batching and refill

@pytest.fixture(scope="module")
def one_batch_reference():
    """Run each optimizer's baseline once."""
    initial = argon(6, seed=7)

    @lru_cache(maxsize=4)
    def reference(opt):
        return Relaxation(LJModel(), optimizer=make(opt), max_atoms=10_000).run([atoms.copy() for atoms in initial], fmax=1e-3, steps=3000)

    return initial, reference


@pytest.fixture(scope="module")
def mixed_size_reference():
    """Keep individual L-BFGS relaxations as the oracle for every refill policy."""
    rng = np.random.default_rng(11)
    initial = []
    for i, rep in enumerate([(1, 1, 1), (3, 3, 3), (1, 1, 2), (1, 1, 1), (3, 3, 2), (1, 2, 2), (1, 1, 1)]):
        atoms = bulk("Ar", "fcc", a=5.3, cubic=True) * rep  # 4 to 108 atoms
        atoms.rattle(0.05, seed=i)
        atoms.set_cell(atoms.cell @ (np.eye(3) + 0.01 * rng.normal(size=(3, 3))), scale_atoms=True)
        initial.append(atoms)
    alone = [Relaxation(LJModel(), optimizer=LBFGS()).run([atoms.copy()], fmax=1e-3, steps=3000)[0]
             for atoms in initial]
    return initial, alone


@pytest.mark.parametrize("opt", ["fire", "fire2", "lbfgs", "bfgs"])
def test_refill_matches_one_batch(opt, one_batch_reference):
    """A small atom budget forces many refills; results equal one batch holding everything."""
    initial, reference = one_batch_reference
    structures = [atoms.copy() for atoms in initial]
    ref = reference(opt)
    res, st = Relaxation(LJModel(), optimizer=make(opt), max_atoms=12, refill="eager").run(structures, fmax=1e-3, steps=3000, return_stats=True)
    assert len(st.batch_atoms) >= 3  # the first fill and at least two refills
    for a, b in zip(ref, res):
        assert b.converged and a.steps == b.steps
        assert abs(a.energy - b.energy) < 1e-9
        assert np.allclose(a.atoms.positions, b.atoms.positions, atol=1e-8)


@pytest.mark.parametrize("refill", ["eager", "auto", 0.5])
def test_refill_with_mixed_sizes(refill, mixed_size_reference):
    """Small and large cells in one queue, with a budget that fits one large cell next to a few small
    ones: in-flight refill admits around the large cells (look-ahead), every structure still gets the
    trajectory it gets alone, and the results stay in input order."""
    initial, alone = mixed_size_reference
    structures = [atoms.copy() for atoms in initial]
    res, st = Relaxation(LJModel(), optimizer=LBFGS(), max_atoms=120, refill=refill, batching="batched").run(structures, fmax=1e-3, steps=3000, return_stats=True)
    assert len(st.batch_atoms) >= 2 and max(st.batch_atoms) <= 120
    for s, a, b in zip(structures, alone, res):
        assert len(b.atoms) == len(s)
        assert b.converged and a.steps == b.steps
        assert abs(a.energy - b.energy) < 1e-9
        assert np.allclose(a.atoms.positions, b.atoms.positions, atol=1e-8)


def test_auto_batching_runs_large_structures_alone():
    small = argon(3)
    big = bulk("Ar", "fcc", a=5.3, cubic=True) * (3, 3, 3)
    big.rattle(0.05, seed=3)
    model = LJModel()
    sizes = []
    orig = model.compute_torch
    model.compute_torch = lambda *a, **k: (sizes.append((a[0].shape[0], a[6])), orig(*a, **k))[1]
    Relaxation(model, serial_atoms=100).run(small + [big], fmax=1e-2)
    assert all(n_sys == 1 for n, n_sys in sizes if n >= 100)  # the 108-atom cell never shares a batch
    assert any(n_sys > 1 for n, n_sys in sizes)                # the small ones do


def test_auto_batching_shares_large_structures_that_fit():
    """Without ``serial_atoms``, ``"auto"`` batches a large structure with small ones when the budget
    holds them (batching saves the fixed part of every step)."""
    small = argon(3)
    big = bulk("Ar", "fcc", a=5.3, cubic=True) * (3, 3, 3)
    big.rattle(0.05, seed=3)
    model = LJModel()
    sizes = []
    orig = model.compute_torch
    model.compute_torch = lambda *a, **k: (sizes.append((a[0].shape[0], a[6])), orig(*a, **k))[1]
    Relaxation(model, max_atoms=1000).run(small + [big], fmax=1e-2)
    assert any(n >= 108 and n_sys > 1 for n, n_sys in sizes)


def test_step_model_fits_overhead_and_per_atom_cost():
    from turbomace.relax.driver import _StepModel

    m = _StepModel(a0=1e-3)
    assert m.coef() is None
    for n in [4000, 4000, 2000, 1000, 1000, 500]:  # t = 3 ms + 4 us per atom
        m.add(n, 3e-3 + 4e-6 * n)
    a, b = m.coef()
    assert abs(a - 3e-3) < 1e-9 and abs(b - 4e-6) < 1e-12
    m = _StepModel(a0=1e-3)
    for _ in range(5):  # one batch size: a is the prior, b follows from the mean
        m.add(4000, 0.019)
    a, b = m.coef()
    assert a == 1e-3 and abs(a + 4000 * b - 0.019) < 1e-12
    m = _StepModel(a0=1.0)
    m.add(10, 0.01)  # the prior is bounded by the observed time
    a, b = m.coef()
    assert a == 0.005 and b > 0


def test_serial_matches_batched_and_keeps_order():
    structures = argon(4, seed=9)
    a = Relaxation(LJModel(), batching="batched").run(structures, fmax=1e-3)
    b = Relaxation(LJModel(), batching="serial").run(structures, fmax=1e-3)
    c = Relaxation(LJModel(), serial_atoms=6).run(structures, fmax=1e-3)  # the 8-atom cells alone
    for x, y, z, s in zip(a, b, c, structures):
        assert len(x.atoms) == len(s) and x.atoms.numbers.tolist() == s.numbers.tolist()
        assert abs(x.energy - y.energy) < 1e-9 and abs(x.energy - z.energy) < 1e-9


@pytest.mark.parametrize("offset", [0, 128])
def test_element_groups_keep_every_system(monkeypatch, offset):
    """Empty systems count even when the spline budget splits a run. Keys use the model's species indices."""
    from types import SimpleNamespace

    from turbomace import TurboMACEWarning, _batching

    rows = [[], [18, 18], [], [10], [18], []]
    items = [SimpleNamespace(index=i, numbers=np.array(row, dtype=int), n=len(row)) for i, row in enumerate(rows)]
    calls = []

    def species(numbers):
        calls.append(numbers.tolist())
        return numbers + offset

    model = SimpleNamespace(species_of=species)
    monkeypatch.setattr(_batching, "_tables_fit", lambda tm, dev, els: len(els) <= 1)
    with pytest.warns(TurboMACEWarning, match="2 groups"):
        parts = _batching._element_groups(model, None, items)
    assert calls == [[18, 18, 10, 18]]
    assert sorted(it.index for _, part in parts for it in part) == list(range(len(items)))
    for elements, part in parts:
        assert elements == sorted({int(z) + offset for it in part for z in it.numbers})


def test_element_groups_skip_probe_for_one_set(monkeypatch):
    from types import SimpleNamespace

    from turbomace import _batching

    model = SimpleNamespace(species_of=np.asarray)
    monkeypatch.setattr(_batching, "_tables_fit", lambda *args: pytest.fail("unnecessary spline probe"))
    for rows in ([[], []], [[18, 10, 18], [10, 18]]):
        items = [SimpleNamespace(numbers=np.array(row, dtype=int), n=len(row)) for row in rows]
        [(elements, part)] = _batching._element_groups(model, None, items)
        assert elements == sorted(set(rows[0])) and part is items


def test_element_groups_when_spline_tables_do_not_fit(monkeypatch):
    """When the tables for all elements exceed the budget, structures run in element groups whose union
    fits, with a warning, and the results are those of one batch, in input order."""
    from turbomace import TurboMACEWarning
    from turbomace import _batching

    structures = argon(6, seed=11)
    for i, s in enumerate(structures):  # element sets {18}, {18, 10}, {18, 36}, ... (LJ ignores species)
        if i % 3:
            s.numbers[0] = (10, 36)[i % 3 - 1]
    ref = Relaxation(LJModel()).run(structures, fmax=1e-3)
    probed = []
    monkeypatch.setattr(_batching, "_tables_fit", lambda tm, dev, els: probed.append(list(els)) or len(els) <= 2)
    model = LJModel()
    present = []
    model.engine.set_present_elements = present.append
    with pytest.warns(TurboMACEWarning, match="2 groups"):
        out = Relaxation(model).run(structures, fmax=1e-3)
    assert probed[0] == [10, 18, 36]
    assert sorted(map(tuple, present)) == [(10, 18), (18, 36)]
    for x, y, s in zip(out, ref, structures):
        assert x.atoms.numbers.tolist() == s.numbers.tolist() and abs(x.energy - y.energy) < 1e-9


def test_same_element_set_keeps_spline_tables(monkeypatch, capfd):
    """Setting the present elements to the set already prepared keeps the spline tables (relax sets them
    on every call, and rebuilding them took seconds per call for many-element pair-radial models), while
    a changed set still rebuilds them and the energies do not depend on which happened."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    # Preparation diagnostics prove reuse directly, without a machine-dependent
    # wall-clock ratio. TM_DEBUG is read on each preparation, not at import time.
    monkeypatch.setenv("TM_DEBUG", "1")
    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)))
    at = sample_structures()[1]  # elements 1 and 8
    full = [int(v) for v in tm.species_of([1, 6, 8])]
    pair = [full[0], full[2]]

    capfd.readouterr()

    def evaluate(elements, *, rebuilt):
        tm.engine.set_present_elements(elements)
        e = tm.compute(at)["energy"]
        assert ("radial:" in capfd.readouterr().err) is rebuilt
        return e

    e_ref = evaluate(full, rebuilt=True)
    for elements, rebuilt in ((full, False), (full[::-1], False),
                               (pair, True), (pair[::-1], False), (full, True)):
        assert abs(evaluate(elements, rebuilt=rebuilt) - e_ref) < 1e-10


def test_one_sync_per_step():
    res, st = Relaxation(LJModel(), refill="auto").run(argon(4), fmax=1e-4, return_stats=True)
    # one status read per step, plus one harvest per refill and the final harvest; the first step needs none
    assert st.host_syncs <= st.steps + st.refills + 1


# ---------------------------------------------------------------- guards and limits

def test_step_limit_reports_unconverged():
    r = Relaxation(LJModel(), optimizer=LBFGS()).run(argon(1), fmax=1e-6, steps=3)[0]
    assert not r.converged and not r.failed and r.steps == 3


def test_non_finite_energy_fails_only_that_structure():
    structures = argon(3)
    structures[1].numbers[0] = 36  # krypton marks the structure whose energy the model makes NaN
    res = Relaxation(LJModel(nan_element=36), max_atoms=10_000).run(structures, fmax=1e-3)
    assert res[1].failed and not res[1].converged and np.isnan(res[1].energy)
    assert np.allclose(res[1].atoms.positions, structures[1].positions)
    assert res[0].converged and res[2].converged


def test_volume_guard_stops_runaway_cell():
    r = Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell(pressure=-0.05)).run(argon(1), fmax=1e-4, steps=5000)[0]
    assert r.failed and not r.converged and 0 < r.steps < 5000


def test_invalid_arguments():
    with pytest.raises(ValueError, match="optimizer"):
        Relaxation(LJModel(), optimizer="lbfgs").run(argon(1))
    with pytest.raises(ValueError, match="cell"):
        Relaxation(LJModel(), cell=True).run(argon(1))
    with pytest.raises(TypeError):
        Relaxation(LJModel(), relax_cell=False).run(argon(1))
    with pytest.raises(TypeError):
        Relaxation(LJModel(), optimizer_kwargs={"maxstep": 0.1}).run(argon(1))
    with pytest.raises(ValueError, match="refill"):
        Relaxation(LJModel(), refill=2.0).run(argon(1))
    with pytest.raises(ValueError, match="batching"):
        Relaxation(LJModel(), batching="sometimes").run(argon(1))
    with pytest.raises(ValueError, match="skin"):
        Relaxation(LJModel(), skin=-1.0).run(argon(1))


@pytest.mark.parametrize("kw, message", [
    (dict(fmax=0.0), "fmax must be positive and finite"), (dict(fmax=float("nan")), "fmax must be positive"),
    (dict(steps=0), "steps must be a positive integer"), (dict(steps=2.5), "steps must be a positive integer"),
    (dict(steps=float("inf")), "steps must be a positive integer"),
])
def test_invalid_run_arguments(kw, message):
    with pytest.raises(ValueError, match=message):
        Relaxation(LJModel()).run(argon(1), **kw)


def test_batch_limits_are_refused_with_domains():
    with pytest.raises(ValueError, match="batch limits; domains= runs one structure"):
        Relaxation(LJModel(), max_atoms=100, domains=(1, 1, 1)).run(argon(1))


# ---------------------------------------------------------------- the real engine (synthetic MACE)

@pytest.fixture(scope="module")
def synthetic():
    """The qualification set's synthetic model (tests/qualification/conftest.py) and its mace-torch twin."""
    from support.helpers import make_model
    from mace.calculators import MACECalculator
    from turbomace import load
    from turbomace.export.mace_export import export_model

    model = make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)
    return (load(export_model(model), radial="exact"),
            MACECalculator(models=model, device="cpu", default_dtype="float64"))


def test_engine_results_match_fresh_calculators(synthetic):
    """Returned energy, forces and stress are those of the returned geometry, by a fresh TurboMACE
    calculator and by mace-torch, and mace-torch sees no force or stress left where we stopped."""
    from support.helpers import sample_structures
    from turbomace.ase import TurboMACECalculator

    tm, mace_calc = synthetic
    structures = [a for a in sample_structures() if a.pbc.all()]
    fmax = 0.02
    res = Relaxation(tm, cell=ExpCell()).run(structures, fmax=fmax, steps=1000)
    calc = TurboMACECalculator(tm)
    for r in res:
        b = r.atoms.copy()
        b.calc = calc
        assert abs(b.get_potential_energy() - r.energy) < 1e-8
        assert np.allclose(b.get_forces(), r.atoms.get_forces(), atol=1e-8)
        assert np.allclose(b.get_stress(), r.atoms.get_stress(), atol=1e-10)
        if not r.converged:
            continue
        m = r.atoms.copy()
        m.calc = mace_calc
        assert abs(m.get_potential_energy() - r.energy) / len(m) < 1e-8
        assert np.linalg.norm(m.get_forces(), axis=1).max() < fmax + 1e-6
        assert np.abs(m.get_stress()).max() * m.get_volume() / len(m) < fmax + 1e-6


# ---------------------------------------------------------------- a foundation model: ASE and mace-torch

@pytest.fixture(scope="module")
def foundation():
    """The qualification checkpoint (``TM_QUAL_CHECKPOINT``, for example MACE-MP-0 medium)."""
    import os

    path = os.environ.get("TM_QUAL_CHECKPOINT")
    if not path or not os.path.exists(path):
        pytest.skip("set TM_QUAL_CHECKPOINT to a mace-torch model file (for example MACE-MP-0 medium)")
    from mace.calculators import MACECalculator
    from turbomace import load
    from turbomace.export.mace_export import export_model

    model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return (load(export_model(model), device=dev),
            MACECalculator(models=model, device=dev, default_dtype="float64"))


def _foundation_structures():
    rng = np.random.default_rng(5)
    out = []
    for name, kind, a in (("Si", "diamond", 5.43), ("NaCl", "rocksalt", 5.64), ("MgO", "rocksalt", 4.21)):
        at = bulk(name, kind, a=a, cubic=True)
        at.set_cell(at.cell @ (np.eye(3) + rng.normal(scale=0.02, size=(3, 3))), scale_atoms=True)
        at.rattle(0.05, seed=len(out))
        out.append(at)
    return out


@pytest.mark.slow
def test_foundation_model_matches_ase_with_mace_torch(foundation):
    """turbomace.relax (L-BFGS, variable cell) and ASE (BFGS, FrechetCellFilter) + the mace-torch calculator reach
    the same minima of a real model, and mace-torch sees no force or stress left at turbomace's final structures."""
    tm, mace_calc = foundation
    structures = _foundation_structures()
    fmax = 1e-3
    res = Relaxation(tm, optimizer=LBFGS(), cell=ExpCell()).run(structures, fmax=fmax, steps=3000)
    for a, r in zip(structures, res):
        assert r.converged, (a.get_chemical_formula(), r.steps)
        ref = a.copy()
        ref.calc = mace_calc
        ASE_BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=fmax, steps=3000)
        e_ref = ref.get_potential_energy() / len(a)
        assert abs(r.energy / len(a) - e_ref) < 1e-4, (a.get_chemical_formula(), r.energy / len(a), e_ref)
        assert np.allclose(r.atoms.cell.cellpar()[:3], ref.cell.cellpar()[:3], atol=5e-3)
        ours = r.atoms.copy()
        ours.calc = mace_calc
        assert abs(ours.get_potential_energy() - r.energy) / len(a) < 1e-5  # spline vs exact
        assert np.linalg.norm(ours.get_forces(), axis=1).max() < 2 * fmax
        assert np.abs(ours.get_stress()).max() * ours.get_volume() / len(a) < 2 * fmax


# ---------------------------------------------------------------- refill cost and the deterministic auto rule

def _results_equal(r1, r2):
    for a, b in zip(r1, r2):
        assert a.steps == b.steps and a.converged == b.converged and a.failed == b.failed
        assert a.energy == b.energy
        assert np.array_equal(a.atoms.positions, b.atoms.positions)
        assert np.array_equal(a.atoms.cell.array, b.atoms.cell.array)
        assert np.array_equal(a.atoms.get_forces(), b.atoms.get_forces())
        assert np.array_equal(a.atoms.get_stress(), b.atoms.get_stress())


def test_fast_refill_equals_the_previous_path(monkeypatch):
    """``TM_REFILL_FAST=0`` (harvest at once, index tensors built twice) and the default path (finished systems
    stashed beside the next steps, index tensors from one host copy) give the same results bit for bit, with
    admission around refills (small budget) and with the cell relaxed."""
    initial = argon(7, seed=5)
    kw = dict(optimizer=LBFGS(), fmax=1e-3, steps=3000, max_atoms=12, refill=0.5, return_stats=True)
    monkeypatch.setenv("TM_REFILL_FAST", "0")
    old, st_old = Relaxation._run_with_options([a.copy() for a in initial], LJModel(), **kw)
    monkeypatch.delenv("TM_REFILL_FAST")
    new, st_new = Relaxation._run_with_options([a.copy() for a in initial], LJModel(), **kw)
    assert st_old.refills >= 2 and st_new.batch_atoms == st_old.batch_atoms
    _results_equal(old, new)


def test_results_are_built_beside_the_steps(monkeypatch):
    """On CUDA the results of finished structures are built while the device computes: only those whose copies have
    arrived, and none once the queued step is done. The end of the run builds the rest."""
    from types import SimpleNamespace

    from turbomace.relax.driver import _Finished

    class Event:
        def __init__(self, answers=()):
            self.answers, self.queries, self.waits = list(answers), 0, 0

        def query(self):
            self.queries += 1
            return self.answers.pop(0) if self.answers else True

        def synchronize(self):
            self.waits += 1

    structures = argon(3, seed=4)
    counts = [len(s) for s in structures]
    rows = {"pos": torch.zeros(sum(counts), 3), "cell": torch.eye(3).repeat(3, 1, 1), "e": torch.arange(3.0),
            "conv": torch.tensor([True, True, False]), "fail": torch.tensor([False, False, True]),
            "steps": torch.tensor([4, 5, 6]), "f": torch.ones(sum(counts), 3), "st": torch.zeros(3, 3, 3)}
    results = [None] * 3
    copied, step = Event([False, True, True]), Event([False, True])
    events = [copied, Event(), step]
    finished = _Finished(structures, results, True, SimpleNamespace(type="cuda"))
    monkeypatch.setattr(finished, "_event", lambda: events.pop(0))
    finished.add([0, 1, 2], counts, rows)
    finished.beside()  # the copies are not there yet
    assert results == [None] * 3
    finished.beside()  # time for one
    assert results[0].energy == 0.0 and results[0].steps == 4 and results[1:] == [None] * 2
    finished.finish()
    assert copied.queries == 2 and copied.waits == 1 and step.queries == 2
    assert [r.converged for r in results] == [True, True, False] and results[2].failed
    assert [len(r.atoms) for r in results] == counts and np.isnan(results[2].energy)
    assert np.array_equal(results[1].atoms.get_forces(), np.ones((counts[1], 3)))

    # A ready group does not make the next group's copies ready.
    results[:] = [None] * 3
    first, second, step = Event(), Event([False]), Event([False, False, False])
    events.extend([first, second, step])
    split = {k: sum(counts[:2]) if k in ("pos", "f") else 2 for k in rows}
    finished.add([0, 1], counts[:2], {k: v[:split[k]] for k, v in rows.items()})
    finished.add([2], counts[2:], {k: v[split[k]:] for k, v in rows.items()})
    finished.beside()
    assert first.queries == 1 and second.queries == 1 and step.queries == 2
    assert results[0] and results[1] and results[2] is None
    finished.finish()
    assert second.waits == 1 and results[2].failed


def test_copy_delegates_to_objects_without_a_dict():
    from turbomace._batching import _copy_atoms

    class Wrapper:
        __slots__ = ()

        def copy(self):
            return plain.copy()

    plain = argon(1, seed=3)[0]
    assert _copy_atoms(Wrapper()) == plain


def test_copies_of_atoms_equal_ase():
    """``_copy_atoms`` gives what ``Atoms.copy`` gives, and shares nothing with the original."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms

    from turbomace._batching import _copy_atoms

    class Mine(Atoms):
        pass

    plain = argon(1, seed=3)[0]
    plain.info = {"id": 3, "nested": {"a": [1, 2]}}
    plain.set_array("site", np.arange(len(plain)))
    plain.set_celldisp([0.1, 0.0, 0.2])
    plain.pbc = [True, False, True]
    plain.calc = SinglePointCalculator(plain, energy=1.0)
    fixed = plain.copy()
    fixed.set_constraint(FixAtoms([0]))
    marked = plain.copy()
    marked.note = "mine"
    mine = plain.copy()
    mine.__class__ = Mine
    for atoms in (plain, fixed, marked, mine):
        new, ref = _copy_atoms(atoms), atoms.copy()
        assert type(new) is type(ref) and vars(new).keys() == vars(ref).keys() and new == ref
        assert new.info == ref.info and new.calc is None and len(new.constraints) == len(ref.constraints)
        assert new.arrays.keys() == ref.arrays.keys() and np.array_equal(new.get_celldisp(), ref.get_celldisp())
        assert all(a.dtype == ref.arrays[k].dtype and np.array_equal(a, ref.arrays[k]) for k, a in new.arrays.items())
        before = [a.copy() for a in (atoms.positions, atoms.cell.array, atoms.pbc, atoms.get_celldisp())]
        new.positions += 1.0
        new.cell[0, 0] += 1.0
        new.pbc = False
        new.set_celldisp([3.0, 3.0, 3.0])
        new.arrays["site"][0] = 9
        new.info["nested"]["a"].append(3)
        after = (atoms.positions, atoms.cell.array, atoms.pbc, atoms.get_celldisp())
        assert all(np.array_equal(x, y) for x, y in zip(before, after))
        assert atoms.info["nested"] == {"a": [1, 2]} and atoms.arrays["site"][0] == 0


def test_auto_refill_does_not_read_the_clock(monkeypatch):
    """``refill="auto"`` decides from modelled costs: the same batches whatever the (here wildly jumping) step
    times are, so repeated runs agree. ``TM_REFILL_RULE=timed`` is the earlier rule that measures them."""

    import turbomace.relax.driver as drv

    initial = argon(8, seed=2)
    kw = dict(optimizer=FIRE(), fmax=1e-3, steps=3000, max_atoms=15, refill="auto", return_stats=True)
    runs = []
    for scale in (0.0, 1.0, 50.0):
        t = {"now": 0.0, "k": 0}

        def clock(scale=scale, t=t):
            t["k"] += 1
            t["now"] += scale * (1 + (t["k"] * 7919) % 13) * 1e-3
            return t["now"]

        monkeypatch.setattr(drv.time, "perf_counter", clock)
        runs.append(Relaxation._run_with_options([a.copy() for a in initial], LJModel(), **kw))
        monkeypatch.undo()
    (ref, st_ref) = runs[0]
    assert st_ref.refills >= 1
    for res, st in runs[1:]:
        assert st.batch_atoms == st_ref.batch_atoms and st.refills == st_ref.refills
        _results_equal(ref, res)


def test_auto_refill_model_costs():
    """A rebuild the skin forces anyway makes a refill cheaper, and queued structures make frozen atoms dearer."""
    from turbomace.relax.driver import _REFILL_MODEL, _refill_model

    for key in _REFILL_MODEL:
        a, b, refill, rebuild = _refill_model(*key)
        assert min(a, b, refill, rebuild) > 0
    assert _refill_model("cuda", "fp32") != _refill_model("cuda", "fp64")
    assert _refill_model("cuda", "anything") == _refill_model("cuda", "fp64")


def test_timed_rule_runs(monkeypatch):
    monkeypatch.setenv("TM_REFILL_RULE", "timed")
    initial = argon(6, seed=7)
    res, st = Relaxation(LJModel(), max_atoms=12, refill="auto").run([a.copy() for a in initial], fmax=1e-3, steps=3000, return_stats=True)
    assert all(r.converged for r in res) and len(st.batch_atoms) >= 2

@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("optimizer,precision", [("lbfgs", "fp32"), ("fire", "fp64")])
def test_cuda_relax_counts_only_graph_matches_stored_edges(monkeypatch, precision, optimizer):
    """Relaxation (with the cell, so the virial is on and the cell moves) rebuilds with a counts-only graph under
    ``TM_MD_REGEN=1`` and follows the stored-edge list
    (``TM_MD_REGEN=0``) bit for bit at a fixed tile size, rebuilds included; with L-BFGS and FIRE. With ``TM_REGEN_ONCE=0`` (the edges regenerated in every pass) and with its default (materialised
    once per call)."""
    from support.helpers import make_model, regen_cases, regen_env, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    program = export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))
    a = [s for s in sample_structures() if s.pbc.all()][0] * (5, 5, 5)
    a.rattle(0.05, seed=4)
    res = {}
    for mode, once in regen_cases():
        regen_env(monkeypatch, mode, once)
        tm = load(program, device="cuda", precision=precision)
        e = tm.engine
        e.tile_rows, e.keep_tiles, e.lazy_tile_lists, e.regen_edges, e.tile_geometry = 128, 0, 1, 1, 1
        opt = {"lbfgs": LBFGS, "fire": FIRE}[optimizer]()
        res[mode, once], st = Relaxation(tm, optimizer=opt, cell=ExpCell(), skin=0.05).run(
            [a], fmax=1e-9, steps=25, return_stats=True)
        assert st.rebuilds > 1
        if once == "0":
            assert bool(e.memory_report()["graph_counts_only"]) == (mode == "1"), mode
    for case in regen_cases()[1:]:
        x, y = res["0", "0"][0], res[case][0]
        assert not x.failed and not y.failed
        assert np.array_equal(x.atoms.positions, y.atoms.positions) and np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
        assert x.energy == y.energy


def test_replaced_optimizer_steps_are_not_fused(monkeypatch):
    """The fused CUDA step stands in for the optimiser's own ``step`` only: one replaced on the object or on the class, or
    of a subclass, is called."""
    from turbomace.relax._fused import _own_step

    class Mine(LBFGS):
        pass

    hooked = LBFGS()
    hooked.step = lambda *args: None
    assert all(map(_own_step, (LBFGS(memory=5), FIRE(), FIRE2()))) and not _own_step(hooked) and not _own_step(Mine())
    monkeypatch.setattr(LBFGS, "step", lambda self, *args: None)
    assert not _own_step(LBFGS())


def test_optimizer_step_out_of_memory_releases_the_engine_and_repeats_the_step(monkeypatch):
    """The optimiser step runs out of memory beside a large engine's workspace (2.1M atoms: the L-BFGS graph capture): the driver gives the workspace back once and takes the same (pure) step again."""
    import turbomace.relax.driver as drv

    released = []
    monkeypatch.setattr(drv, "_release_for_optimizer", lambda tm, n: released.append(n) or True)
    ref = Relaxation(LJModel(), optimizer=LBFGS()).run(argon(), fmax=1e-4, steps=200)[0]
    released.clear()
    real, calls = LBFGS.step, []

    def step(self, *args, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return real(self, *args, **kw)

    monkeypatch.setattr(LBFGS, "step", step)
    got = Relaxation(LJModel(), optimizer=LBFGS()).run(argon(), fmax=1e-4, steps=200)[0]
    assert len(released) >= 2  # before the first step of each batch (the helper stubbed above), and for the failed step
    assert got.converged and np.array_equal(got.atoms.positions, ref.atoms.positions) and got.energy == ref.energy
    monkeypatch.setattr(drv, "_release_for_optimizer", lambda tm, n: False)  # nothing to release: the error stands
    calls.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        Relaxation(LJModel(), optimizer=LBFGS()).run(argon(), fmax=1e-4, steps=200)


@pytest.mark.parametrize("lean", ["0", "1"])
def test_out_of_memory_after_the_optimizer_step_repeats_the_whole_step(monkeypatch, lean):
    """An allocation failure later in the step (here the cell update, after the optimiser has written its
    state; L-BFGS's history ring in place with TM_LBFGS_LEAN=1) restores the batch and the optimiser state, gives the
    workspace back and takes the whole step again: the same relaxation bit for bit."""
    import turbomace.relax.driver as drv

    monkeypatch.setenv("TM_LBFGS_LEAN", lean)
    released = []
    monkeypatch.setattr(drv, "_release_for_optimizer", lambda tm, n: released.append(n) or True)
    run = lambda: Relaxation(LJModel(), optimizer=LBFGS(), cell=ExpCell()).run(  # noqa: E731
        argon(1), fmax=1e-4, steps=300)[0]
    ref = run()
    assert ref.converged and ref.steps > 7
    real, calls = ExpCell.advance, []

    def advance(self, *args, **kw):
        calls.append(1)
        if len(calls) in (3, 7):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
        return real(self, *args, **kw)

    monkeypatch.setattr(ExpCell, "advance", advance)
    released.clear()
    got = run()
    assert len(released) >= 3  # the first step of the batch, then once per injected failure
    assert got.steps == ref.steps and got.energy == ref.energy
    assert np.array_equal(got.atoms.positions, ref.atoms.positions)
    assert np.array_equal(got.atoms.cell.array, ref.atoms.cell.array)


@pytest.mark.parametrize("cell", ["fixed", "exp"])
def test_relaxation_in_host_tiles(cell, monkeypatch):
    """Host tiles (TurboMACE.host_tiling), chosen or after the structure did not fit on the device, take the
    ordinary steps."""
    import importlib

    from ase import Atoms

    from support.model_cases import variant_export
    from turbomace.model import TurboMACE
    from turbomace.relax import FIRE, ExpCell, NoCell, Relaxation

    model = TurboMACE(variant_export("agnesi_zbl"), device="cpu")
    rng = np.random.default_rng(0)
    x = (np.stack(np.meshgrid(*map(np.arange, (4, 3, 3)), indexing="ij"), -1).reshape(-1, 3) + 0.5) * 2.7
    atoms = Atoms(numbers=rng.choice(model.atomic_numbers, 36), positions=x + rng.normal(size=x.shape) * 0.05,
                  cell=np.array([4, 3, 3]) * 2.7, pbc=True)

    def run():
        relaxation = Relaxation(model, optimizer=FIRE(), cell=NoCell() if cell == "fixed" else ExpCell(), skin=0.0)
        return relaxation.run(atoms, fmax=1e-3, steps=5)

    ref = run()
    model.host_tiling = 600
    got = [run()]
    assert model.host_tiling == 600
    model.host_tiling = "auto"
    driver = importlib.import_module("turbomace.relax.driver")
    monkeypatch.setattr(driver, "may_cut", lambda model, n: n == len(atoms))
    monkeypatch.setattr(driver, "_is_device_oom", lambda kind, exc: "out of memory" in str(exc))
    monkeypatch.setattr(model, "compute_torch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of memory")))
    got.append(run())
    monkeypatch.setattr(driver, "may_cut", lambda model, n: False)
    assert run().failed  # without host tiling
    for r in got:
        assert not r.failed and r.steps == ref.steps
        np.testing.assert_allclose(r.atoms.positions, ref.atoms.positions, atol=1e-11)
        np.testing.assert_allclose(r.atoms.cell.array, ref.atoms.cell.array, atol=1e-11)
        assert r.energy == pytest.approx(ref.energy, abs=1e-10)
