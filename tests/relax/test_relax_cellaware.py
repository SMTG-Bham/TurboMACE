"""CellAwareBFGS and the FIRE / FIRE 2.0 rules of Guenole et al., Comput. Mater. Sci. 175, 109584 (2020).

ASE is used only as a black-box oracle (its public optimisers and FrechetCellFilter on the same Lennard-Jones
potential).
"""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS as ASE_BFGS

from support.relax_helpers import LJCalculator, LJModel
from turbomace.relax import BFGS, FIRE, FIRE2, CellAwareBFGS, ExpCell, NoCell, Optimizer, Relaxation
from turbomace.relax.optimizers import GPA_PER_EV_A3, Layout, cap_norm

torch.set_default_dtype(torch.float64)

K_LJ = 2.2  # GPa: the bulk modulus of the test's Lennard-Jones argon at its minimum (from E(V))


def strained(seed, reps=(1, 1, 2), strain=0.04):
    """A rattled fcc argon crystal under a random homogeneous strain of about ``strain``."""
    rng = np.random.default_rng(seed)
    a = bulk("Ar", "fcc", a=5.25, cubic=True) * reps
    a.rattle(0.03, seed=seed)
    a.set_cell(a.cell @ (np.eye(3) + strain * rng.normal(size=(3, 3))), scale_atoms=True)
    return a


# ---------------------------------------------------------------- the class contract

@pytest.mark.parametrize("obj", [CellAwareBFGS(maxstep=0.1, alpha=30.0, bulk_modulus=50.0, poisson_ratio=-0.2),
                                 FIRE2(abc=True, initial_delay=False), FIRE2(reevaluate=False),
                                 FIRE2(abc=True, reevaluate=True)], ids=repr)
def test_round_trip_and_repr(obj):
    assert Optimizer.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj


@pytest.mark.parametrize("make", [lambda: CellAwareBFGS(bulk_modulus=0), lambda: CellAwareBFGS(poisson_ratio=0.5),
                                  lambda: FIRE2(initial_delay="yes"), lambda: FIRE2(reevaluate=1)])
def test_invalid_arguments(make):
    with pytest.raises(ValueError):
        make()


def test_cell_block_is_the_isotropic_stiffness():
    """B = s (2 mu I + lam v v^T): on symmetric strains it is s C with the requested K and nu, and the prior is its
    inverse."""
    opt = CellAwareBFGS(bulk_modulus=100.0, poisson_ratio=0.25)
    s = torch.tensor([2.0, 0.5])
    hinv = opt.cell_block_inverse(s)
    lam, mu = opt.lame()
    v = torch.eye(3).reshape(9)
    b = s.view(-1, 1, 1) * (2 * mu * torch.eye(9) + lam * v[:, None] * v[None, :])
    assert torch.allclose(hinv @ b, torch.eye(9).expand(2, 9, 9), atol=1e-12)
    k = 100.0 / GPA_PER_EV_A3
    hyd = torch.eye(3).reshape(9) * 1e-3  # e I: H = s 9 K e^2 / 2
    assert torch.allclose(hyd @ b[0] @ hyd, torch.tensor(2.0 * 9 * k * 1e-6))
    assert abs(lam / (2 * (lam + mu)) - 0.25) < 1e-12 and abs(lam + 2 * mu / 3 - k) < 1e-12
    shear = torch.zeros(3, 3)
    shear[0, 1] = shear[1, 0] = 1e-3  # pure shear: H = s 2 mu (2 e^2) / 2 per unit
    assert torch.allclose(shear.reshape(9) @ b[0] @ shear.reshape(9), torch.tensor(2.0 * 2 * mu * 2e-6))


def test_exp_cell_stiffness_scale_matches_the_lj_hessian():
    """``stiffness_scale`` (V0/n^2 for ExpCell) times the stiffness is the curvature of the energy in the
    optimiser's cell variable X. Two independent routes at the LJ minimum: the bulk modulus K = V E''(V) from a
    fit of E(V), and the finite-difference curvature of E along X = t I, mapped to a cell by ExpCell.geometry
    (the optimiser's own map), which for an isotropic stiffness is s * 9 K. A scale off by a factor of n (or any
    factor beyond a few per cent) fails."""
    def lj(atoms):
        atoms.calc = LJCalculator()
        return atoms.get_potential_energy()

    lattice = np.linspace(5.25, 5.45, 21)
    vols = lattice ** 3
    fit = np.polyfit(vols, [lj(bulk("Ar", "fcc", a=x, cubic=True)) for x in lattice], 4)
    roots = [r.real for r in np.roots(np.polyder(fit)) if abs(r.imag) < 1e-9 and vols[0] < r.real < vols[-1]]
    assert len(roots) == 1
    v0 = roots[0]
    k_ev = v0 * np.polyval(np.polyder(fit, 2), v0)
    assert k_ev * GPA_PER_EV_A3 == pytest.approx(K_LJ, rel=0.02)  # the constant the tests use as the prior

    a = bulk("Ar", "fcc", a=np.cbrt(v0), cubic=True)
    n = len(a)
    ref, s = torch.as_tensor(a.cell.array)[None], torch.as_tensor(a.positions)
    cf, system, filt = torch.tensor([float(n)]), torch.zeros(n, dtype=torch.int64), ExpCell()

    def energy(t):
        pos, cell = filt.geometry(s, t * torch.eye(3)[None], ref, cf, system)
        b = a.copy()
        b.set_cell(cell[0].numpy())
        b.positions = pos.numpy()
        return lj(b)

    h = 4e-3
    curv_x = (energy(h) - 2 * energy(0.0) + energy(-h)) / h ** 2
    scale = float(filt.stiffness_scale(ref, cf)[0])
    assert scale == pytest.approx(v0 / n ** 2, rel=1e-9)
    assert curv_x / (9 * scale) == pytest.approx(k_ev, rel=0.02)


def _two_system_layout(counts=(2, 4), scale=(1.5, 3.0)):
    S = len(counts)
    sysi = np.repeat(np.arange(S), counts)
    local = np.arange(sum(counts)) - np.repeat(np.cumsum(counts) - counts, counts)
    row_sys = torch.from_numpy(np.concatenate([sysi, np.repeat(np.arange(S), 3)]))
    row_local = torch.from_numpy(np.concatenate([local, np.tile(np.arange(3), S) + np.repeat(counts, 3)]))
    cell_sys, cell_dense = Layout.cell_index(counts, "cpu")
    return Layout(row_sys, S, row_local, max(counts) + 3, cell_sys, cell_dense, torch.tensor(scale))


def test_prior_layout_places_the_cell_block():
    """The prior's cell block lands on each system's cell rows in a batch with different atom counts, and only
    on the systems taking their first step."""
    opt = CellAwareBFGS(bulk_modulus=10.0)
    counts = [2, 4]
    lay = _two_system_layout(counts)
    st = opt.new_state(sum(counts) + 6, 2, lay.max_rows, torch.zeros(1))
    h = opt.seed_prior(st["h"], lay, torch.tensor([True, False]))
    assert h is st["h"]
    blk = opt.cell_block_inverse(lay.cell_scale)
    eye = torch.eye(3 * lay.max_rows) / opt.alpha
    for s, n in enumerate(counts[:1]):
        idx = torch.arange(3 * n, 3 * n + 9)
        assert torch.allclose(h[s][idx][:, idx], blk[s])
        assert torch.allclose(h[s, :3 * n, :3 * n], torch.eye(3 * n) / opt.alpha)
        assert torch.count_nonzero(h[s, :3 * n, 3 * n:3 * n + 9]) == 0
        rest = torch.ones_like(eye, dtype=torch.bool)
        rest[idx[:, None], idx[None, :]] = False
        assert torch.equal(h[s][rest], eye[rest])
    assert torch.equal(h[1], eye)  # not first: untouched


def test_cell_aware_step_has_no_host_sync():
    """A CellAwareBFGS step (first and later) runs no data-dependent-size or scalar-read op, the ops that block
    on the host on CUDA (aten.nonzero, aten._local_scalar_dense / .item(), aten.is_nonzero)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Ops(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.names = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.names.add(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    opt = CellAwareBFGS()
    lay = _two_system_layout()
    R = lay.row_sys.shape[0]
    st = opt.new_state(R, 2, lay.max_rows, torch.zeros(1))
    live = torch.ones(2, dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)
    with Ops() as ops:
        for _ in range(3):
            x, f = torch.randn(R, 3, generator=gen), torch.randn(R, 3, generator=gen)
            opt.step(st, lay, x, f, live)
    assert "addmm" in ops.names or "bmm" in ops.names or "mul" in ops.names  # the mode saw the step
    assert not ops.names & {"nonzero", "_local_scalar_dense", "is_nonzero", "item", "masked_select"}, ops.names


# ---------------------------------------------------------------- CellAwareBFGS against BFGS and ASE

@pytest.fixture(scope="module")
def strained_runs():
    structures = [strained(seed) for seed in range(3)]
    plain = Relaxation(LJModel(), optimizer=BFGS()).run(structures, fmax=1e-4, steps=3000)
    aware = Relaxation(LJModel(), optimizer=CellAwareBFGS(bulk_modulus=K_LJ)).run(structures, fmax=1e-4, steps=3000)
    return structures, plain, aware


def test_cell_aware_bfgs_needs_fewer_steps_than_bfgs(strained_runs):
    _, plain, aware = strained_runs
    assert all(r.converged for r in plain + aware)
    steps_plain, steps_aware = [r.steps for r in plain], [r.steps for r in aware]
    assert sum(steps_aware) < 0.8 * sum(steps_plain), (steps_aware, steps_plain)
    assert all(a <= p for a, p in zip(steps_aware, steps_plain)), (steps_aware, steps_plain)


def test_cell_aware_bfgs_reaches_the_ase_minimum():
    """Same minimum as ASE's BFGS with FrechetCellFilter (soft argon: compare at fmax 1e-5, as test_relax.py)."""
    a = strained(1)
    r = Relaxation(LJModel(), optimizer=CellAwareBFGS(bulk_modulus=K_LJ)).run(a, fmax=1e-5, steps=3000)
    ref = a.copy()
    ref.calc = LJCalculator()
    ASE_BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=1e-5, steps=5000)
    assert r.converged and not r.failed
    assert abs(r.energy - ref.get_potential_energy()) / len(a) < 1e-8
    assert np.allclose(r.atoms.cell.cellpar()[:3], ref.cell.cellpar()[:3], atol=5e-4)
    assert np.linalg.norm(r.atoms.get_forces(), axis=1).max() < 1e-5


def test_batched_equals_one_at_a_time_and_fixed_cell_is_bfgs():
    structures = [strained(seed, reps=(1, 1, 1 + seed % 2)) for seed in range(3)]
    opt = CellAwareBFGS(bulk_modulus=K_LJ)
    batch = Relaxation(LJModel(), optimizer=opt, max_atoms=12).run(structures, fmax=1e-4, steps=3000)
    alone = [Relaxation(LJModel(), optimizer=opt).run(a, fmax=1e-4, steps=3000) for a in structures]
    for b, a in zip(batch, alone):
        assert b.converged and b.steps == a.steps
        assert np.allclose(b.atoms.positions, a.atoms.positions, atol=1e-10)
    # Bitwise equality needs the same batch shapes: automatic refilling depends on measured wall time.
    fixed = Relaxation(LJModel(), optimizer=opt, cell=NoCell(), refill="eager").run(structures, fmax=1e-4, steps=3000)
    plain = Relaxation(LJModel(), optimizer=BFGS(), cell=NoCell(), refill="eager").run(structures, fmax=1e-4, steps=3000)
    for f, p in zip(fixed, plain):
        assert f.steps == p.steps and np.array_equal(f.atoms.positions, p.atoms.positions)


def test_cell_aware_bfgs_with_cell_constraints():
    a = strained(7)
    r = Relaxation(LJModel(), optimizer=CellAwareBFGS(bulk_modulus=K_LJ), cell=ExpCell(hydrostatic_strain=True)).run(a, fmax=1e-4, steps=3000)
    f = np.linalg.solve(a.cell.array, r.atoms.cell.array)
    assert r.converged and np.allclose(f, np.eye(3) * np.cbrt(np.linalg.det(f)), atol=1e-12)


# ---------------------------------------------------------------- FIRE / FIRE 2.0 rules (Guenole et al. 2020)

def _one_system(n_rows=1):
    return Layout(torch.zeros(n_rows, dtype=torch.int64), 1, torch.arange(n_rows), n_rows)


def _drive(opt, forces):
    """Step a 1-row system through the given forces; return (dt, a) after every step."""
    lay, st = _one_system(), opt.new_state(1, 1, 1, torch.zeros(1))
    live = torch.ones(1, dtype=torch.bool)
    out = []
    for f in forces:
        opt.step(st, lay, torch.zeros(1, 3), torch.tensor([[f, 0.0, 0.0]]), live)
        out.append((float(st["dt"][0]), float(st["a"][0])))
    return out


def test_fire_grows_dt_once_n_positive_steps_exceed_n_min():
    """Algorithm 1, lines 9-13: N(P>0) counts the current step; dt grows on the first step where it exceeds N_min.
    The first step is a plain MD step from rest."""
    opt = FIRE(n_min=3)
    hist = _drive(opt, [1.0] * 6)  # constant force: every step after the first is downhill
    dts = [d for d, _ in hist]
    # step 1 fresh, steps 2.. have N(P>0) = 1, 2, 3, 4, 5: growth at N = 4 (step 5)
    assert dts[:4] == [0.1] * 4 and dts[4] == pytest.approx(0.11) and dts[5] == pytest.approx(0.121)


def test_fire2_initial_delay_and_dt_min():
    """Algorithm 2: no dt cut or alpha reset during the first N_delay iterations (line 22); later an uphill step
    halves dt only if dt * f_dec >= dt_min (lines 23-25). One call per iteration (reevaluate=False): with the
    evaluation after the half step back an uphill iteration takes two calls (test below)."""
    opt = FIRE2(n_min=4, dtmin=0.03, reevaluate=False)
    # alternate the force sign so every second step is uphill
    hist = _drive(opt, [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    dts = [d for d, _ in hist]
    # iterations 1-3 (< N_delay = 4): no cut; iteration 4 (uphill): 0.05; iteration 6: 0.025 < 0.03: kept at 0.05
    assert dts[:3] == [0.1, 0.1, 0.1]
    assert dts[3] == pytest.approx(0.05) and dts[5] == pytest.approx(0.05) and dts[7] == pytest.approx(0.05)
    # without the delay the first iteration (v = 0, so P = 0: the P <= 0 branch) already cuts 0.1 -> 0.05; the
    # uphill second one would give 0.025 < dt_min, so dt stays 0.05
    off = [d for d, _ in _drive(FIRE2(n_min=4, dtmin=0.03, initial_delay=False, reevaluate=False), [1.0, -1.0])]
    assert off == pytest.approx([0.05, 0.05])
    off = [d for d, _ in _drive(FIRE2(n_min=4, dtmin=1e-3, initial_delay=False, reevaluate=False), [1.0, -1.0])]
    assert off == pytest.approx([0.05, 0.025])


def test_fire2_evaluates_after_the_half_step_back():
    """An uphill iteration returns only the half step back (line 28); the next call takes the MD step from
    rest with the forces of the corrected point and starts no iteration. Without reevaluate, the MD step uses the
    force of the point before the step back, in the same displacement."""
    def run(opt, forces):
        lay, st = _one_system(), opt.new_state(1, 1, 1, torch.zeros(1))
        live = torch.ones(1, dtype=torch.bool)
        out = []
        for f in forces:
            dx = opt.step(st, lay, torch.zeros(1, 3), torch.tensor([[f, 0.0, 0.0]]), live)
            out.append((float(dx[0, 0]), int(st["i"][0]), bool(st["pend"][0])))
        return out, st

    # dt = 0.1 throughout (the first N_delay = 20 iterations cut nothing); unit masses: dx = dt^2 f from rest
    hist, st = run(FIRE2(), [1.0, -1.0, 2.0, 1.0])
    assert hist[0] == (pytest.approx(0.01), 1, False)     # first iteration: MD step from rest
    assert hist[1] == (pytest.approx(-0.005), 2, True)    # uphill: half step back only (-0.5 dt v)
    assert hist[2] == (pytest.approx(0.02), 2, False)     # same iteration: MD step with the new force 2.0
    assert hist[3][1:] == (3, False) and int(st["n"][0]) == 1  # next iteration: downhill (P = v f > 0)
    old, _ = run(FIRE2(reevaluate=False), [1.0, -1.0])
    assert old[1] == (pytest.approx(-0.005 - 0.01), 2, False)  # step back plus the MD step with the old force -1.0
    assert FIRE2().reevaluate and not FIRE2(abc=True).reevaluate


class _FIRE2Before517(FIRE2):
    """``FIRE2.step`` as it was before FIRE 2.0 re-evaluated after the half step back (a frozen copy): ``reevaluate=False`` must reproduce it bit for bit."""

    tags = {k: v for k, v in FIRE2.tags.items() if k != "pend"}

    def step(self, st, lay, x, f, live):
        v = st["v"]
        p = lay.sdot(f, v)
        up = live & ~st["fresh"] & (p > 0)
        down = live & ~(p > 0)
        n = torch.where(up, st["n"] + 1, torch.where(down, torch.zeros_like(st["n"]), st["n"]))
        it = st["i"] + live.to(torch.int64)
        grow = up & (n > self.n_min)
        shrink = down & ~(it < self.n_min) if self.initial_delay else down
        dt_old = st["dt"]
        dt = torch.where(grow, torch.clamp(dt_old * self.finc, max=self.dtmax), dt_old)
        dt = torch.where(shrink & (dt_old * self.fdec >= self.dtmin), dt_old * self.fdec, dt)
        a = torch.where(grow, st["a"] * self.fa, st["a"])
        a = torch.where(shrink, torch.full_like(a, self.astart), a)
        back = -0.5 * lay.rows(dt / dt_old) * st["last"]
        back = torch.where(lay.rows(down), back, torch.zeros_like(back))
        v = torch.where(lay.rows(down), torch.zeros_like(v), v)
        v = torch.where(lay.rows(live), v + lay.rows(dt) * f, v)
        fn = lay.sdot(f, f).sqrt().clamp_min(1e-300)
        vn = lay.sdot(v, v).sqrt()
        mixed = (1 - lay.rows(a)) * v + lay.rows(a * vn / fn) * f
        if self.abc:
            a = a.clamp_min(1e-10)
            mixed = mixed * lay.rows(1.0 / (1.0 - (1.0 - a) ** (n + 1).to(a.dtype)))
            vmax = lay.rows(self.maxstep / dt)
            mixed = torch.maximum(torch.minimum(mixed, vmax), -vmax)
        v = torch.where(lay.rows(live), mixed, v)
        dr = lay.rows(dt) * v
        if not self.abc:
            dr = cap_norm(lay, dr, self.maxstep)
        dr = dr * lay.rows(live)
        st.update(v=v, dt=dt, a=a, n=n, i=it, fresh=st["fresh"] & ~live,
                  last=torch.where(lay.rows(live), dr, st["last"]))
        return dr + back


@pytest.mark.parametrize("abc", [False, True])
def test_fire2_without_reevaluate_is_the_step_before_517(abc):
    """FIRE2(reevaluate=False), and ABC-FIRE by default, take the steps of the code before that change bit for bit (with
    refills, a variable cell and a fixed cell)."""
    structures = [strained(seed, reps=(1, 1, 1 + seed % 2)) for seed in range(4)]
    for cell in (ExpCell(), NoCell()):
        runs = [Relaxation(LJModel(), optimizer=opt, cell=cell, max_atoms=12, refill="eager").run(
            [a.copy() for a in structures], fmax=1e-3, steps=3000)
            for opt in ((FIRE2(abc=True) if abc else FIRE2(reevaluate=False)), _FIRE2Before517(abc=abc))]
        for a, b in zip(*runs):
            assert a.converged and a.steps == b.steps and a.energy == b.energy
            assert np.array_equal(a.atoms.positions, b.atoms.positions)
            assert np.array_equal(a.atoms.cell.array, b.atoms.cell.array)


def test_fire2_defaults_are_table_1():
    """Table 1 of Guenole et al. with dt = 0.1: tmax 10, tmin 0.02, delaystep 20, dtgrow 1.1, dtshrink 0.5,
    alpha0 0.25, alphashrink 0.99, initialdelay yes."""
    o = FIRE2()
    assert (o.dtmax / o.dt, o.dtmin / o.dt) == pytest.approx((10.0, 0.02))
    assert (o.n_min, o.finc, o.fdec, o.astart, o.fa, o.initial_delay) == (20, 1.1, 0.5, 0.25, 0.99, True)
    f = FIRE()  # Bitzek et al. 2006: N_min 5, f_inc 1.1, f_dec 0.5, alpha_start 0.1, f_alpha 0.99
    assert (f.n_min, f.finc, f.fdec, f.astart, f.fa, f.dtmax / f.dt) == (5, 1.1, 0.5, 0.1, 0.99, 10.0)
