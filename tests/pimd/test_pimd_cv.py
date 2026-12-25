"""Collective-variable dividing surfaces for RPMD rates: ``CartesianCV``, ``DistanceCV``,
``pimd(..., constrain_centroid=...)`` and ``rpmd_rate(..., cv=...)``.

References are exact because every model here is harmonic in each atom's position: the ring polymer's centroid
mode then decouples from the internal modes, so at any ``P`` the centroids are independent Gaussians about the trap
centres with variance ``kB T / k`` per component. The free energy of a collective variable follows from that density
alone: analytically for one distance, by Monte Carlo over the Gaussian for a bond-distance difference.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import C3, K3, HarmonicTrap, ohn, ohn_centroids, xi3
from turbomace import units
from turbomace.pimd import CartesianCV, DistanceCV, pimd, rpmd_rate

torch.set_default_dtype(torch.float64)


class SpeciesTraps(HarmonicTrap):
    """Each element in its own isotropic trap ``k[Z]/2 |r - centre[Z]|^2``."""

    def __init__(self, k, centres):
        super().__init__(k)
        self.centres = {int(z): np.asarray(c, dtype=np.float64) for z, c in centres.items()}

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        table = torch.zeros((int(species.max()) + 1, 3), dtype=torch.float64, device=positions.device)
        for z, c in self.centres.items():
            if z < len(table):
                table[z] = torch.as_tensor(c)
        k = self._k(species)
        d = positions - table[species.long()]
        e = 0.5 * k * (d * d).sum(1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": -k[:, None] * d}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), d[:, :, None] * (k[:, None] * d)[:, None, :])
        return out


def _fd_check(cv, x, h=1e-5):
    g = np.zeros_like(x)
    div = 0.0
    for i in range(x.shape[0]):
        for a in range(3):
            e = np.zeros_like(x)
            e[i, a] = h
            g[i, a] = (cv.value(x + e) - cv.value(x - e)) / (2 * h)
            gp, gm = cv.gradient(x + e), cv.gradient(x - e)
            div += (gp[i, a] / (gp * gp).sum() - gm[i, a] / (gm * gm).sum()) / (2 * h)
    np.testing.assert_allclose(cv.gradient(x), g, atol=1e-8)
    assert cv.divergence(x) == pytest.approx(div, abs=1e-6)


@pytest.mark.parametrize("cv", [CartesianCV(2, 1), DistanceCV([(0, 1)]), DistanceCV([(0, 1), (1, 2)], [1, -1]),
                                DistanceCV([(0, 1), (2, 3), (1, 3)], [0.5, -2.0, 1.3])],
                         ids=["cartesian", "distance", "difference", "combination"])
def test_cv_derivatives_and_placement(cv):
    """Gradients and the divergence of ``grad xi / |grad xi|^2`` (the Jacobian term) match finite differences; the
    torch terms batched over two walkers match numpy; ``place`` lands on the requested value."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 3)) * 1.5
    _fd_check(cv, x)
    both = torch.as_tensor(np.concatenate([x, x + 0.3]))
    v, g = cv.torch_terms(both, torch.tensor([0, 4]))
    np.testing.assert_allclose(v.numpy(), [cv.value(x), cv.value(x + 0.3)], atol=1e-14)
    np.testing.assert_allclose(g.numpy(), np.concatenate([cv.gradient(x), cv.gradient(x + 0.3)]), atol=1e-14)
    y = cv.place(x, np.array([1.0, 16.0, 2.0, 12.0]), cv.value(x) + 0.2)
    assert cv.value(y) == pytest.approx(cv.value(x) + 0.2, abs=1e-12)
    X = rng.normal(size=(5, 7, 4, 3))  # batched leading axes
    assert cv.value(X).shape == cv.divergence(X).shape == cv.metric(X, np.ones(4)).shape == (5, 7)


def test_cartesian_constraint_is_the_frozen_coordinate():
    """RATTLE on a linear variable is the momentum mask: ``constrain_centroid`` with a ``CartesianCV`` reproduces
    ``freeze_centroid`` to rounding."""
    at = Atoms("H2", positions=[[0.3, 0, 0], [-0.2, 0.1, 0]])
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, 0] = True
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=200, seed=1, trajectory_interval=5)
    a = pimd(at, HarmonicTrap(2.0), freeze_centroid=[mask], **kw)
    b = pimd(at, HarmonicTrap(2.0), constrain_centroid=(CartesianCV(0, 0), 0.3), **kw)
    np.testing.assert_allclose(b.trajectory, a.trajectory, atol=1e-12)
    np.testing.assert_allclose(b.centroid_momenta, a.centroid_momenta, atol=1e-12)
    np.testing.assert_allclose(b.beads, a.beads, atol=1e-12)


def test_distance_difference_constraint_holds():
    """Two walkers held at different values of ``r_01 - r_12``: the centroid stays on its surface, ``d xi/dt = 0``,
    while the transferred atom's centroid moves along the surface and the beads spread."""
    o = Atoms("OHO", positions=[[-1.1, 0, 0], [0.05, 0.2, 0], [1.0, 0.1, 0]])
    cv = DistanceCV([(0, 1), (1, 2)], [1, -1])
    res = pimd([o, o], HarmonicTrap({8: 2.0, 1: 0.5}), constrain_centroid=(cv, [0.2, -0.3]), beads=8,
               temperature=300.0, timestep=0.5, steps=400, seed=2, trajectory_interval=1)
    m = o.get_masses()
    for r, s in zip(res, [0.2, -0.3]):
        np.testing.assert_allclose(cv.value(r.trajectory), s, atol=1e-9)
        xidot = np.einsum("tia,tia->t", cv.gradient(r.trajectory), r.centroid_momenta / m[:, None])
        assert abs(xidot).max() < 1e-12
        assert np.ptp(r.trajectory[:, 1], axis=0).min() > 0.3
        assert r.beads.std(0).mean() > 0.01


@pytest.mark.parametrize("splitting,free_ring,moving", [
    ("obabo", "exact", None), ("bcocb", "exact", None), ("bcocb", "cayley", None),
    ("bcocb", "cayley", {"H": 4.032}),
])
def test_held_centroid_conserves_energy(splitting, free_ring, moving):
    """Two free hydrogens held 1 Å apart rotate forever. BCOCB's impulses belong to half steps; with those of whole
    steps they lost 29% of their energy in this run (#1077). Each impulse uses the masses of the momenta."""
    h2 = Atoms("HH", positions=[[0, 0, 0], [1.0, 0, 0]])
    h2.set_velocities([[0, 0.02, 0], [0, -0.02, 0]])
    res = pimd(h2, HarmonicTrap(0.0), constrain_centroid=(DistanceCV([(0, 1)]), 1.0), beads=1, temperature=300.0,
               timestep=1.0, steps=1000, thermostat=None, splitting=splitting, free_ring=free_ring, log_interval=100,
               sampling_masses=moving)
    e = res.log["conserved"]
    assert e[0] > 0.1
    np.testing.assert_allclose(e, e[0], rtol=1e-4)


def test_restart_keeps_the_constraint(tmp_path):
    """The configuration records the variable and its values: a restart with another value is refused."""
    o = Atoms("OHO", positions=[[-1.1, 0, 0], [0.05, 0.2, 0], [1.0, 0.1, 0]])
    cv = DistanceCV([(0, 1), (1, 2)], [1, -1])
    kw = dict(beads=2, steps=20, checkpoint_dir=tmp_path / "c", checkpoint_interval=10)
    pimd(o, HarmonicTrap(1.0), constrain_centroid=(cv, 0.1), **kw)
    with pytest.raises(ValueError, match="constrain_centroid"):
        pimd(o, HarmonicTrap(1.0), constrain_centroid=(cv, 0.2), **kw)


def test_constraint_argument_checks():
    o = Atoms("OHO", positions=[[-1.1, 0, 0], [0.05, 0.2, 0], [1.0, 0.1, 0]])
    cv = DistanceCV([(0, 1), (1, 2)], [1, -1])
    for bad in [(cv,), (cv, [0.1, 0.2]), (cv, np.nan), (DistanceCV([(0, 3)]), 0.5)]:
        with pytest.raises(ValueError):
            pimd(o, HarmonicTrap(1.0), beads=2, steps=2, constrain_centroid=bad)
    with pytest.raises(ValueError, match="cannot be combined"):
        pimd(o, HarmonicTrap(1.0), beads=2, steps=2, constrain_centroid=(cv, 0.1),
             freeze_centroid=[np.zeros((3, 3), dtype=bool)])
    with pytest.raises(TypeError):
        pimd(o, HarmonicTrap(1.0), beads=2, steps=2, constrain_centroid=(object(), 0.1))
    periodic = o.copy()
    periodic.cell, periodic.pbc = [8, 8, 8], True
    with pytest.raises(ValueError, match="isolated"):
        pimd(periodic, HarmonicTrap(1.0), beads=2, steps=2, constrain_centroid=(cv, 0.1))
    for args in ([(0, 0)], None), ([(0, 1)], [1, 2]), ([(0, 1)], [0.0]), ([], None), ([(0, -1)], None):
        with pytest.raises(ValueError):
            DistanceCV(*args)
    with pytest.raises(ValueError):
        CartesianCV(0, 3)
    base = dict(x_reactant=0.2, x_barrier=0.5, beads=1, sampling_steps=10, discard=0, shooting=2, shooting_steps=2)
    with pytest.raises(ValueError, match="not both"):
        rpmd_rate(o, HarmonicTrap(1.0), atom=0, axis=0, cv=cv, **base)
    with pytest.raises(ValueError, match="atom and axis"):
        rpmd_rate(o, HarmonicTrap(1.0), **base)
    with pytest.raises(TypeError):
        rpmd_rate(o, HarmonicTrap(1.0), cv=object(), **base)
    with pytest.raises(ValueError, match="x_reactant"):
        rpmd_rate(o, HarmonicTrap(1.0), cv=cv, x_barrier=0.5, beads=1)


def test_cartesian_cv_rate_is_the_coordinate_rate():
    """``rpmd_rate(cv=CartesianCV(a, x))`` is ``rpmd_rate(atom=a, axis=x)``, bit for bit."""
    h = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    kw = dict(x_reactant=-0.4, x_barrier=0.1, beads=2, temperature=300.0, points=4, replicas=2, sampling_steps=40,
              discard=0, shooting=4, shooting_steps=6, seed=5, reactant="bound")
    a = rpmd_rate(h, HarmonicTrap(1.0), atom=0, axis=0, **kw)
    b = rpmd_rate(h, HarmonicTrap(1.0), cv=CartesianCV(0, 0), **kw)
    assert (a.k, a.k_qtst, a.delta_f) == (b.k, b.k_qtst, b.delta_f)
    np.testing.assert_array_equal(a.kappa, b.kappa)


KO, KH = 4.0, 0.5  # eV/A^2


def test_distance_profile_has_the_jacobian_term():
    """O and H in harmonic traps about one point: the centroid separation is Gaussian with variance
    ``s^2 = kB T (1/kO + 1/kH)`` per component at any ``P``, so ``F(r) = kB T (r^2 / (2 s^2) - 2 ln r)`` and
    ``-dF/dr = -kB T r / s^2 + 2 kB T / r``. ``rpmd_rate`` along ``DistanceCV([(0, 1)])`` recovers this mean force
    (the ``2 kB T / r`` Jacobian term is up to 0.5 eV/A here, many standard errors) and the QTST rate
    ``(2 pi beta)^(-1/2) Z^(1/2) / int exp(-beta (F - F_b)) dr`` with ``Z = 1/m_O + 1/m_H``."""
    T = 300.0
    kt = units.kB * T
    s2 = kt * (1 / KO + 1 / KH)
    at = Atoms("OH", positions=[[0.0, 0, 0], [0.3, 0, 0]])
    r = rpmd_rate(at, HarmonicTrap({8: KO, 1: KH}), cv=DistanceCV([(0, 1)]), x_reactant=0.1, x_barrier=0.6, beads=2,
                  temperature=T, points=11, replicas=16, sampling_steps=2000, discard=100.0, shooting=16,
                  shooting_steps=4, timestep=0.5, seed=7, reactant="bound")
    exact = -kt * r.nodes / s2 + 2 * kt / r.nodes
    z = (exact - r.mean_force) / r.mean_force_error
    assert np.abs(z).max() < 4.5, z
    assert (2 * kt / r.nodes > 10 * r.mean_force_error).all()  # the Jacobian term is resolved at every node
    f = kt * (r.nodes ** 2 / (2 * s2) - 2 * np.log(r.nodes))
    np.testing.assert_allclose(r.profile, f - f.min(), atol=4 * r.delta_f_error + 0.02 * kt)
    beta = 1 / kt
    m = at.get_masses()
    c = np.full(len(r.nodes), r.nodes[1] - r.nodes[0])
    c[0] = c[-1] = 0.5 * c[0]
    k_ref = np.sqrt((1 / m[0] + 1 / m[1]) / (2 * np.pi * beta)) * units.fs / (c @ np.exp(-beta * (f - f[-1])))
    assert r.k_qtst == pytest.approx(k_ref, abs=4 * r.k_qtst_error)
    assert r.k_qtst_error < 0.1 * r.k_qtst


XI3 = xi3()  # r_OH - r_HN


def _gaussian_centroids(n, seed=0, kt=units.kB * 300.0):
    """Samples of the exact centroid density of ``SpeciesTraps(K3, C3)`` (any P): ``[n, 3, 3]``."""
    return ohn_centroids(n, np.random.default_rng(seed), kt)


@pytest.mark.parametrize("moving", [None, np.array([2.0, 8.0, 3.0])])
def test_constrained_dynamics_conserve_the_energy(moving):
    """Without a thermostat RATTLE keeps the ring polymer's energy, which needs the right impulse for each move back
    onto the surface, also with other masses ``moving`` of the momenta. (Traps at the origin, far from the start, so
    that the atoms move a long way along the surface.)"""
    r = pimd(ohn(), HarmonicTrap(K3), beads=4, temperature=300.0, timestep=0.25, steps=2400, seed=3, init="free",
             thermostat=None, log_interval=8, constrain_centroid=(XI3, 0.3), sampling_masses=moving)
    assert np.ptp(r.log["conserved"]) < 0.1 * np.std(4 * r.log["potential"])


# slow with other masses of the momenta: the energy check above covers the constraint's use of them
@pytest.mark.parametrize("moving", [None, pytest.param(np.array([2.0, 8.0, 3.0]), marks=pytest.mark.slow)])
def test_constraint_samples_the_blue_moon_weight(moving):
    """RATTLE samples the surface with the weight ``Z^(1/2)``, the premise of the reweighting: in the constrained runs
    ``<Z^(-1/2)>_c = 1 / <Z^(1/2)>`` on the surface, with the right side from the exact Gaussian centroid density.
    Along ``r_OH - r_HN`` with the H trap off the O-N axis the angle at H changes, and with it ``Z``: the
    expectation rises by 36% from ``s = 0`` to ``s = 1.1``, and the runs follow it to 2%. With other masses ``moving``
    of the momenta, ``Z`` is that of these masses."""
    values = [0.0, 0.6, 1.1]
    n = 32
    res = pimd([ohn()] * (n * len(values)), SpeciesTraps(K3, C3), beads=2, temperature=300.0, timestep=0.5,
               steps=3000, seed=3, trajectory_interval=10,
               constrain_centroid=(XI3, [v for v in values for _ in range(n)]), sampling_masses=moving)
    m = ohn().get_masses() if moving is None else moving
    x = _gaussian_centroids(4_000_000)
    s = XI3.value(x)
    for j, v in enumerate(values):
        got = np.concatenate([XI3.metric(r.trajectory[r.trajectory_steps >= 200], m) ** -0.5
                              for r in res[n * j:n * (j + 1)]]).mean()
        exact = 1.0 / np.sqrt(XI3.metric(x[np.abs(s - v) < 0.01], m)).mean()
        assert got == pytest.approx(exact, rel=0.02), (v, got, exact)


@pytest.mark.slow
def test_bond_difference_profile_and_rate():
    """``rpmd_rate`` along ``r_OH - r_HN`` (the system above) against ``F(s) = -kB T ln p(s)`` from 4e6 samples of
    the exact centroid density, and ``k_QTST`` against ``(2 pi beta)^(-1/2) <Z^(1/2)>_b / int p(s)/p(s_b) ds``.
    The dividing surface stays clear of the end of the variable's range (``|s| -> r_ON``, where the surface pinches
    around N and the ``1/r_HN`` term of ``div b`` makes the mean force heavy-tailed)."""
    T = 300.0
    kt = units.kB * T
    r = rpmd_rate(ohn(), SpeciesTraps(K3, C3), cv=XI3, x_reactant=0.0, x_barrier=0.9, beads=2, temperature=T,
                  points=10, replicas=64, sampling_steps=3000, discard=100.0, shooting=256, shooting_steps=4,
                  timestep=0.5, seed=11, reactant="bound")
    x = _gaussian_centroids(4_000_000)
    s = XI3.value(x)
    half = 0.01
    p = np.array([(np.abs(s - v) < half).mean() for v in r.nodes]) / (2 * half)
    f = -kt * np.log(p)
    sigma = np.sqrt(r.delta_f_error ** 2 + (kt * 0.02) ** 2)
    assert sigma < 0.05 * kt
    np.testing.assert_allclose(r.profile, f - f.min(), atol=4 * sigma)
    sqrt_z = np.sqrt(XI3.metric(x[np.abs(s - 0.9) < half], ohn().get_masses())).mean()
    w = np.full(len(r.nodes), r.nodes[1] - r.nodes[0])
    w[0] = w[-1] = 0.5 * w[0]
    k_ref = np.sqrt(kt / (2 * np.pi)) * sqrt_z * units.fs / (w @ (p / p[-1]))
    assert r.k_qtst == pytest.approx(k_ref, abs=4 * r.k_qtst_error + 0.02 * k_ref)


@pytest.mark.parametrize("periodic", [False, True])
def test_packed_cv_derivatives(periodic):
    """Directional derivatives include the current cell and atoms crossing a triclinic face."""
    from turbomace import cv
    import torch

    rng = np.random.default_rng(728)
    cell = torch.tensor([[[3.0, 0.0, 0.0], [1.5, 2.7, 0.0], [0.3, 0.4, 3.1]]], dtype=torch.float64)
    x = torch.from_numpy(rng.uniform(-1.8, 1.8, (6, 3)))
    pbc = np.full((1, 3), periodic)
    ref = rng.normal(size=(4, 3)).tolist()
    variables = [
        cv.Distance(1, 2),
        cv.Angle(0, 2, 1),
        cv.Torsion(3, 0, 1, 2),
        cv.Cartesian(3, 2),
        cv.GroupDistance([0, 1], [2, 3, 4], [1, 3]),
        cv.GyrationRadius([0, 2, 5]),
        cv.RMSD([2, 0, 4, 1], ref),
        cv.Coordination([0, 1, 2], [0, 2, 3], 1.3, exclude=[(1, 2)]),
        cv.Coordination([1], [2], 1.0, n=5, m=8),
        cv.CellVolume(),
        cv.CellLength(1),
        cv.LinearCombination([cv.Distance(0, 1), cv.Cartesian(0, 0)], [2.0, -0.3]),
    ]
    velocity = torch.from_numpy(rng.normal(size=x.shape))
    strain = torch.from_numpy(rng.normal(size=(3, 3)))
    eye = torch.eye(3, dtype=torch.float64)
    eps = 1.0e-6
    for variable in variables:
        f = cv.from_dict(variable.to_dict()).bind([0, 6], cell, pbc)
        v, g, tensor = f(x, cell)
        vp = f(x + eps * velocity, cell)[0]
        vm = f(x - eps * velocity, cell)[0]
        torch.testing.assert_close((vp - vm) / (2 * eps), (g * velocity).sum().reshape(1), atol=2e-8, rtol=2e-8)
        plus, minus = eye + eps * strain, eye - eps * strain
        vp, vm = f(x @ plus, cell @ plus)[0], f(x @ minus, cell @ minus)[0]
        torch.testing.assert_close((vp - vm) / (2 * eps), (tensor * strain).sum((1, 2)), atol=3e-8, rtol=2e-8)
        batched = variable.bind([0, 6, 13], cell.repeat(2, 1, 1), np.tile(pbc, (2, 1)))
        v2, g2, t2 = batched(torch.cat((x, x, x[:1])), cell.repeat(2, 1, 1))
        for actual, expected in ((v2, v.repeat(2)), (g2[:6], g), (t2, tensor.repeat(2, 1, 1))):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=repr(variable))


@pytest.mark.parametrize("periodic", [False, True])
def test_packed_cv_plumed_oracle(tmp_path, periodic):
    from turbomace import cv
    from turbomace.pimd.plumed import _Context, plumed_kernel

    pytest.importorskip("plumed")
    kernel = plumed_kernel()
    if not kernel:
        pytest.skip("set PLUMED_KERNEL for the independent CV oracle")
    seed = np.random.default_rng(723)
    cell = np.array([[5.2, 0.0, 0.0], [1.4, 4.9, 0.0], [-0.5, 0.3, 5.7]])
    xyz = seed.uniform(0.1, 0.7, (6, 3)) @ cell
    if periodic:
        xyz[2] += cell[0]
    cells = torch.tensor(cell[None], dtype=torch.float64)
    axes = np.full((1, 3), periodic)
    nopbc = "" if periodic else " NOPBC"
    reference = np.round(seed.normal(size=(4, 3)), 3)
    pdb = tmp_path / "reference.pdb"
    pdb.write_text(
        "".join(
            f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{1.0:6.2f}          C\n"
            for i, (x, y, z) in enumerate(reference)
        )
        + "END\n"
    )
    cases = [
        (cv.Distance(0, 2), "v: DISTANCE ATOMS=1,3" + nopbc, "v"),
        (cv.Angle(0, 2, 1), "v: ANGLE ATOMS=1,3,2" + nopbc, "v"),
        (cv.Torsion(3, 0, 1, 2), "v: TORSION ATOMS=4,1,2,3" + nopbc, "v"),
        (cv.Cartesian(0, 0), "v: POSITION ATOM=1 NOPBC", "v.x"),
        (
            cv.GroupDistance([0, 1], [3, 4], [1, 2]),
            "a: CENTER ATOMS=1,2 WEIGHTS=1,2"
            + nopbc
            + "\nb: CENTER ATOMS=4,5"
            + nopbc
            + "\nv: DISTANCE ATOMS=a,b"
            + nopbc,
            "v",
        ),
        (cv.GyrationRadius([0, 1, 2, 3]), "v: GYRATION ATOMS=1,2,3,4" + nopbc, "v"),
        (cv.RMSD([0, 1, 2, 3], reference.tolist()), f"v: RMSD REFERENCE={pdb} TYPE=OPTIMAL" + nopbc, "v"),
        (cv.Coordination([0, 1], [2, 3], 1.6), "v: COORDINATION GROUPA=1,2 GROUPB=3,4 R_0=1.6" + nopbc, "v"),
        (
            cv.LinearCombination([cv.Distance(0, 1), cv.Distance(0, 2)], [1.0, -2.0]),
            "a: DISTANCE ATOMS=1,2"
            + nopbc
            + "\nb: DISTANCE ATOMS=1,3"
            + nopbc
            + "\nv: COMBINE ARG=a,b COEFFICIENTS=1,-2 PERIODIC=NO",
            "v",
        ),
    ]
    if periodic:
        cases.extend(
            [
                (cv.CellVolume(), "v: VOLUME", "v"),
                (cv.CellLength(0), "c: CELL\nv: CUSTOM ARG=c.ax,c.ay,c.az FUNC=sqrt(x*x+y*y+z*z) PERIODIC=NO", "v"),
            ]
        )
    for i, (variable, commands, arg) in enumerate(cases):
        output = tmp_path / f"COLVAR{i}"
        inp = tmp_path / f"input{i}"
        inp.write_text(
            f"UNITS LENGTH=A ENERGY=eV TIME=fs\n{commands}\nbias: RESTRAINT ARG={arg} AT=0 KAPPA=1\n"
            f"PRINT ARG={arg} FILE={output} STRIDE=1 FMT=%.17g\n"
        )
        ctx = _Context(
            len(xyz),
            np.ones(len(xyz)),
            cell.copy() if periodic else None,
            0.025,
            1.0,
            inp,
            tmp_path / f"log{i}",
            False,
            kernel,
        )
        try:
            energy = ctx.calc(0, xyz, False)
            forces = ctx.forces.copy()
            ctx.kernel.cmd("update")
        finally:
            ctx.close()
        v, g, _ = variable.bind([0, len(xyz)], cells, axes)(torch.tensor(xyz), cells)
        np.testing.assert_allclose(
            v, np.loadtxt(output, ndmin=2)[:, 1], atol=1e-10, rtol=1e-10, err_msg=repr(variable)
        )
        np.testing.assert_allclose(0.5 * v.square(), energy, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(-v * g, forces, atol=1e-10, rtol=1e-10, err_msg=repr(variable))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graph capture")
def test_packed_cv_graph_capture():
    """Every CV captures with fixed addresses and observes new positions on replay."""
    from turbomace import cv
    from itertools import chain

    rng = np.random.default_rng(1728)
    x = torch.tensor(rng.normal(size=(8, 3)), dtype=torch.float64)
    cell = torch.tensor([[[4.0, 0.0, 0.0], [1.0, 4.2, 0.0], [-0.5, 0.4, 4.7]]], dtype=torch.float64)
    axes = np.ones((1, 3), dtype=bool)
    ref = rng.normal(size=(8, 3)).tolist()
    variables = [
        cv.Cartesian(1, 2),
        cv.Distance(0, 1),
        cv.Angle(0, 1, 2),
        cv.Torsion(0, 1, 2, 3),
        cv.GroupDistance([0, 1], [2, 3]),
        cv.GyrationRadius([0, 1, 2, 3]),
        cv.RMSD(list(range(8)), ref),
        cv.Coordination([0, 1], [2, 3], 2.0),
        cv.CellVolume(),
        cv.CellLength(1),
    ]
    dev, dc = x.cuda(), cell.cuda()
    functions = [v.bind([0, 8], dc, axes) for v in variables]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for evaluate in functions:
            evaluate(dev, dc)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = list(chain.from_iterable(f(dev, dc) for f in functions))
    x[2, 1] += 0.17
    dev.copy_(x)
    graph.replay()
    packed = torch.cat((dev, dev + 0.27))
    packed_cells = dc.repeat(2, 1, 1)
    for variable, single in zip(variables, functions):
        many = variable.bind([0, 8, 16], packed_cells, np.repeat(axes, 2, axis=0))(packed, packed_cells)
        for a, b in zip(single(dev, dc), many):
            assert torch.equal(a, b[: len(a)]), type(variable).__name__
    refs = chain.from_iterable(v.bind([0, 8], cell, axes)(x, cell) for v in variables)
    for output, reference in zip(outputs, refs):
        torch.testing.assert_close(output.cpu(), reference, atol=1e-11, rtol=1e-11)


def test_packed_distance_after_large_shear():
    """The closest image can leave the 27 neighbours of the setup basis under shear."""
    from ase.geometry import find_mic
    from turbomace.cv import Distance

    cells = torch.eye(3, dtype=torch.float64)[None]
    positions = torch.tensor([[0.0, 0.0, 0.0], [12.4, 0.49, 2.67]], dtype=torch.float64)
    for axes in ([True, True, True], [True, True, False]):
        f = Distance(0, 1).bind([0, 2], cells, np.array([axes]))
        sheared = torch.tensor([[[1.0, 0.0, 0.0], [25.0, 1.0, 0.0], [0.3, 0.1, 1.0]]], dtype=torch.float64)
        expected, r = find_mic(positions[1].numpy(), sheared[0].numpy(), axes)
        val, grad, _ = f(positions, sheared)
        np.testing.assert_allclose(val, r, rtol=1e-13)
        np.testing.assert_allclose(grad[1], expected / r, rtol=1e-13)


def test_packed_cv_layout_and_centroid_binding():
    import json
    from types import SimpleNamespace
    from turbomace import cv

    xyz = torch.arange(18, dtype=torch.float64).reshape(6, 3)
    cell = torch.eye(3, dtype=xyz.dtype)[None].repeat(2, 1, 1)
    state = SimpleNamespace(cells=cell, offsets=np.array([0, 3, 6]), pbc=np.zeros(2, dtype=bool))
    var = cv.from_dict(json.loads(json.dumps(cv.GyrationRadius(np.arange(3), mic=False).to_dict())))
    evaluate = var.bind_centroids(state)
    value, _, _ = evaluate(xyz, cell)
    assert (value > 0).all()
    variables = [var, cv.Cartesian(0, 1)]
    multiple = cv.bind_many(variables, state.offsets, cell, False)(xyz, cell)
    assert [a.shape for a in multiple] == [(2, 2), (6, 2, 3), (2, 2, 3, 3)]
    for i, variable in enumerate(variables):
        for columns, one in zip(multiple, variable.bind_centroids(state)(xyz, cell)):
            assert torch.equal(columns[:, i], one)
    for x, c in ((xyz[:-1], cell), (xyz, cell[:1]), (xyz.float(), cell)):
        with pytest.raises(ValueError, match="bound batch"):
            evaluate(x, c)



@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_rmsd_exact_superposition(dtype):
    from turbomace.cv import RMSD

    ref = np.random.default_rng(728).normal(size=(9, 3))
    rotation, _ = np.linalg.qr(np.random.default_rng(71).normal(size=(3, 3)))
    x = torch.tensor(ref @ rotation + [1.0, -2.5, 0.7], dtype=dtype)
    cell = torch.eye(3, dtype=dtype)[None]
    value, gradient, strain = RMSD(list(range(9)), ref, mic=False).bind([0, 9], cell, False)(x, cell)
    for output in (value, gradient, strain):
        assert torch.count_nonzero(output) == 0
