"""Harmonically mapped averaging (HMA) log fields of turbomace.md (#363).

A translation-invariant harmonic crystal (springs between lattice neighbours on the displacements from the lattice,
force constants that scale with the volume with one Grueneisen parameter) is the case where the HMA estimators are
exact: every logged ``energy_hma`` is ``U_lat + 3 (N - 1) kT / 2`` and, with the right ``pressure_shift``, every
``pressure_hma`` is the exact pressure, whatever the configuration. The engine cannot evaluate such a model, so it is a
duck-typed stand-in like the other MD tests' models."""

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.neighborlist import neighbor_list

from support.stub_model import StubModel
from turbomace.md import HMA, LOG_DTYPE, MD, NPT, NVE, NVT, CRescale, FixAtoms, Langevin, Ramp

torch.set_default_dtype(torch.float64)

A = 2.5          # lattice constant (A)
K = 2.0          # spring constant at V0 (eV/A^2)
GAMMA = 1.5      # Grueneisen parameter: k(V) = K (V0 / V)^(2 GAMMA)
P_LAT = 0.004    # lattice pressure -dU_lat/dV (eV/A^3)
U_LAT = -7.0     # lattice energy (eV)


def crystal(n=3):
    """Simple cubic argon-mass crystal of n^3 atoms."""
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * A
    return Atoms("Ar%d" % len(g), positions=g, cell=np.eye(3) * n * A, pbc=True)


class HarmonicLattice(StubModel):
    """``U = U_lat(V) + sum_bonds k(V)/2 |u_i - u_j|^2`` with ``u = r - r_lat`` (nearest neighbours of the lattice).

    The volume enters through ``k(V)`` and ``U_lat(V)`` only, so at the fixed cell the virial is
    ``tr W = 3 V dU/dV|_s = -3 V P_LAT + (1 - 3 GAMMA) k Q`` with ``Q = sum_bonds |u_i - u_j|^2`` (displacements scale
    with the cell at fixed scaled coordinates). The reference positions are those of ``structures`` in input order
    (one batch)."""

    r_max = 0.1  # no neighbour pairs needed

    def __init__(self, structures):
        super().__init__()
        self.ref = torch.as_tensor(np.concatenate([a.positions for a in structures]))
        bi, bj, off = [], [], 0
        for a in structures:
            i, j = neighbor_list("ij", a, 1.05 * A)
            keep = i < j
            bi.append(i[keep] + off)
            bj.append(j[keep] + off)
            off += len(a)
        self.i = torch.as_tensor(np.concatenate(bi))
        self.j = torch.as_tensor(np.concatenate(bj))
        self.vol = torch.as_tensor([a.get_volume() for a in structures])

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        sysl = system.long()
        u = positions - self.ref
        du = u[self.i] - u[self.j]
        q = positions.new_zeros(n_systems).index_add(0, sysl[self.i], (du * du).sum(1))
        out = {"energy": U_LAT + 0.5 * K * q}
        f = torch.zeros_like(positions)
        f.index_add_(0, self.i, -K * du)
        f.index_add_(0, self.j, K * du)
        out["forces"] = f
        if virial:
            tr = -3 * self.vol * P_LAT + (1 - 3 * GAMMA) * K * q
            out["dE_dstrain"] = torch.diag_embed((tr / 3)[:, None].expand(n_systems, 3))
        return out


def exact(atoms, temperature, fix_com=True):
    """``energy_hma``, ``pressure_hma`` (GPa) and the matching ``pressure_shift`` (GPa) of the harmonic lattice."""
    n, v = len(atoms), atoms.get_volume()
    kt = units.kB * temperature
    dims = 3 * (n - 1)
    dof = 3 * n - (3 if fix_com else 0)
    g = (GAMMA - 1 / 3) / v
    return (U_LAT + dims * kt / 2, (dof * kt / (3 * v) + P_LAT + dims * kt * g) / units.GPa,
            kt * (n / v + dims * g) / units.GPa)


def run(structures, temperature=300.0, steps=400, hma=HMA(), ids=None, **kw):
    model = HarmonicLattice(structures)
    opts = dict(ensemble=NVT(Langevin(friction=0.02)), timestep=2.0, log_interval=5, seed=3)
    opts.update(kw)
    return MD(model, hma=hma, **opts).run(list(structures), temperature=temperature, steps=steps, structure_ids=ids)


def test_hma_requires_a_canonical_bath():
    from turbomace.md import AdaptiveQTB, GLE, QTB

    A = np.eye(2) * 0.1
    for bath in (QTB(), AdaptiveQTB(), GLE(A, np.diag([400., 300.]), 300.),
                 GLE(A, [[300., 1.], [1., 300.]], 300.)):
        with pytest.raises(ValueError, match="canonical"):
            run([crystal(n=2)], ensemble=NVT(bath), steps=1)
    result = run([crystal(n=2)], ensemble=NVT(GLE(A, np.diag([300., 400.]), 300.)), steps=1)
    assert np.isfinite(result[0].log["energy_hma"]).all()


@pytest.mark.parametrize("temperature", [30.0, 300.0])
@pytest.mark.parametrize("fix_com", [True, False])
def test_hma_is_exact_for_a_harmonic_crystal(temperature, fix_com):
    atoms = crystal()
    e_ex, p_ex, shift = exact(atoms, temperature, fix_com)
    res = run([atoms.copy() for _ in range(3)], temperature, hma=HMA(pressure_shift=shift), fix_com=fix_com)
    for r in res:
        log = r.log[1:]  # step 0 sits on the lattice
        assert np.ptp(log["energy"]) > 0.05  # the conventional estimator fluctuates
        np.testing.assert_allclose(log["energy_hma"], e_ex, rtol=0, atol=1e-11)
        np.testing.assert_allclose(log["pressure_hma"], p_ex, rtol=1e-11, atol=1e-12)
        assert np.std(log["pressure"]) > 1e3 * np.std(log["pressure_hma"])


def test_hma_means_agree_with_the_conventional_ones():
    """<F . dr> = -3 (N - 1) kT and the conventional potential energy has the exact mean (BAOAB samples a harmonic
    crystal's positions exactly), so energy and energy_hma agree within the replicas' error bar. (The kinetic term of
    the conventional pressure carries BAOAB's O(dt^2) velocity error, so the pressure is checked by the exact test.)"""
    atoms, temperature = crystal(), 200.0
    e_ex, _, shift = exact(atoms, temperature)
    res = run([atoms.copy() for _ in range(8)], temperature, steps=3000, hma=HMA(pressure_shift=shift))
    kt, dims = units.kB * temperature, 3 * (len(atoms) - 1)
    for field, want in (("energy", e_ex), ("hma_fdr", -dims * kt)):
        means = np.array([r.log[field][40:].mean() for r in res])
        sem = means.std(ddof=1) / np.sqrt(len(means))
        assert abs(means.mean() - want) < 4 * sem, (field, means.mean(), want, sem)


def test_fit_pressure_shift_recovers_the_harmonic_value():
    atoms = crystal()
    _, p_ex, shift = exact(atoms, 300.0)
    pilot = run([atoms.copy() for _ in range(2)], 300.0, hma=HMA())  # g = 0
    fitted = HMA().fit_pressure_shift(pilot, discard=1)
    assert fitted == pytest.approx(shift, rel=1e-8)
    # from a run with another shift too
    other = run([atoms.copy()], 300.0, hma=HMA(pressure_shift=0.3 * shift))
    assert HMA(pressure_shift=0.3 * shift).fit_pressure_shift(other, discard=1) == pytest.approx(shift, rel=1e-8)


def test_default_log_and_trajectory_are_unchanged():
    atoms = crystal()
    base = run([atoms.copy()], hma=None, trajectory_interval=10)[0]
    with_hma = run([atoms.copy()], trajectory_interval=10)[0]
    assert base.log.dtype == LOG_DTYPE
    assert with_hma.log.dtype.names == LOG_DTYPE.names + ("energy_hma", "pressure_hma", "hma_fdr")
    for name in LOG_DTYPE.names:
        assert np.array_equal(base.log[name], with_hma.log[name], equal_nan=True), name
    assert np.array_equal(base.trajectory, with_hma.trajectory)
    stress = run([atoms.copy()], log_stress=True)[0].log
    assert stress.dtype.names[-4:] == ("stress", "energy_hma", "pressure_hma", "hma_fdr")
    np.testing.assert_allclose(stress["energy_hma"], with_hma.log["energy_hma"], rtol=0, atol=0)


def test_reference_options_and_batching():
    """The default reference is the start; one reference for all, one per structure; a structure's fields do not
    depend on its batch (hash noise)."""
    a, b = crystal(), crystal()
    b.positions += 0.3  # the same crystal shifted: its own lattice
    alone = [run([x.copy()], noise="hash", ids=[k])[0].log for k, x in enumerate((a, b))]
    both = run([a.copy(), b.copy()], noise="hash")
    per = run([a.copy(), b.copy()], noise="hash", hma=HMA(reference=[a, b.positions]))
    for k in range(2):
        for f in ("energy_hma", "hma_fdr"):
            np.testing.assert_allclose(both[k].log[f], alone[k][f], rtol=0, atol=1e-12)
            np.testing.assert_allclose(per[k].log[f], alone[k][f], rtol=0, atol=1e-12)
    one = run([a.copy(), a.copy()], noise="hash", hma=HMA(reference=a))
    np.testing.assert_allclose(one[0].log["energy_hma"], alone[0]["energy_hma"], rtol=0, atol=1e-12)
    # a reference off the lattice (a uniform shift is removed with the centre of mass): no longer exact
    off = run([a.copy()], hma=HMA(reference=a.positions + np.random.default_rng(1).normal(0, 0.05, (len(a), 3))))
    off = off[0].log
    assert np.std(off["energy_hma"][1:]) > 1e-6


def test_hma_refuses_what_it_does_not_cover():
    atoms = crystal()
    model = HarmonicLattice([atoms])
    with pytest.raises(TypeError):
        MD(model, hma="yes")
    for ens in (NVE(), NPT(Langevin(), CRescale(compressibility=0.01))):
        with pytest.raises(ValueError, match="fixed-cell NVT"):
            MD(model, ensemble=ens, hma=HMA()).run(atoms, steps=1)
    with pytest.raises(ValueError, match="Ramp"):
        MD(model, hma=HMA()).run(atoms, temperature=Ramp(100, 200), steps=1)
    with pytest.raises(NotImplementedError, match="constraints"):
        MD(model, hma=HMA(), constraints=[FixAtoms(indices=[0])]).run(atoms, steps=1)
    with pytest.raises(NotImplementedError, match="domains"):
        MD(model, hma=HMA(), domains=(1, 1, 1)).run(atoms, steps=1)
    with pytest.raises(ValueError, match="shape"):
        MD(model, hma=HMA(reference=np.zeros((5, 3)))).run(atoms, steps=1)
    with pytest.raises(ValueError, match="references"):
        MD(model, hma=HMA(reference=[atoms, atoms])).run(atoms, steps=1)
    with pytest.raises(ValueError):
        HMA(pressure_shift=float("nan"))
