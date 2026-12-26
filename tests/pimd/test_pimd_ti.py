"""Takahashi-Imada reweighted estimators.

For a harmonic trap ``k/2 q^2`` the Takahashi-Imada (TI) bead potential ``V + (eps^2 hbar^2/24) |F|^2/m``
(``eps = beta/P``) is again harmonic, with ``k_TI = k + eps^2 hbar^2 k^2/(12 m)``, so the TI partition function per
Cartesian component is Trotter's with ``k_TI``:
``ln Z = (P/2) ln(m P/(beta hbar^2)) - 1/2 sum_j ln(m P/(beta hbar^2) 4 sin^2(pi j/P) + eps k_TI)``.
Its derivatives give the exact finite-P TI energies, ``E = -d ln Z/d beta`` and ``K = (m/beta) d ln Z/d m``, which
converge to the quantum values as ``1/P^4`` (Trotter: ``1/P^2``). The sampled reweighted estimators must reproduce
them.
"""

import dataclasses
import math

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace import TurboMACEWarning
from turbomace.pimd import PILE, pimd, read_log
from turbomace.pimd.estimators import TI_FIELDS, takahashi_imada
from turbomace.pimd.statistics import effective_sample_fraction, mean_and_error, reweighted_mean

torch.set_default_dtype(torch.float64)

K_TRAP, M_H, T = 1.0, 1.008, 300.0  # beta hbar omega = 2.5 for H at 300 K


def ln_z(beta, m, k, P, ti):
    """ln Z per Cartesian component of a harmonic trap at finite P, Trotter or TI (up to a constant)."""
    a = m * P / (beta * units.hbar ** 2)
    eps = beta / P
    kk = k + (eps * units.hbar) ** 2 * k * k / (12.0 * m) if ti else k
    lam = a * 4.0 * np.sin(np.pi * np.arange(P) / P) ** 2 + eps * kk
    return 0.5 * P * math.log(a) - 0.5 * np.log(lam).sum()


def exact(P, ti, m=M_H, k=K_TRAP, temperature=T):
    """``(potential, kinetic)`` per Cartesian component (eV) at finite P from derivatives of ``ln Z``."""
    beta = 1.0 / (units.kB * temperature)
    hb, hm = 1e-5 * beta, 1e-5 * m
    e = -(ln_z(beta + hb, m, k, P, ti) - ln_z(beta - hb, m, k, P, ti)) / (2 * hb)
    kin = m / beta * (ln_z(beta, m + hm, k, P, ti) - ln_z(beta, m - hm, k, P, ti)) / (2 * hm)
    return e - kin, kin


def quantum(m=M_H, k=K_TRAP, temperature=T):
    """Exact quantum potential (= kinetic) energy per component of the oscillator (eV)."""
    w = math.sqrt(k / m)
    beta = 1.0 / (units.kB * temperature)
    return units.hbar * w / 4.0 / math.tanh(beta * units.hbar * w / 2)


def hydrogens(n_walkers, n_atoms, spacing=0.3):
    return [Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)) + spacing * np.arange(n_atoms)[:, None])
            for _ in range(n_walkers)]


def test_exact_ti_values_are_fourth_order():
    """The finite-P references: Trotter's potential equals its kinetic energy (virial theorem) and converges as
    1/P^2; TI converges as 1/P^4 and is much closer at every P."""
    q = quantum()
    for P in (1, 4, 8):
        v, kin = exact(P, ti=False)
        assert v == pytest.approx(kin, rel=1e-7)
    err_trotter = [abs(sum(exact(P, False)) - 2 * q) for P in (8, 16, 32)]
    err_ti = [abs(sum(exact(P, True)) - 2 * q) for P in (8, 16, 32)]
    for a, b in zip(err_trotter, err_trotter[1:]):
        assert a / b == pytest.approx(4.0, rel=0.05)
    for a, b in zip(err_ti, err_ti[1:]):
        assert a / b == pytest.approx(16.0, rel=0.1)
    assert all(t < 0.05 * r for t, r in zip(err_ti, err_trotter))


def test_reweighted_mean_with_equal_weights_is_the_plain_mean():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=4000)) * 0.01 + rng.normal(size=4000)  # correlated
    m0, e0, g0 = mean_and_error(x, 100)
    m1, e1, g1 = reweighted_mean(x, np.full_like(x, -3.0), 100)
    assert m1 == pytest.approx(m0, rel=1e-12)
    assert e1 == pytest.approx(e0, rel=1e-9)
    assert g1 == pytest.approx(g0, rel=1e-9)
    assert effective_sample_fraction(np.zeros(50)) == pytest.approx(1.0)
    lw = np.zeros(50)
    lw[7] = 50.0  # one sample dominates
    assert effective_sample_fraction(lw) == pytest.approx(1 / 50, rel=1e-6)
    assert reweighted_mean(x[:50], lw)[0] == pytest.approx(x[7])


def test_ti_correction_is_logged_from_the_forces():
    """The logged ``ti_correction`` of the last step equals ``(eps hbar)^2/(24 P) sum |F|^2/m`` from the final
    beads (trap forces ``-k q``)."""
    P = 4
    res = pimd(hydrogens(2, 3), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=40, seed=3,
               log_interval=10)
    eps_hbar = units.hbar / (P * units.kB * T)
    for r in res:
        f2m = (K_TRAP ** 2 * (r.beads ** 2).sum()) / M_H
        assert r.log["ti_correction"][-1] == pytest.approx(eps_hbar ** 2 * f2m / (24 * P), rel=1e-6)
        assert np.all(r.log["ti_correction"] > 0)


def test_takahashi_imada_estimators_match_exact_finite_p():
    """Hydrogens in a harmonic trap at P = 4: the TI potential, primitive kinetic and total energies match their
    exact finite-P TI values within errors, and lie far closer to the quantum values than the plain estimators."""
    P, W, n = 4, 16, 8
    steps, discard = 16000, 500.0  # fs
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=steps,
               thermostat=PILE(tau=20.0), seed=17, init="free", log_interval=4)
    v_ti, k_ti = exact(P, ti=True)
    v_tr, _ = exact(P, ti=False)
    dof = 3 * n
    q = quantum()

    def replica(name, reweight):
        stats = [r.mean(name, discard, reweight=reweight) for r in res]
        return (np.mean([s[0] for s in stats]) / dof,
                np.sqrt(np.sum([s[1] ** 2 for s in stats])) / W / dof)

    for name, ref in (("potential", v_ti), ("kinetic_prim", k_ti), ("kinetic_cv", k_ti), ("energy", v_ti + k_ti)):
        m, e = replica(name, "ti")
        assert abs(m - ref) < 4 * e + 2e-3 * ref, (name, m, e, ref)
    pot_plain, _ = replica("potential", None)
    assert pot_plain == pytest.approx(v_tr, rel=0.02)
    pot_ti, _ = replica("potential", "ti")
    assert abs(pot_ti - q) < 0.25 * abs(pot_plain - q)
    frac = [effective_sample_fraction(takahashi_imada(r.log[r.log["time"] >= discard], "potential", T)[1])
            for r in res]
    assert min(frac) > 0.9  # 24 degrees of freedom: nearly even weights


def test_reweighted_energy_includes_the_virial_offset_and_covariance():
    result = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, temperature=T, steps=100,
                  timestep=0.5, seed=5, log_interval=2)
    discard = 10.
    rows = result.log[result.log["time"] >= discard]
    values, log_w = takahashi_imada(rows, "energy", T)
    offset = rows["kinetic_cv"] - rows["kinetic_prim"]
    total = result.mean("energy", discard, reweight="ti")
    assert total == pytest.approx(reweighted_mean(values, log_w, offset=offset))
    assert total[0] == pytest.approx(sum(result.mean(name, discard, reweight="ti")[0]
                                       for name in ("potential", "kinetic_cv")))
    assert abs(offset.mean()) > 1e-6  # a primitive total would fail this check


def test_takahashi_imada_contracts(tmp_path):
    res = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, temperature=T, steps=20, seed=1, log_interval=5,
               checkpoint_dir=tmp_path, checkpoint_interval=10)
    with pytest.raises(ValueError, match="no Takahashi-Imada estimator"):
        res.mean("spring", reweight="ti")
    with pytest.raises(ValueError, match="sampling temperature"):
        res.mean("kinetic_cv", reweight="ti", temperature=T + 2)
    for key, value, message in (("contraction", {"beads": 1}, "full-bead"),
                                ("freeze_centroid", "mask", "unconstrained"),
                                ("bias", {}, "unbiased")):
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(res, config={**res.config, key: value}).mean("potential", reweight="ti")
    with pytest.raises(ValueError, match="reweight"):
        res.mean("potential", reweight="tI")
    assert set(TI_FIELDS) == {"potential", "kinetic_prim", "energy", "rgyr"}
    # Uneven weights (one row dominates) warn; even ones do not.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        res.mean("potential", reweight="ti")
    log = np.tile(res.log, 10)  # 50 rows
    log["ti_correction"] = 0.0
    log["ti_correction"][0] = -1.0  # exp(+beta) on one row: the others weigh nothing
    with pytest.warns(TurboMACEWarning, match="effective sample fraction"):
        dataclasses.replace(res, log=log).mean("potential", reweight="ti")
    # A log written before ti_correction existed (one column fewer) reads it as NaN, and TI refuses it.
    path = next(tmp_path.glob("walker_*/*log*"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0].rsplit(" ", 1)[0]] + [ln.rsplit(" ", 1)[0] for ln in lines[1:]]) + "\n")
    old = read_log(tmp_path, int(path.parent.name.split("_")[1]))
    assert np.isnan(old["ti_correction"]).all() and np.isfinite(old["potential"]).all()
    with pytest.raises(ValueError, match="older TurboMACE"):
        takahashi_imada(old, "potential", T)


def test_virial_offset_includes_covariance():
    rng = np.random.default_rng(9)
    x = rng.normal(size=512)
    log_w = np.cos(x)
    w = np.exp(log_w) / np.mean(np.exp(log_w))
    ratio = np.mean(w * x)
    offset = -w * (x - ratio) + 0.01 * x
    actual = reweighted_mean(x, log_w, offset=offset)
    expected = mean_and_error(0.01 * x)
    assert actual == pytest.approx((ratio + offset.mean(), *expected[1:]))
    assert reweighted_mean(x, np.zeros_like(x), 5, offset=offset) == pytest.approx(mean_and_error((x + offset)[5:]))


def test_two_bead_ti_radius_matches_harmonic_path_geometry():
    # For P=2 the radius is the length of the three-component antisymmetric normal mode divided by sqrt(2).
    from turbomace.pimd.driver import LOG_DTYPE

    beta = 1 / (units.kB * T)
    eps = beta / 2
    spring = 4 * M_H / (eps * units.hbar**2)
    rng = np.random.default_rng(301)
    modes = rng.normal(size=(60000, 2, 3)) / np.sqrt([[[eps * K_TRAP], [spring + eps * K_TRAP]]])
    log = np.zeros(len(modes), dtype=LOG_DTYPE)
    log["rgyr"] = np.linalg.norm(modes[:, 1], axis=1) / np.sqrt(2)
    log["ti_correction"] = (eps * units.hbar * K_TRAP)**2 * (modes**2).sum(axis=(1, 2)) / (48 * M_H)
    radius, error, _ = reweighted_mean(*takahashi_imada(log, "rgyr", T))
    k_ti = K_TRAP + (eps * units.hbar * K_TRAP)**2 / (12 * M_H)
    exact_radius = 2 / np.sqrt(np.pi * (spring + eps * k_ti))
    assert abs(radius - exact_radius) < 4 * error


def test_reweight_uses_each_walkers_sampling_temperature():
    results = pimd(hydrogens(2, 2), HarmonicTrap(K_TRAP), beads=4, temperature=[T, 2 * T],
                   steps=12, log_interval=2, structure_ids=[12, 3])
    for r, temp in zip(results, (T, 2 * T)):
        assert r.mean("rgyr", reweight="ti") == pytest.approx(reweighted_mean(*takahashi_imada(r.log, "rgyr", temp)))
        with pytest.raises(ValueError, match="sampling temperature"):
            r.mean("rgyr", reweight="ti", temperature=3 * T - temp)
