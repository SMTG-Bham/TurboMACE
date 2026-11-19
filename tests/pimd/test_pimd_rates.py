"""RPMD rate constants by the Bennett-Chandler factorisation (#66).

Benchmark: a hydrogen atom on the symmetric Eckart barrier ``V = V0 sech^2(x/a)`` (V0 = 0.425 eV, a = 0.388 A,
crossover temperature ``hbar omega_b/(2 pi kB)`` = 283 K), the system of Craig and Manolopoulos, J. Chem. Phys. 122,
084106 (2005). The exact quantum rate, per unit reactant density along ``x`` as the RPMD rate is reported, is
``sqrt(beta/(2 pi m)) int P(E) exp(-beta E) dE`` with the analytic transmission probability
``P(E) = sinh^2(pi k a) / (sinh^2(pi k a) + cosh^2(pi/2 sqrt(8 m V0 a^2/hbar^2 - 1)))``, ``k = sqrt(2 m E)/hbar``;
with ``P(E) = h(E - V0)`` it is the classical TST rate ``(2 pi beta m)^(-1/2) exp(-beta V0)``.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import rpmd_rate

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2, as in BlueBEAR's module stack

torch.set_default_dtype(torch.float64)

V0, A, MH = 0.425, 0.388, 1.008


class Eckart(HarmonicTrap):
    """``V0 sech^2(x/a)`` along x only (free along y and z)."""

    def __init__(self):
        super().__init__(1.0)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        x = positions[:, 0] / A
        s2 = 1.0 / torch.cosh(x) ** 2
        f = torch.zeros_like(positions)
        f[:, 0] = 2 * V0 / A * s2 * torch.tanh(x)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), V0 * s2), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def exact_rate(T, m=MH):
    """Exact quantum rate (A/fs) from the Eckart transmission probability."""
    beta = 1.0 / (units.kB * T)
    e = np.linspace(1e-7, 12 * V0, 400001)
    k = np.sqrt(2 * m * e) / units.hbar
    root = np.sqrt(8 * m * V0 * A * A / units.hbar ** 2 - 1)
    y, x = np.pi * root / 2, np.pi * k * A  # P = 1 / (1 + cosh^2(y)/sinh^2(x)), in logs (no overflow)
    log_cosh = np.logaddexp(y, -y) - np.log(2)
    log_sinh = x + np.log1p(-np.exp(-2 * x)) - np.log(2)
    prob = 1.0 / (1.0 + np.exp(np.minimum(2 * (log_cosh - log_sinh), 700.0)))
    return np.sqrt(beta / (2 * np.pi * m)) * trapezoid(prob * np.exp(-beta * e), e) * units.fs


def classical_rate(T, m=MH):
    beta = 1.0 / (units.kB * T)
    return np.sqrt(1.0 / (2 * np.pi * beta * m)) * units.fs * np.exp(-beta * V0)


def hydrogen():
    return Atoms("H", positions=[[0.0, 0.0, 0.0]])


def test_exact_rate_reference():
    """The reference tends to classical TST for a heavy particle and exceeds it by tunnelling for hydrogen."""
    assert exact_rate(600.0, m=2000.0) / classical_rate(600.0, m=2000.0) == pytest.approx(1.0, abs=0.02)
    assert exact_rate(200.0) / classical_rate(200.0) > 50


def test_classical_limit_is_transition_state_theory():
    """With one bead the centroid is the particle: the frozen-coordinate mean force is the exact force (no sampling
    error), the profile integrates to the barrier, the 1D barrier top has no recrossings (kappa = 1) and the rate is
    classical TST."""
    r = rpmd_rate(hydrogen(), Eckart(), atom=0, axis=0, x_reactant=-6 * A, x_barrier=0.0, beads=1, temperature=600.0,
                  points=12, replicas=1, sampling_steps=200, discard=12.5, shooting=64, shooting_steps=80, seed=2)
    assert r.delta_f_error == 0.0
    assert r.delta_f == pytest.approx(V0 * (1 - 1 / np.cosh(6.0) ** 2), rel=2e-5)  # 12-point quadrature
    np.testing.assert_allclose(r.mean_force, 2 * V0 / A / np.cosh(r.nodes / A) ** 2 * np.tanh(r.nodes / A),
                               rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(r.kappa, 1.0)
    assert r.k == pytest.approx(classical_rate(600.0) * np.exp(V0 / np.cosh(6.0) ** 2 / (units.kB * 600.0)),
                                rel=2e-4)


@pytest.mark.slow
@pytest.mark.parametrize("T,P,low,high", [(600.0, 16, 0.9, 1.1), (200.0, 48, 0.6, 1.3)])
def test_eckart_rpmd_rate(T, P, low, high):
    """RPMD on the symmetric Eckart barrier: close to the exact rate above the crossover temperature (600 K, where
    tunnelling raises the rate 1.5-fold) and within 40% of it at 200 K, where tunnelling raises it about 110-fold over
    classical TST."""
    r = rpmd_rate(hydrogen(), Eckart(), atom=0, axis=0, x_reactant=-6 * A, x_barrier=0.0, beads=P, temperature=T,
                  points=12, replicas=4, sampling_steps=3000, discard=250.0, shooting=256, shooting_steps=160, seed=1)
    exact = exact_rate(T)
    assert low < r.k / exact < high
    assert r.k_error < 0.2 * r.k
    assert 0.95 < r.kappa_plateau <= 1.0 + 3 * r.kappa_plateau_error
    if T < 283.0:
        assert r.k > 50 * classical_rate(T)


DW_V0, DW_B = 0.25, 0.5  # double well V0 ((x/b)^2 - 1)^2: minima at +-b, barrier V0 at 0


class DoubleWell(HarmonicTrap):
    """``V0 ((x/b)^2 - 1)^2`` along x, a weak trap ``k/2 (y^2 + z^2)`` across."""

    def __init__(self):
        super().__init__(1.0)

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        x = positions[:, 0] / DW_B
        e = DW_V0 * (x * x - 1) ** 2 + 0.5 * (positions[:, 1:] ** 2).sum(1)
        f = -positions.clone()
        f[:, 0] = -4 * DW_V0 / DW_B * x * (x * x - 1)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def double_well_tst(T, x_r=-1.2):
    """Classical TST rate (1/fs) out of the left well: (2 pi beta m)^(-1/2) / int exp(-beta (V - V0)) dx."""
    beta = 1.0 / (units.kB * T)
    x = np.linspace(x_r, 0.0, 200001)
    v = DW_V0 * ((x / DW_B) ** 2 - 1) ** 2
    return np.sqrt(1.0 / (2 * np.pi * beta * MH)) * units.fs / trapezoid(np.exp(-beta * (v - DW_V0)), x)


def test_bound_reactant_classical_limit():
    """With one bead and a bound reactant, the frozen-coordinate profile is V(x) - min V on the grid, the barrier is
    V0, and k_QTST is the classical TST integral (to the trapezoid error of 121 points); kappa starts at 1."""
    r = rpmd_rate(hydrogen(), DoubleWell(), atom=0, axis=0, x_reactant=-1.2, x_barrier=0.0, beads=1,
                  temperature=600.0, points=121, replicas=1, sampling_steps=20, discard=0, shooting=64,
                  shooting_steps=4, seed=3, reactant="bound")
    v = DW_V0 * ((r.nodes / DW_B) ** 2 - 1) ** 2
    np.testing.assert_allclose(r.profile, v - v.min(), atol=2e-3 * DW_V0)
    assert r.delta_f == pytest.approx(DW_V0, rel=1e-3)
    assert r.delta_f_error < 1e-12 and r.k_qtst_error < 1e-9 * r.k_qtst  # no sampling error with one bead
    assert r.k_qtst == pytest.approx(double_well_tst(600.0), rel=2e-3)
    np.testing.assert_allclose(r.kappa, 1.0)


@pytest.mark.slow
def test_bound_reactant_quantum_rate_exceeds_classical():
    """In the double well at 300 K (hbar omega of the well 0.18 eV, about 7 kB T), zero-point energy and tunnelling
    raise the RPMD QTST rate (P = 32) far above the classical one."""
    kw = dict(atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, temperature=300.0, points=21, replicas=2,
              sampling_steps=3000, discard=250.0, shooting=32, shooting_steps=40, seed=4, reactant="bound")
    quantum = rpmd_rate(hydrogen(), DoubleWell(), beads=32, **kw)
    assert quantum.k_qtst > 10 * double_well_tst(300.0, x_r=-1.0)
    assert quantum.k_qtst_error < 0.3 * quantum.k_qtst
    assert quantum.delta_f < DW_V0  # the centroid barrier is lower than the classical one


def test_argument_checks():
    for kw in ({"axis": 3}, {"atom": 1}, {"x_barrier": -1.0}, {"bias": object()}, {"freeze_centroid": []},
               {"points": 0}, {"discard": 2.5, "sampling_steps": 10}, {"temperature": [300.0, 310.0]},
               {"reactant": "well"}, {"reactant": "bound", "points": 2}):
        args = dict(atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=1, sampling_steps=10, discard=0,
                    shooting=2, shooting_steps=2)
        args.update(kw)
        with pytest.raises(ValueError):
            rpmd_rate(hydrogen(), Eckart(), **args)
    periodic = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    with pytest.raises(ValueError, match="isolated"):
        rpmd_rate(periodic, Eckart(), atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=1)


@pytest.mark.parametrize("crash", [20, 60, 88])  # in the profile, on the dividing surface, while shooting
def test_rpmd_rate_resumes_from_its_run_directory(tmp_path, crash):
    """Interrupted in any of its three stages and called again, rpmd_rate gives the uninterrupted result bit for
    bit (#144); the constrained stages restart with their frozen-coordinate masks."""
    kw = dict(atom=0, axis=0, x_reactant=-6 * A, x_barrier=0.0, beads=2, temperature=600.0, points=3, replicas=1,
              sampling_steps=40, discard=2.5, shooting=4, shooting_steps=10, seed=2)
    ref = rpmd_rate(hydrogen(), Eckart(), **kw)
    with pytest.raises(Crash):
        rpmd_rate(hydrogen(), crash_after(Eckart(), crash), run_dir=tmp_path, checkpoint_interval=10, **kw)
    again = rpmd_rate(hydrogen(), Eckart(), run_dir=tmp_path, checkpoint_interval=10, **kw)
    for name in ("k", "k_qtst", "delta_f"):
        assert getattr(again, name) == getattr(ref, name)
    np.testing.assert_array_equal(again.mean_force, ref.mean_force)
    np.testing.assert_array_equal(again.kappa, ref.kappa)

