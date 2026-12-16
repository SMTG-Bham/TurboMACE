"""Whole-trajectory and protocol checks for native biases, independent of PLUMED installation."""

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from turbomace.constraints import Hookean
from turbomace.cv import Distance
from turbomace.md import MD, NVE, NativeBias, Restraint, Wall, MovingRestraint


def test_native_trajectory_and_colvar(tmp_path):
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    cfg = dict(ensemble=NVE(), timestep=4.0, log_interval=1, trajectory_interval=1)
    model = LJModel()
    ref = MD(model, constraints=Hookean(0, 1, k=0.5), **cfg).run(at, steps=12)
    file = tmp_path / "COLVAR"
    native = NativeBias(Restraint(Distance(0, 1), 0.0, 0.5), colvar=file)
    got = MD(model, **cfg).run(at, steps=12, bias=native)
    np.testing.assert_allclose(got.trajectory, ref.trajectory, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        got.log["energy"] + got.log["bias"], ref.log["energy"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        got.log["conserved"], ref.log["conserved"], atol=1e-10, rtol=0
    )
    assert got.bias == got.log["bias"][-1]
    table = np.loadtxt(file)
    np.testing.assert_array_equal(table[:, 0], 4.0 * got.log["step"])
    np.testing.assert_array_equal(table[:, 1], got.log["cv"])
    np.testing.assert_array_equal(table[:, 2], got.log["bias"])


def test_walls_and_protocol_work():
    cv = Distance(0, 1)
    s = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    for side, expected in (("upper", [0, 0, 3]), ("lower", [0.75, 0, 0])):
        value, slope = Wall(cv, 1.0, 3.0, side=side).potential(s, 0)
        np.testing.assert_array_equal(value, expected)
        assert slope[1] == 0
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    protocol = MovingRestraint(
        cv, [0, 5, 10], [0.2, 0.3, 0.6], [1.0, 2.0, 0.5], name="d"
    )
    got = MD(LJModel(), ensemble=NVE(), timestep=1.0, log_interval=1).run(
        at, steps=12, bias=NativeBias(protocol)
    )
    centers, ks = np.array([protocol.parameters(int(t)) for t in got.log["step"]]).T
    d = got.log["d"] - centers
    force = -ks * d
    work = (force[1:] + force[:-1]) * 0.5 * np.diff(centers) + (
        d[1:] ** 2 + d[:-1] ** 2
    ) * 0.25 * np.diff(ks)
    np.testing.assert_allclose(
        got.log["d_work"], np.r_[0.0, np.cumsum(work)], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "kind", ["upper", "lower", "moving", "mc-volume", "continuous-volume"]
)
def test_native_and_external_plumed(kind, tmp_path):
    from turbomace.md import Bussi, CRescale, MonteCarloBarostat, NPT
    from turbomace.pimd import PlumedBias
    from turbomace.pimd.plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("PLUMED kernel required")
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    cv = Distance(0, 1)
    ensemble = NVE()
    if kind in ("upper", "lower"):
        center = 3.0 if kind == "upper" else 5.0
        term = Wall(cv, center, 0.2, side=kind)
        command = f"{kind.upper()}_WALLS ARG=d AT={center} KAPPA=0.2 EXP=2"
    elif kind == "moving":
        term = MovingRestraint(cv, [0, 5, 10], [3.0, 3.1, 2.8], [0.5, 0.7, 0.4])
        command = "MOVINGRESTRAINT ARG=d STEP0=0 AT0=3 KAPPA0=0.5 STEP1=5 AT1=3.1 KAPPA1=0.7 STEP2=10 AT2=2.8 KAPPA2=0.4"
    else:
        if kind == "mc-volume":
            barostat = MonteCarloBarostat(pressure=1.0, interval=2)
        else:
            barostat = CRescale(pressure=1.0, compressibility=0.05, tau=50.0)
        ensemble = NPT(Bussi(), barostat)
        term = Restraint(cv, 0.0, 0.5)
        command = "RESTRAINT ARG=d AT=0 KAPPA=0.5"
    inp = tmp_path / "plumed.dat"
    inp.write_text(
        f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2\nr: {command}\n"
    )
    md = MD(
        LJModel(),
        ensemble=ensemble,
        timestep=2.0,
        log_interval=1,
        log_stress=True,
        trajectory_interval=1,
        noise="hash",
        seed=23,
    )
    got = md.run(at, steps=14, temperature=40.0, bias=NativeBias(term))
    ref = md.run(
        at, steps=14, temperature=40.0, bias=PlumedBias(inp, policy="passthrough")
    )
    for col in ("bias", "energy", "conserved", "volume", "stress"):
        np.testing.assert_allclose(got.log[col], ref.log[col], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=1e-10
    )


@pytest.mark.slow
def test_native_umbrella_pmf():
    """Thermalised replicas in a 1 eV/A² trap give the quadratic PMF at 300 K."""
    from ase import Atoms, units
    from support.pimd_helpers import HarmonicTrap
    from turbomace.cv import Cartesian
    from turbomace.md import NVT, Langevin
    from turbomace.pimd.analysis import free_energy_profile

    centers = np.array([-0.3, -0.15, 0.0, 0.15, 0.3])
    temperature = 300.0
    k = 2.0
    at = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    windows = []
    for index, center in enumerate(centers):
        md = MD(
            HarmonicTrap(1.0),
            ensemble=NVT(Langevin(0.04)),
            timestep=1.0,
            log_interval=10,
            fix_com=False,
            seed=729 + index,
        )
        runs = md.run(
            [at.copy() for _ in range(40)],
            temperature=temperature,
            steps=450,
            bias=NativeBias(Restraint(Cartesian(0, 0), center, k)),
        )
        # Preserve within-replica correlations for the decorrelation estimate.
        windows.append(np.concatenate([r.log["cv"][16:] for r in runs]))
    bins = np.linspace(-0.31, 0.31, 10)
    for method in ("mbar", "wham"):
        pmf = free_energy_profile(
            windows,
            lambda x: 0.5 * k * (x[None] - centers[:, None]) ** 2,
            temperature,
            bins,
            method=method,
            n_bootstrap=32,
            seed=18,
        )
        exact = 0.5 * pmf.grid**2
        residual = pmf.free_energy - exact
        residual -= residual[len(residual) // 2]
        # The absolute floor covers bin integration and residual temporal correlation.
        np.testing.assert_array_less(
            abs(residual), 4 * pmf.error + 0.20 * units.kB * temperature
        )


@pytest.mark.parametrize("kind", ["harmonic", "lower", "upper", "moving"])
def test_bias_force_and_pressure_from_energy(kind):
    """Differentiate the full trial energy at fixed Cartesian and fractional positions."""
    from types import SimpleNamespace

    cv = Distance(0, 1)
    term = {
        "harmonic": Restraint(cv, 0.6, 1.7),
        "lower": Wall(cv, 1.8, 1.7, side="lower"),
        "upper": Wall(cv, 0.6, 1.7, side="upper"),
        "moving": MovingRestraint(cv, [0, 7], [0.4, 0.8], [1.2, 1.7]),
    }[kind]
    xyz = torch.tensor([[0.1, 0.5, 0.3], [3.7, 1.4, 0.7]], dtype=torch.float64)
    cell = torch.tensor(
        [[[4.2, 0, 0], [0.7, 3.8, 0], [0.2, 0.4, 4.5]]], dtype=xyz.dtype
    )
    bias = NativeBias(term)
    b = SimpleNamespace(
        pos=xyz,
        cell=cell,
        S=1,
        items=[SimpleNamespace(pbc=np.ones(3, dtype=bool))],
        offsets=[0, 2],
        system=torch.zeros(2, dtype=torch.long),
    )
    b.comp_state = [bias.init_state(b)]
    bound = bias.bind(b)
    energy, force, strain = (
        xyz.new_zeros(1),
        torch.zeros_like(xyz),
        torch.zeros_like(cell),
    )
    step = 3
    bound.apply(b, step, energy, force, strain, initial=True)
    torch.testing.assert_close(energy, bound.energy(xyz, cell, step))
    h = 1e-5
    delta = xyz.new_tensor([[0.4, -0.2, 0.1], [-0.2, 0.3, 0.5]]) * h
    cart = (
        bound.energy(xyz + delta, cell, step) - bound.energy(xyz - delta, cell, step)
    ) / (2 * h)
    torch.testing.assert_close(
        cart[0], -(force * (delta / h)).sum(), atol=1e-9, rtol=1e-9
    )
    volume = torch.linalg.det(cell)
    plus = bound.energy(xyz * (1 + h), cell * (1 + h), step)
    minus = bound.energy(xyz * (1 - h), cell * (1 - h), step)
    pressure = -(plus - minus) / (6 * h * volume)
    torch.testing.assert_close(
        pressure,
        -strain.diagonal(dim1=1, dim2=2).sum(1) / (3 * volume),
        atol=1e-9,
        rtol=1e-9,
    )
