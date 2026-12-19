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
def test_native_umbrella_pmf(tmp_path):
    """Thermalised replicas in a 1 eV/A² trap give the quadratic PMF at 300 K."""
    from ase import Atoms, units
    from support.pimd_helpers import HarmonicTrap
    from turbomace.cv import Cartesian
    from turbomace.md import NVT, Langevin
    from turbomace.pimd.analysis import free_energy_profile, harmonic_bias, read_colvar

    centers = np.array([-0.3, -0.15, 0.0, 0.15, 0.3])
    temperature = 300.0
    k = np.array([2.1, 2.0, 1.9, 2.0, 2.1])
    at = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    md = MD(
        HarmonicTrap(1.0),
        ensemble=NVT(Langevin(0.04)),
        timestep=1.0,
        log_interval=10,
        fix_com=False,
        seed=729,
    )
    # Interleave centres so even a split batch evaluates several windows together.
    replicas = 40
    ids = np.tile(np.arange(len(centers)), replicas)
    paths = [tmp_path / f"COLVAR-{i}" for i in range(len(ids))]
    runs = md.run(
        [at.copy() for _ in ids],
        temperature=temperature,
        steps=450,
        bias=NativeBias(Restraint(Cartesian(0, 0), centers[ids], k[ids]), colvar=paths),
    )
    samples = [[] for _ in centers]
    for i, path, run in zip(ids, paths, runs):
        data = read_colvar(path)
        np.testing.assert_array_equal(data["cv"], run.log["cv"])
        np.testing.assert_allclose(data["bias"], 0.5 * k[i] * (data["cv"] - centers[i]) ** 2)
        samples[i].append(data["cv"][16:])
    windows = [np.concatenate(group) for group in samples]
    bins = np.linspace(-0.31, 0.31, 10)
    for method in ("mbar", "wham"):
        pmf = free_energy_profile(
            windows,
            harmonic_bias(centers, k),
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


def test_window_counts_checked_before_running(tmp_path):
    cv = Distance(0, 1)
    at = thermal_argon((1, 1, 1))
    for center, k in [([0.1], 2.0), (1.0, [1.0, 2.0, 3.0])]:
        bias = NativeBias(
            Restraint(cv, center, k), colvar=[tmp_path / "a", tmp_path / "b"]
        )
        with pytest.raises(ValueError, match="one value per structure"):
            MD(LJModel(), ensemble=NVE(), max_systems=1).run([at, at], bias=bias, steps=1)
    assert not list(tmp_path.iterdir())
    for value in ([], [1.0, np.nan], [[1.0]], [-1.0, 2.0]):
        with pytest.raises(ValueError):
            Restraint(cv, 1.0, value)


def test_single_window_matches_scalar_exactly():
    at = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    cv = Distance(0, 1)
    md = MD(LJModel(), ensemble=NVE(), timestep=1.0, log_interval=1)
    ref = md.run(at, steps=12, bias=NativeBias(Restraint(cv, 3.5, 0.2)))
    got = md.run(at, steps=12, bias=NativeBias(Restraint(cv, [3.5], [0.2])))
    np.testing.assert_array_equal(got.atoms.positions, ref.atoms.positions)
    assert got.log.tobytes() == ref.log.tobytes()


def test_window_split_failure_and_requeue(tmp_path):
    """A failed first replica forces the next one into packed row zero."""
    from turbomace.md import Langevin, NVT
    from turbomace.pimd.analysis import read_colvar

    atoms = [thermal_argon((2, 2, 2), 40.0, i, 5.26) for i in range(4)]
    atoms[0].set_velocities(atoms[0].get_velocities() * 1e12)
    ids = [42, 17, 36, 9]
    cv = Distance(0, 1)
    centers = [3.7, 3.9, 3.5, 3.6]
    stiffness = [0.2, 0.1, 0.4, 0.3]
    paths = [tmp_path / f"window-{i}" for i in range(len(ids))]
    bias = NativeBias(Restraint(cv, centers, stiffness), colvar=paths)
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=1.0, log_interval=1,
            seed=3, noise="hash", max_systems=2)
    kw = dict(temperature=40.0, steps=12)
    with pytest.warns(UserWarning):
        runs = md.run(atoms, structure_ids=ids, bias=bias, **kw)
    assert runs[0].failed and runs[0].bias is None
    assert len(read_colvar(paths[0])) == 1
    for i in (1, 2, 3):
        ref = md.run(atoms[i], structure_ids=[ids[i]],
                     bias=NativeBias(Restraint(cv, centers[i], stiffness[i])), **kw)
        assert not runs[i].failed
        np.testing.assert_allclose(runs[i].atoms.positions, ref.atoms.positions, atol=1e-12, rtol=0)
        data = read_colvar(paths[i])
        for name in ("cv", "bias"):
            np.testing.assert_array_equal(data[name], runs[i].log[name])
            np.testing.assert_allclose(data[name], ref.log[name], atol=1e-12, rtol=0)


def test_torsion_windows_and_trial_volume():
    from types import SimpleNamespace
    from turbomace.cv import CellVolume, Torsion

    xyz = torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., 0.01]],
                       dtype=torch.float64).repeat(2, 1)
    xyz[-1, 2] *= -1
    cell = torch.eye(3, dtype=xyz.dtype).repeat(2, 1, 1)
    bias = NativeBias(
        Restraint(Torsion(0, 1, 2, 3, mic=False), [3.1, -3.1], 1.5, name="tor"),
        Wall(CellVolume(), 0.8, [0.3, 0.5], name="volume_wall"),
    )
    b = SimpleNamespace(pos=xyz, cell=cell, offsets=[0, 4, 8], S=2,
                        items=[SimpleNamespace(index=i, pbc=np.ones(3, bool)) for i in [1, 0]],
                        system=torch.arange(2).repeat_interleave(4))
    state = bias.init_state(b)
    b.comp_state = [state]
    bound = bias.bind(b)
    bound.apply(b, 0, xyz.new_zeros(2), torch.zeros_like(xyz), torch.zeros_like(cell), initial=True)
    d = state["tor"] - xyz.new_tensor([-3.1, 3.1])
    assert (d.abs() > 6).all()
    torsion = 0.75 * torch.atan2(torch.sin(d), torch.cos(d)).square()
    for factor in (1.0, 1.1):
        trial = bound.energy(xyz * factor, cell * factor, 1)
        expected = torsion + xyz.new_tensor([0.5, 0.3]) * (factor**3 - 0.8)**2
        torch.testing.assert_close(trial, expected)
    torch.testing.assert_close(state["energy"], bound.energy(xyz, cell, 0))
