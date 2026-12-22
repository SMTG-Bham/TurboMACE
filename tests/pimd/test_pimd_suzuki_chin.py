"""Small deterministic checks of the Suzuki–Chin action and its estimators."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, state_from
from support.relax_helpers import LJModel, pair_energy
from turbomace import units
from turbomace.pimd import pimd
from turbomace.pimd.forces import BeadForces
from turbomace.pimd.suzuki_chin import SuzukiChinForces


def test_coupled_force_is_action_gradient():
    # The Hessian of this potential has off-diagonal atom and Cartesian blocks.
    at = Atoms("Ar2", positions=[[0, 0, 0], [3.41, 0.34, 0.2]])
    at.set_masses([2.0, 1.0])
    state = state_from([at], 4, 200.0)
    state.q[:, 1, 1] += torch.arange(4) * 0.07
    sc = SuzukiChinForces(LJModel(), state, 1e-4, skin=0.2)
    energy, force, _ = sc(state)
    q = state.q.clone().requires_grad_()
    v = pair_energy((q[:, 0] - q[:, 1]).norm(dim=-1))
    grad, = torch.autograd.grad(v.sum(), q, create_graph=True)
    action = v * q.new_tensor([2/3, 4/3] * 2)
    c = (units.hbar / (state.P * state.kt())) ** 2 / 9
    action[1::2] += c * (grad[1::2].square().sum(-1) / state.masses).sum(1)
    exact_force, = torch.autograd.grad(action.sum(), q)
    torch.testing.assert_close(energy[:, 0], action, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(force, -exact_force, rtol=1e-7, atol=1e-10)


def test_harmonic_estimators_have_fourth_order_convergence():
    # Integrate quadratic observables exactly at finite P: the P columns of a scaled
    # Cholesky factor have the oscillator's exact bead covariance as their second moment.
    temperature, k = 240., 2.
    at = Atoms("H", positions=[[0, 0, 0]])
    mass = at.get_masses()[0]
    beta = 1 / (units.kB * temperature)
    omega = np.sqrt(k / mass)
    quantum = 3 * units.hbar * omega / (4 * np.tanh(beta * units.hbar * omega / 2))
    errors = []
    for beads in (8, 16, 32):
        omega_p = beads / (beta * units.hbar)
        differences = np.eye(beads) - np.roll(np.eye(beads), 1, axis=0)
        stiffness = np.resize([2*k/3, 4*k/3 + 2*k*k/(9*mass*omega_p**2)], beads)
        h = mass * omega_p**2 * differences.T @ differences + np.diag(stiffness)
        covariance = beads / beta * np.linalg.inv(h)
        paths = np.linalg.cholesky(beads * covariance).T
        q = [np.broadcast_to(column[:, None, None], (beads, 1, 3)).copy() for column in paths]
        runs = pimd([at]*beads, HarmonicTrap(k), beads=beads, temperature=temperature, steps=0,
                    initial_beads=q, path_integral="suzuki-chin")
        values = np.array([np.mean([r.log[field][0] for r in runs])
                           for field in ("potential", "kinetic_op", "potential_td", "kinetic_cv", "kinetic_prim")])
        assert values[0] == pytest.approx(1.5 * k * covariance[0, 0])
        assert values[1] == pytest.approx(1.5 / beta + 1.5 * k * (covariance[0, 0] - covariance[0].mean()))
        assert values[2] == pytest.approx(values[3], rel=1e-10)  # virial theorem for a harmonic trap
        assert values[3] == pytest.approx(values[4], rel=1e-10)
        errors.append(np.abs(values - quantum))
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 16.0, rtol=0.13)


def test_restart_and_trajectory(tmp_path):
    at = Atoms("HHe", positions=[[0, 0, 0], [0.9, -0.2, 0.2]])
    opts = dict(beads=4, temperature=300., timestep=0.15, path_integral="suzuki-chin",
                trajectory_interval=1, kinetic_cv_tensors=True, fd_epsilon=8e-4, log_interval=1)
    model = HarmonicTrap(1.2)
    direct = pimd(at, model, steps=8, **opts)
    assert model.batch_atoms == [8] * (2 * 9)  # each joint +/- probe spans 2 half rings
    path = tmp_path / "sc"
    pimd(at, HarmonicTrap(1.2), steps=4, checkpoint_dir=path, max_atoms=2, **opts)
    resumed = pimd(at, HarmonicTrap(1.2), steps=8, checkpoint_dir=path, max_atoms=2, **opts)
    np.testing.assert_array_equal(resumed.beads, direct.beads)
    for field in direct.log.dtype.names:
        np.testing.assert_array_equal(resumed.log[field], direct.log[field])
    np.testing.assert_allclose(direct.kinetic_cv_atoms.sum(1), direct.log["kinetic_cv"])
    np.testing.assert_allclose(direct.kinetic_cv_tensors.trace(axis1=2, axis2=3), direct.kinetic_cv_atoms)
    assert resumed.energy == resumed.log["potential"][-1]
    assert np.isnan(resumed.log["ti_correction"]).all()
    with pytest.raises(ValueError, match="fd_epsilon"):
        pimd(at, HarmonicTrap(1.2), steps=8, checkpoint_dir=path, **dict(opts, fd_epsilon=0.01))


def test_input_checks():
    at = Atoms("H", positions=[[0, 0, 0]])
    for options, match in [({"beads": 3, "path_integral": "suzuki-chin"}, "even"),
                           ({"beads": 2, "path_integral": "suzuki-chin", "fd_epsilon": 0.}, "fd_epsilon"),
                           ({"beads": 2, "fd_epsilon": 0.1}, "fd_epsilon"),
                           ({"beads": 2, "path_integral": "suzuki-chin", "log_stress": True}, "stress")]:
        with pytest.raises(ValueError, match=match):
            pimd(at, HarmonicTrap(1.0), steps=0, **options)


def test_harmonic_i_pi_sc(tmp_path):
    """Two independent short trajectories with 24 identical 3D oscillators give nearly 72 replicates per frame."""
    import os
    import subprocess
    from pathlib import Path

    from ase.units import Bohr, Hartree
    from turbomace.pimd import PILE, mean_and_error

    exe = os.environ.get("TM_IPI")
    if not exe or not Path(exe).is_file():
        pytest.skip("set TM_IPI to the i-PI executable")
    n, k, temperature, steps = 24, 2.0, 240.0, 800
    at = Atoms("H" * n, positions=np.arange(n)[:, None] * np.full((1, 3), 0.003))
    (tmp_path / "init.xyz").write_text(
        f"{n}\n# CELL(abcABC): 50 50 50 90 90 90 positions{{angstrom}} cell{{angstrom}}\n"
        + "".join(f"H {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in at.positions))
    xml = f"""<simulation verbosity="low">
      <output prefix="sim"><properties stride="4" filename="out">
        [step, potential_opsc{{electronvolt}}, kinetic_tdsc{{electronvolt}}, potential_tdsc{{electronvolt}},
         kinetic_prsc{{electronvolt}}]</properties></output>
      <total_steps>{steps}</total_steps><prng><seed>1234</seed></prng>
      <ffdirect name="trap"><pes>harmonic</pes><parameters>{{ k1: {k * Bohr**2 / Hartree} }}</parameters></ffdirect>
      <system><initialize nbeads="4"><file mode="xyz" units="angstrom">init.xyz</file>
        <velocities mode="thermal" units="kelvin">{temperature}</velocities></initialize>
        <forces><force forcefield="trap"/></forces><ensemble><temperature units="kelvin">{temperature}</temperature>
        </ensemble><motion mode="dynamics"><fixcom>False</fixcom>
        <dynamics mode="sc"><timestep units="femtosecond">0.3</timestep><thermostat mode="pile_l">
        <tau units="femtosecond">10</tau></thermostat></dynamics></motion></system></simulation>"""
    (tmp_path / "input.xml").write_text(xml)
    subprocess.run([str(Path(exe).resolve()), "input.xml"], cwd=tmp_path, check=True, capture_output=True, timeout=60)
    ipi = np.loadtxt(tmp_path / "sim.out")[50:, 1:]
    run = pimd(at, HarmonicTrap(k), beads=4, temperature=temperature, timestep=0.3, steps=steps,
               thermostat=PILE(tau=10.0), log_interval=4, seed=9, path_integral="suzuki-chin")
    for j, field in enumerate(("potential", "kinetic_cv", "potential_td", "kinetic_prim")):
        v, se, _ = mean_and_error(run.log[field][50:])
        ref, err, _ = mean_and_error(ipi[:, j])
        assert abs(v - ref) < 4 * np.hypot(se, err), (field, v, se, ref, err)


def action_gradient(model, state, h):
    """Negative Cartesian derivative of 4V/3 + sum(F²/m)/(9 omega_P²) for every odd bead."""
    evaluator = BeadForces(model, state, skin=0.5)
    q = state.q.clone()
    coefficient = (units.hbar / (3 * state.P * state.kt()[0])) ** 2
    result = torch.empty_like(q[1::2])

    def action():
        energy, forces, _ = evaluator(state)
        correction = (forces[1::2].square().sum(-1) / state.masses).sum(-1)
        return 4 / 3 * energy[1::2, 0] + coefficient * correction

    # Odd beads are independent physical structures. Offset one Cartesian
    # coordinate on all of them together and keep their separate action values.
    evaluator.rebuild(state, wrap=False)
    for i in range(state.A):
        for axis in range(3):
            base = q[1::2, i, axis]
            state.q[1::2, i, axis] = base - h
            minus = action()
            state.q[1::2, i, axis] = base + h
            plus = action()
            result[:, i, axis] = (minus - plus) / (2 * h)
            state.q[1::2, i, axis] = base
    return result


def test_displacement_scan_cartesian_reference():
    atoms = Atoms("HHe", positions=[[.12, -.02, .03], [-.3, .4, .13]])
    state = state_from([atoms], 4, 280.)
    state.q[3] *= 1.1
    before = state.q.clone()
    k = 1.3
    actual = action_gradient(HarmonicTrap(k), state, 1e-4)
    c = (units.hbar / (3 * state.P * state.kt()[0])) ** 2
    exact = -(4 * k / 3 + 2 * c * k ** 2 / state.masses[:, None]) * before[1::2]
    torch.testing.assert_close(actual, exact, atol=2e-11, rtol=0)
    torch.testing.assert_close(state.q, before, atol=0, rtol=0)
