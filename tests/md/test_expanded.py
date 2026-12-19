import numpy as np
import pytest
from ase.units import GPa, kB
from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import (
    MD,
    NPT,
    NVT,
    Bussi,
    CRescale,
    MultiThermal,
    MultiThermalMultiBaric,
    OPESExpanded,
)


def run(spec, steps, first=0, atoms=None):
    if atoms is None:
        atoms = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    bath = Bussi(tau=100.0)
    ens = NPT(bath, CRescale(pressure=0.0)) if spec.expansion.baric else NVT(bath)
    return MD(LJModel(), ensemble=ens, timestep=1.0, log_interval=1, noise="hash").run(
        atoms, steps=steps, bias=spec, first_step=first, temperature=40.0
    )


@pytest.mark.parametrize("baric", [False, True])
@pytest.mark.parametrize("obs", [1, 3])
def test_replay_restart(tmp_path, baric, obs):
    e = (
        MultiThermalMultiBaric(40.0, 0.0, [38.0, 42.0], [-0.001, 0.001])
        if baric
        else MultiThermal(40.0, temperature_range=(35.0, 45.0))
    )

    def make():
        return OPESExpanded(
            e, 2, obs, colvar=tmp_path / "COLVAR", deltafs=tmp_path / "DELTAFS"
        )

    spec = make()
    out = run(spec, 12)
    log = out.log
    data = np.loadtxt(tmp_path / "DELTAFS")
    t, p = spec.rows[0][3].T
    x = np.outer(log["U"], 1 / (kB * t) - 1 / spec.kt)
    if baric:
        x += np.outer(log["Vol"], p * GPa / (kB * t))
    end = spec.end
    np.testing.assert_array_equal(log["bias"][: end + 1], 0.0)
    raw = np.exp(-x[2 : end + 1 : 2] if end else -x[:1]).mean(0)
    total = 1.0
    rows = [[end, 0.0, *(-spec.kt * np.log(raw))]]
    for step in range(end + 1, 13):
        v = -spec.kt * np.log((np.exp(-x[step]) * total / raw).mean())
        np.testing.assert_allclose(log["bias"][step], v, atol=1e-12)
        if step % 2 == 0:
            w = np.exp(v / spec.kt)
            total += w
            raw += w * np.exp(-x[step])
            rows.append(
                [
                    step,
                    spec.kt * np.log(total / (len(rows) + 1)),
                    *(-spec.kt * np.log(raw / total)),
                ]
            )
    np.testing.assert_allclose(data, rows, atol=1e-12)
    args = (40.0, 0.0) if baric else (40.0,)
    np.testing.assert_allclose(
        spec.weights(tmp_path / "COLVAR", *args), spec.weights(log, *args)
    )
    for split in (4, 8):
        part = run(spec, split)
        again = make()
        again.load_state_dict(spec.state_dict())
        run(again, 12 - split, split, part.atoms)
        np.testing.assert_allclose(np.loadtxt(tmp_path / "DELTAFS"), data, atol=1e-11)


def test_harmonic_partition_and_reweight():
    from types import SimpleNamespace

    import torch

    # Eight independent quadratic coordinates have gamma-distributed energy.
    rng = np.random.default_rng(733)
    ts = np.array([270.0, 300.0, 330.0])
    spec = OPESExpanded(MultiThermal(300.0, ts), 1, 100000)
    spec.start(1, 0, 100000, 1.0)
    batch = SimpleNamespace(
        pos=torch.zeros(1, dtype=torch.float64), S=1, items=[SimpleNamespace(index=0)]
    )
    state = spec.init_state(batch)
    batch.comp_state = [state]
    bound = spec.bind(batch)
    samples = rng.gamma(4.0, spec.kt, 100000)
    bound.obs[0, :, 0] = torch.from_numpy(samples)
    bound.initialize(batch)
    expected = -4 * spec.kt * np.log(ts / 300.0)
    np.testing.assert_allclose(state["df"][0], expected, atol=1e-4)

    u = rng.gamma(4.0, kB * rng.choice(ts, 100000))
    logits = expected / spec.kt - np.outer(u, 1 / (kB * ts) - 1 / spec.kt)
    log = {"U": u, "bias": -spec.kt * np.log(np.exp(logits).mean(1))}
    for t in ts:
        w = spec.weights(log, t)
        mean = w @ u
        stderr = np.linalg.norm(w * (u - mean))
        assert abs(mean - 4 * kB * t) < 4 * stderr


def test_multibaric_derivatives():
    from types import SimpleNamespace

    import torch

    spec = OPESExpanded(
        MultiThermalMultiBaric(300.0, 0.1, [250.0, 350.0], [-0.2, 0.3]), 3, 1
    )
    spec.start(1, 0, 3, 1.0)
    b = SimpleNamespace(
        pos=torch.zeros(1, dtype=torch.float64),
        S=1,
        items=[SimpleNamespace(index=0)],
        system=torch.zeros(1, dtype=torch.long),
        volume=torch.tensor([100.0], dtype=torch.float64),
    )
    state = spec.init_state(b)
    b.comp_state = [state]
    bound = spec.bind(b)
    f = b.pos.new_ones((1, 3))
    bound.apply(b, 0, b.pos.new_tensor([1.0]), f, None, initial=True)
    bound.initialize(b)
    strain = torch.eye(3, dtype=torch.float64)[None]
    b.volume.fill_(105.0)
    bound.apply(b, 1, b.pos.new_tensor([1.1]), f, strain)
    t, p = bound.grids[0].T

    def potential(u, vol):
        x = (1 / (kB * t) - 1 / spec.kt) * (u - 1.0) + GPa * (
            p / (kB * t) - 0.1 / spec.kt
        ) * (vol - 100.0)
        return u - spec.kt * np.log(np.exp(-x).mean())

    h = 1e-6
    du = (potential(1.1 + h, 105) - potential(1.1 - h, 105)) / (2 * h)
    dw = (potential(1.1 + h, 105 * (1 + h)) - potential(1.1 - h, 105 * (1 - h))) / (
        2 * h
    )
    np.testing.assert_allclose(f, du)
    np.testing.assert_allclose(strain[0], np.eye(3) * dw)


def test_thermal_energy_zero():
    """Adding an OFF23-sized constant to U must leave the forces and 300 K weights unchanged."""
    from types import SimpleNamespace

    import torch

    ts = np.array([290.0, 300.0, 310.0])
    spec = OPESExpanded(MultiThermal(300.0, ts), pace=20, observation_steps=50)
    spec.start(2, 0, 100000, 0.5)
    batch = SimpleNamespace(
        S=2,
        items=[SimpleNamespace(index=i) for i in range(2)],
        pos=torch.zeros((2, 3), dtype=torch.float64),
    )
    state = spec.init_state(batch)
    batch.comp_state = [state]
    bound = spec.bind(batch)
    rng = np.random.default_rng(733)
    offset = torch.tensor([0.0, -56201.0], dtype=torch.float64)
    bound.obs[:, :, 0] = offset[:, None] + torch.from_numpy(rng.normal(0, 0.4, 50))
    bound.initialize(batch)
    # Only deposition steps change the learned offsets. Compare the pre-update
    # forces and the bias for each one over the full 50 ps schedule.
    history = []
    for step, value in zip(range(1020, 100001, 20), rng.normal(0, 0.4, 4950)):
        u = offset + value
        bound.update(state, step, u, None)
        history.append(torch.stack([u, state["energy"], state["du"]]))
    u, bias, slope = torch.stack(history, dim=-1).numpy()
    np.testing.assert_array_equal(state["count"].numpy(), [4951, 4951])
    np.testing.assert_allclose(bias[0], bias[1], rtol=0, atol=1e-8)
    np.testing.assert_allclose(slope[0], slope[1], rtol=0, atol=1e-8)
    for target in ts:
        a, b = [spec.weights({"U": u[i], "bias": bias[i]}, target) for i in range(2)]
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=0)
