import numpy as np
from support.relax_helpers import LJModel, thermal_argon
from turbomace.cv import Distance
from turbomace.md import MD, NVE, Metadynamics


def run(bias, steps=8, first=0, atoms=None):
    if atoms is None:
        atoms = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    return MD(
        LJModel(), ensemble=NVE(), timestep=1.0, log_interval=1, noise="hash"
    ).run(atoms, steps=steps, bias=bias, first_step=first)


def test_hills(tmp_path):
    def create():
        return Metadynamics(
            Distance(0, 1),
            0.2,
            0.01,
            300.0,
            5.0,
            2,
            capacity=8,
            hills=tmp_path / "HILLS",
            grid=np.linspace(2, 6, 21),
        )

    bias = create()
    out = run(bias)
    hills = np.loadtxt(tmp_path / "HILLS")
    np.testing.assert_array_equal(hills[:, 0], [2, 4, 6, 8])
    np.testing.assert_allclose(
        hills[:, 3], 0.0125 * np.exp(-out.log["bias"][2::2] / (4 * bias.kt))
    )
    np.testing.assert_allclose(
        out.log["bias"][3],
        0.01
        * (np.exp(-0.5 * ((out.log["cv"][3] - hills[0, 1]) / 0.2) ** 2) - np.exp(-6.25))
        / (1 - np.exp(-6.25)),
    )
    part = run(bias, 4)
    again = create()
    again.load_state_dict(bias.state_dict())
    run(again, 4, 4, part.atoms)
    np.testing.assert_allclose(np.loadtxt(tmp_path / "HILLS"), hills, atol=1e-12)


import pytest
from turbomace.md import OPES


@pytest.mark.parametrize("explore", [False, True])
@pytest.mark.parametrize("compression,adaptive", [(0.0, 0), (2.0, 2)])
def test_opes(tmp_path, explore, compression, adaptive):
    bias = OPES(
        Distance(0, 1),
        0.2,
        300.0,
        5.0,
        0.3,
        2,
        capacity=8,
        kernels=tmp_path / "KERNELS",
        explore=explore,
        compression=compression,
        adaptive=adaptive,
        minimum=0.1,
    )
    out = run(bias)
    records = np.loadtxt(tmp_path / "KERNELS")
    np.testing.assert_allclose(out.log["bias"][:3], -0.3)
    np.testing.assert_allclose(records[:, 4], out.log["bias"][2::2] / bias.kt)
    assert out.log["opes.nker"][-1] == (1 if compression else 4)
    assert np.isfinite(out.log["bias"]).all()
    part = run(bias, 4)
    run(bias, 4, 4, part.atoms)
    np.testing.assert_allclose(np.loadtxt(tmp_path / "KERNELS"), records, atol=1e-10)


def test_high_barrier_incremental_pairs():
    from ase.units import kB

    bias = OPES(Distance(0, 1), 0.1, 300.0, 5.0, 50 * kB * 300.0, 1, capacity=12)
    run(bias)
    _, state, records = bias.rows[0]
    _, x, width, amp, logw = records[:, :5].T
    half = 0.5 * ((x[:, None] - x) / width) ** 2
    pairs = (np.maximum(np.exp(-half) - np.exp(-bias.cut), 0) * amp).sum()
    np.testing.assert_allclose(state["pair_sum"], pairs, rtol=1e-13, atol=0)
    np.testing.assert_allclose(
        state["opes.zed"], pairs / (np.exp(-50) + np.exp(logw).sum()) / len(x)
    )
