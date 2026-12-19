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
