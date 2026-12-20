"""Continuation from ASE atoms preserves the exact endpoint kick."""

import numpy as np
import pytest

from support.relax_helpers import LJModel, thermal_argon
from turbomace.cv import Distance
from turbomace.md import (
    MD,
    NVT,
    OPES,
    GridMetadynamics,
    Langevin,
    Metadynamics,
    MultiThermal,
    OPESExpanded,
)


@pytest.mark.parametrize("method", ["metad", "grid", "opes", "explore", "expanded"])
@pytest.mark.parametrize("boundary", [8, 9])
def test_continuation(boundary, method):
    def make():
        if method == "expanded":
            return OPESExpanded(MultiThermal(40.0, [38.0, 40.0, 42.0]), 2, 3)
        if method in ("opes", "explore"):
            return OPES(
                Distance(0, 1),
                0.2,
                40.0,
                5.0,
                0.03,
                2,
                capacity=32,
                explore=method == "explore",
                compression=2.0,
                adaptive=2,
                minimum=0.02,
            )
        opts = {"axes": [np.linspace(2, 6, 201)]} if method == "grid" else {}
        cls = GridMetadynamics if method == "grid" else Metadynamics
        return cls(Distance(0, 1), 0.2, 0.01, 40.0, 5.0, 2, capacity=32, **opts)

    atoms = thermal_argon((2, 2, 2), 40.0, 7, 5.26)
    md = MD(
        LJModel(),
        ensemble=NVT(Langevin(0.02)),
        seed=21,
        timestep=2.0,
        noise="hash",
        skin=0.0,
        trajectory_interval=1,
        log_interval=1,
    )
    whole, part, resumed = make(), make(), make()
    expected = md.run(atoms, temperature=40.0, steps=28, bias=whole)
    before = md.run(atoms, temperature=40.0, steps=boundary, bias=part)
    resumed.load_state_dict(part.state_dict())
    actual = md.run(
        before.atoms,
        temperature=40.0,
        steps=28 - boundary,
        bias=resumed,
        first_step=boundary,
    )
    np.testing.assert_array_equal(expected.trajectory[boundary:], actual.trajectory)
    np.testing.assert_array_equal(
        expected.atoms.get_momenta(), actual.atoms.get_momenta()
    )
    if method == "expanded":
        np.testing.assert_array_equal(whole.rows[0][1]["df"], resumed.rows[0][1]["df"])
    np.testing.assert_array_equal(whole.rows[0][2], resumed.rows[0][2])
