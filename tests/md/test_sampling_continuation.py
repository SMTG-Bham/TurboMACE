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


def _segment(bias, *, atoms=None, start=0, timestep=1.0):
    if atoms is None:
        atoms = thermal_argon((2, 2, 2), 40.0, 7, 5.26)
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=timestep, skin=0.0)
    return md.run(atoms, temperature=40.0, steps=8, first_step=start, bias=bias)


def _hills():
    return Metadynamics(Distance(0, 1), 0.2, 0.01, 40.0, 5.0, 2, capacity=16)


@pytest.mark.parametrize("kind", ["metad", "grid", "opes", "expanded"])
def test_damaged_restart(kind):
    if kind == "expanded":
        bias = OPESExpanded(MultiThermal(40.0, [38.0, 42.0]), 2, 3)
    elif kind == "grid":
        bias = GridMetadynamics(
            Distance(0, 1), 0.2, 0.01, 40.0, 5.0, 2, axes=[np.linspace(2, 6, 201)]
        )
    elif kind == "opes":
        bias = OPES(Distance(0, 1), 0.2, 40.0, 5.0, 0.03, 2, compression=1.0)
    else:
        bias = _hills()
    atoms = _segment(bias).atoms
    state, records = bias.rows[0][1:3]
    if kind == "expanded":
        state["df"][:] += 0.01
    else:
        # Change only the final amplitude, invisible in the saved pre-deposition kick.
        records[-1, -2] *= 2
    with pytest.raises(RuntimeError, match="bias energy differs at step 8"):
        _segment(bias, atoms=atoms, start=8)


def test_missing_deposit_wrong_input_and_legacy_state():
    bias = _hills()
    atoms = _segment(bias).atoms
    saved = bias.state_dict()
    step, row, records = bias.rows[0]
    bias.rows[0] = step, row, records[:-1]
    with pytest.raises(ValueError, match="history count"):
        _segment(bias, atoms=atoms, start=8)
    bias.load_state_dict(saved)
    with pytest.raises(ValueError, match="same timestep"):
        _segment(bias, atoms=atoms, start=8, timestep=0.5)
    moved = atoms.copy()
    moved.positions[0, 1] += 0.3
    with pytest.raises(RuntimeError, match="bias energy differs at step 8"):
        _segment(bias, atoms=moved, start=8)
    bias.load_state_dict(saved)
    del bias.rows[0][1]["_dt"], bias.rows[0][1]["_after"]
    assert not _segment(bias, atoms=atoms, start=8).failed


def test_repeated_deposit_reports_offending_step(monkeypatch):
    from turbomace.md.sampling import Hills

    commit = Hills.commit

    def twice(self):
        commit(self)
        if self.pending[1] == 4:
            commit(self)

    monkeypatch.setattr(Hills, "commit", twice)
    with pytest.raises(RuntimeError, match="repeated bias deposition at step 4"):
        _segment(_hills())
