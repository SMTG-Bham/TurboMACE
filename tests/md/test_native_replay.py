"""A finished native sampling run, replayed through ``plumed driver --noatoms`` from its COLVAR alone (#735).

The run's HILLS or KERNELS and its logged bias fields must be what PLUMED's own METAD or OPES builds from the CVs the
run logged: through a restart, and failing for a history with a deposition lost or repeated. Needs ``PLUMED_KERNEL``
(PLUMED 2.10 with OPES; ``build_tools/install_plumed.sh`` with ``PLUMED_OPES=1``)."""

import os

import numpy as np
import pytest

from support.native_replay import assert_native_replays, plumed_action
from support.relax_helpers import LJModel, thermal_argon
from turbomace.cv import Distance
from turbomace.md import MD, NVE, OPES, Metadynamics

pytestmark = pytest.mark.skipif(not os.getenv("PLUMED_KERNEL"), reason="requires PLUMED_KERNEL")

STEPS, DT = 60, 1.0


def _run(bias, steps=STEPS, first=0, atoms=None):
    if atoms is None:
        atoms = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    return MD(LJModel(), ensemble=NVE(), timestep=DT, log_interval=1, noise="hash").run(
        atoms, steps=steps, bias=bias, first_step=first)


def _metad(tmp_path, colvar="COLVAR"):
    return Metadynamics(Distance(0, 1), 0.05, 0.004, 300.0, 5.0, 3, capacity=64, hills=tmp_path / "HILLS",
                        colvar=tmp_path / colvar)


def _opes(tmp_path, explore, compression, adaptive, colvar="COLVAR"):
    return OPES(Distance(0, 1), 0.05, 300.0, 5.0, 0.05, 3, explore=explore, compression=compression,
                adaptive=adaptive, minimum=0.01, capacity=64, kernels=tmp_path / "KERNELS",
                colvar=tmp_path / colvar)


def _skip_without_opes(exc):
    if 'module "opes"' in str(exc) or "OPES_METAD" in str(exc) and "not known" in str(exc):
        pytest.skip("PLUMED built without OPES")
    raise exc


def test_native_metad_run_replays(tmp_path):
    bias = _metad(tmp_path)
    out = _run(bias)
    assert not out.failed
    r = assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / "HILLS", DT, tmp_path / "replay")
    assert len(r["run"]) == STEPS // 3 and np.ptp(r["trace_run"][:, 0]) > 0  # every pace, and the bias moved


@pytest.mark.parametrize("explore", [False, True], ids=["opes", "explore"])
@pytest.mark.parametrize("compression,adaptive", [(0.0, 0), (1.0, 6)], ids=["plain", "compressed-adaptive"])
def test_native_opes_run_replays(tmp_path, explore, compression, adaptive):
    bias = _opes(tmp_path, explore, compression, adaptive)
    assert not _run(bias).failed
    try:
        r = assert_native_replays(bias, tmp_path / "COLVAR", tmp_path / "KERNELS", DT, tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)
    assert len(r["run"]) == len(range(max(3, adaptive), STEPS + 1, 3))  # adaptive widths: none before the stride


@pytest.mark.parametrize("kind", ["metad", "opes"])
def test_restarted_run_replays_as_one(tmp_path, kind):
    """A run continued from its bias's state: the two COLVAR files replay as one uninterrupted run, and the HILLS or
    KERNELS the continuation wrote hold every deposition."""
    make = (lambda c: _metad(tmp_path, c)) if kind == "metad" else (lambda c: _opes(tmp_path, False, 1.0, 6, c))
    first = make("COLVAR.0")
    part = _run(first, STEPS // 2)
    again = make("COLVAR.1")
    again.load_state_dict(first.state_dict())
    _run(again, STEPS - STEPS // 2, STEPS // 2, part.atoms)
    history = tmp_path / ("HILLS" if kind == "metad" else "KERNELS")
    try:
        r = assert_native_replays(again, [tmp_path / "COLVAR.0", tmp_path / "COLVAR.1"], history, DT,
                                  tmp_path / "replay")
    except RuntimeError as exc:
        _skip_without_opes(exc)
    assert len(r["run"]) == len(range(3 if kind == "metad" else 6, STEPS + 1, 3))


@pytest.mark.parametrize("damage", ["lost", "repeated", "late"])
def test_damaged_history_fails_the_replay(tmp_path, damage):
    """Mutation check: a deposition lost (as at a restart that dropped one), repeated (as at an undone chunk
    deposited again) or moved to another step is caught."""
    bias = _metad(tmp_path)
    _run(bias)
    path = tmp_path / "HILLS"
    lines = path.read_text().splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = [line for line in lines if not line.startswith("#")]
    k = len(rows) // 2
    if damage == "lost":
        rows = rows[:k] + rows[k + 1:]
    elif damage == "repeated":
        rows = rows[:k + 1] + rows[k:]
    else:
        fields = rows[k].split()
        fields[0] = repr(float(fields[0]) + DT)
        rows[k] = " ".join(fields)
    path.write_text("\n".join(header + rows) + "\n")
    with pytest.raises(AssertionError):
        assert_native_replays(bias, tmp_path / "COLVAR", path, DT, tmp_path / "replay")


def test_an_incomplete_or_misordered_colvar_set_is_refused(tmp_path):
    """The replay starts from an empty history: a continued run's COLVAR files must all be given, in order."""
    bias = _metad(tmp_path, "COLVAR.0")
    part = _run(bias, STEPS // 2)
    again = _metad(tmp_path, "COLVAR.1")
    again.load_state_dict(bias.state_dict())
    _run(again, STEPS - STEPS // 2, STEPS // 2, part.atoms)
    files = [tmp_path / "COLVAR.0", tmp_path / "COLVAR.1"]
    with pytest.raises(ValueError, match="step 0"):
        assert_native_replays(again, files[1:], tmp_path / "HILLS", DT, tmp_path / "replay")
    with pytest.raises(ValueError, match="in order"):
        assert_native_replays(again, files[::-1], tmp_path / "HILLS", DT, tmp_path / "replay")
    with pytest.raises(AssertionError, match="deposited"):  # the first part alone: fewer depositions than the HILLS
        assert_native_replays(again, files[:1], tmp_path / "HILLS", DT, tmp_path / "replay")


def test_plumed_actions_of_native_biases(tmp_path):
    """The written actions carry the biases' parameters (explore's input width, not its widened kernels)."""
    line, fields = plumed_action(_metad(tmp_path))
    assert line == "metad: METAD ARG=cv SIGMA=0.05 HEIGHT=0.004 PACE=3 BIASFACTOR=5.0" and fields == ["metad.bias"]
    line, fields = plumed_action(_opes(tmp_path, True, 1.0, 0))
    assert line.startswith("opes: OPES_METAD_EXPLORE ARG=cv PACE=3 BIASFACTOR=5.0 BARRIER=0.05 SIGMA=0.05 ")
    assert "COMPRESSION_THRESHOLD=1.0 SIGMA_MIN=0.01" in line and fields[-1] == "opes.nker"
    assert "ADAPTIVE_SIGMA_STRIDE=6" in plumed_action(_opes(tmp_path, False, 0.0, 6))[0]
