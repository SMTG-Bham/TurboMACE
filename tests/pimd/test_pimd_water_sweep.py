"""Prepared periodic water and recovery of the Eco/PIGLET/Suzuki-Chin sweep."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import find_mic
from ase.io import write

from support.pimd_helpers import HarmonicTrap


def water():
    cell = [[7, 0, 0], [2.5, 6, 0], [0.3, 0.1, 7.0]]
    return Atoms("O2H4", positions=[[.3, 1.0, 1], [2.7, 1.2, 1], [6.45, 1.0, 1], [.4, 1.9, 1],
                                    [3.65, 1.2, 1], [2.65, .25, 1]], cell=cell, pbc=True)


def test_prepared_water_triclinic_rdf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    from _common import prepared_water, water_rdf, water_rdf_radius

    box = prepared_water(water())
    assert list(box.numbers) == [8, 1, 1, 8, 1, 1]
    positions = box.positions + np.arange(6)[:, None] * np.asarray(box.cell)[1]
    edges = np.linspace(0, water_rdf_radius(box.cell), 21)
    o, h = np.where(box.numbers == 8)[0], np.where(box.numbers == 1)[0]
    displacements = [positions[i] - positions[j] for i in o for j in h if i // 3 != j // 3]
    _, distances = find_mic(displacements, box.cell)
    shells = 4 * np.pi * np.diff(edges ** 3) / 3
    expected = np.histogram(distances, edges)[0] * box.get_volume() / (len(distances) * shells)
    np.testing.assert_allclose(water_rdf(positions[None], o, h, box.cell.array, edges), expected)
    with pytest.raises(ValueError, match="radius"):
        water_rdf(positions[None], o, h, box.cell.array, 2 * edges)


def test_resume_sweep_after_partial_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/pimd"))
    import eco_water

    path = tmp_path / "water.traj"
    write(path, water())
    common = ["eco_water", "--synthetic", "--structure", str(path), "--walkers", "1", "--steps", "8",
              "--beads", "4", "--reference", "4", "8", "--suzuki-chin", "--checkpoint-interval", "2"]
    report = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(report)])
    monkeypatch.setattr(eco_water, "load_model", lambda args: HarmonicTrap(0.2))
    original = eco_water.pimd

    def interrupt(*args, **kwargs):
        if kwargs["path_integral"] == "suzuki-chin":
            original(*args, **dict(kwargs, steps=4))
            raise RuntimeError("interrupted case")
        return original(*args, **kwargs)

    monkeypatch.setattr(eco_water, "pimd", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        eco_water.main()
    partial = json.loads(report.read_text())
    assert [r["scheme"] for r in partial["runs"]] == ["trotter", "eco"]
    assert partial["reference"]["beads"] == 8 and partial["reference_check"]["beads"] == 4
    monkeypatch.setattr(eco_water, "pimd", original)
    eco_water.main()
    resumed = json.loads(report.read_text())
    assert resumed["runs"][:2] == partial["runs"]
    sc = resumed["runs"][2]
    assert sc["resumed_trajectory"] and sc["wall_s"] is None

    full = tmp_path / "full.json"
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(full)])
    eco_water.main()
    direct = json.loads(full.read_text())["runs"][2]
    for field in ("seed", "potential", "kinetic_cv", "rgyr_H", "rgyr_O", "rdf"):
        assert sc[field] == direct[field]

    monkeypatch.setattr(sys, "argv", [*common, "--out", str(report), "--temperature", "280"])
    with pytest.raises(SystemExit):
        eco_water.main()
    assert json.loads(report.read_text()) == resumed
