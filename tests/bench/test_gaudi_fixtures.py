"""Portable Gaudi fixture generation runs on a CPU-only checkout (#1230)."""
import json
import sys

import numpy as np
import pytest

from bench import gaudi_fixtures as fixtures
from support.helpers import make_model
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def alloy_program(tmp_path_factory):
    path = tmp_path_factory.mktemp("exports") / "alloy.tmace"
    export_model(make_model(zs=(13, 28, 29))).save(str(path))
    return path


def _generate(monkeypatch, source, dest, *extra):
    monkeypatch.setattr(sys, "argv", ["gaudi-fixtures", "--program", str(source), "--out", str(dest),
                                      "--sizes", "32,33", "--ops-atoms", "4", *extra])
    return fixtures.main()


def test_default_fixtures_are_self_contained(tmp_path, monkeypatch, alloy_program):
    assert _generate(monkeypatch, alloy_program, tmp_path) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [c["name"] for c in manifest["cases"]] == ["residual_ops", "mp0_ops_4", "mp0_32"]
    assert set(manifest["programs"]) == {"mp0_medium.tmace", "residual.tmace"}
    assert (tmp_path / "mp0_medium.tmace").read_bytes() == alloy_program.read_bytes()
    for name, program in manifest["programs"].items():
        assert program["sha256"] == fixtures.sha256(tmp_path / name)
    for case in manifest["cases"]:
        assert case["program"] in manifest["programs"]
        path = tmp_path / case["file"]
        assert case["sha256"] == fixtures.sha256(path)
        n, b = case["atoms"], case["systems"]
        with np.load(path, allow_pickle=False) as z:
            assert len(z["sender"]) == len(z["receiver"]) == case["edges"]
            assert z["positions"].shape == (n, 3) and z["cells"].shape == (b, 3, 3)
            assert case["references"] == ["cpu_fp32_spline", "cpu_fp64_exact", "cpu_fp64_spline"]
            for mode in case["references"]:
                for name, shape in (("energy", (b,)), ("forces", (n, 3)), ("stress", (b, 3, 3)), ("node_energy", (n,))):
                    ref = z[f"ref/{mode}/{name}"]
                    assert ref.shape == shape and np.isfinite(ref).all()
            if case["per_op"]:
                np.testing.assert_allclose(z["val/E"], z["ref/cpu_fp64_exact/energy"], rtol=0, atol=1.e-9)
                grad = z["grad/vec"]
                assert grad.shape == (case["edges"], 3)
                forces = np.zeros((n, 3))
                np.add.at(forces, z["sender"], grad)
                np.add.at(forces, z["receiver"], -grad)
                np.testing.assert_allclose(forces, z["ref/cpu_fp64_exact/forces"], rtol=0, atol=1.e-9)
                for i, cell in enumerate(z["cells"]):
                    # These models report virial / volume even for the molecule in a box.
                    if abs(np.linalg.det(cell)) > 1.e-10:
                        mask = z["system"][z["sender"]] == i
                        strain = z["val/vec"][mask].T @ grad[mask]
                        stress = .5 * (strain + strain.T) / abs(np.linalg.det(cell))
                        np.testing.assert_allclose(stress, z["ref/cpu_fp64_exact/stress"][i], rtol=0, atol=1.e-9)
            else:
                assert "val/E" not in z
    fixtures.verify(tmp_path)
    # Reuse the model in place without adding a residual entry to the new manifest.
    assert _generate(monkeypatch, tmp_path / "mp0_medium.tmace", tmp_path, "--no-residual") == 0
    assert list(json.loads((tmp_path / "manifest.json").read_text())["programs"]) == ["mp0_medium.tmace"]


def test_wrong_program_is_not_silently_reused(tmp_path, monkeypatch, alloy_program):
    target = tmp_path / "mp0_medium.tmace"
    target.write_bytes(b"other program")
    with pytest.raises(SystemExit) as err:
        _generate(monkeypatch, alloy_program, tmp_path)
    assert err.value.code == 2 and target.read_bytes() == b"other program"
    assert not (tmp_path / "manifest.json").exists()


def test_input_named_like_the_residual_is_preserved(tmp_path, monkeypatch, alloy_program):
    target = tmp_path / "residual.tmace"
    target.write_bytes(alloy_program.read_bytes())
    with pytest.raises(SystemExit) as err:
        _generate(monkeypatch, target, tmp_path)
    assert err.value.code == 2 and target.read_bytes() == alloy_program.read_bytes()


@pytest.mark.parametrize("damage", ["program", "case", "missing digest", "case list", "label", "duplicate", None])
def test_transfer_hashes_before_loading_a_card(tmp_path, monkeypatch, damage, capsys):
    p, c = tmp_path / "mp0_medium.tmace", tmp_path / "mp0_ops_4.npz"
    p.write_bytes(b"trained program")
    c.write_bytes(b"case")
    case = dict(name="mp0_ops_4", file=c.name, sha256=fixtures.sha256(c), program=p.name)
    manifest = dict(programs={p.name: dict(sha256=fixtures.sha256(p))}, cases=[case])
    if damage == "program":
        p.write_bytes(b"other program")
    elif damage == "case":
        c.write_bytes(b"incomplete")
    elif damage == "missing digest":
        del case["sha256"]
    elif damage == "case list":
        manifest["cases"].clear()
    elif damage == "label":
        case["program"] = "residual.tmace"
    elif damage == "duplicate":
        manifest["cases"].append(case)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["gaudi-fixtures", "--out", str(tmp_path), "--verify"])
    if damage is None:
        assert fixtures.main() == 0 and "mp0_ops_4" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as exc:
            fixtures.main()
        assert exc.value.code == 2 and "invalid Gaudi fixtures" in capsys.readouterr().err
    assert not (tmp_path / "residual.tmace").exists()
