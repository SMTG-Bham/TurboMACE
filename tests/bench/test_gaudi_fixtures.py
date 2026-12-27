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


def _timing_input(tmp_path, n=4, omit=None):
    data = dict(numbers=np.ones(n, int), positions=np.zeros((n, 3)), system=np.zeros(n, int),
                cells=np.eye(3)[None], pbcs=np.ones((1, 3), bool))
    for name in ("cpu_fp64_exact", "cpu_fp64_spline", "cpu_fp32_spline"):
        if name != omit:
            for key, shape in [("energy", (1,)), ("forces", (n, 3)), ("stress", (1, 3, 3))]:
                data[f"ref/{name}/{key}"] = np.zeros(shape)
    np.savez(tmp_path / "case.npz", **data)
    return ["case", "--fixtures", str(tmp_path)]


@pytest.mark.parametrize("change", [None, "round", "forces", "stress", "energy", "shape", "nan"])
def test_step_errors_include_the_middle_call(tmp_path, monkeypatch, capsys, change):
    from bench.gaudi import ef_steps
    from turbomace import gaudi

    class ReusedBuffer:
        g, conv_list, count = {"E": 12, "E_real": 10}, [], 0
        force = np.zeros((4, 3))

        def compute(self, atoms):
            self.count += 1
            fault = change if self.count == 2 else None
            self.force.fill({"forces": .001, "round": 1.e-12, "nan": np.nan}.get(fault, 0.))
            return dict(energy=.001 if fault == "energy" else 0.,
                        forces=self.force[:1] if fault == "shape" else self.force,
                        stress=np.eye(3) * (.001 if fault == "stress" else 0.))

    monkeypatch.setattr(gaudi, "GaudiModel", lambda *a, **kw: ReusedBuffer())
    args = _timing_input(tmp_path)
    if change in {"shape", "nan"}:
        with pytest.raises(ValueError, match="forces"):
            ef_steps.main(args)
        return
    assert ef_steps.main(args) == int(change is not None)
    row = json.loads(capsys.readouterr().out)
    assert len(row["step_s"]) == 4 and row["identical"] == (change is None)
    assert row["parity"] == (change in (None, "round"))
    assert row["live_edges"] == 10 and row["atom_steps_per_s"] > 0
    if change in {"forces", "stress", "energy"}:
        assert max(row["cpu_fp64_exact"].values()) == (.00025 if change == "energy" else .001)


def test_exact_cpu_reference_required_up_to_twenty_thousand_atoms(tmp_path, monkeypatch, capsys):
    from bench.gaudi import ef_steps
    from turbomace import gaudi

    class Zero:
        g, conv_list = {"E": 1, "E_real": 1}, []

        def compute(self, atoms):
            return dict(energy=0., forces=np.zeros((len(atoms), 3)), stress=np.zeros((3, 3)))

    monkeypatch.setattr(gaudi, "GaudiModel", lambda *a, **kw: Zero())
    with pytest.raises(ValueError, match="cpu_fp64_exact"):
        ef_steps.main(_timing_input(tmp_path, 20000, "cpu_fp64_exact"))
    with pytest.raises(ValueError, match="cpu_fp32_spline"):
        ef_steps.main(_timing_input(tmp_path, 20001, "cpu_fp32_spline"))
    args = _timing_input(tmp_path, 20001, "cpu_fp64_exact")
    assert ef_steps.main([*args, "--steps", "1"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["atom_steps_per_s"] is None
    assert row["parity"] and row["identical"] is None and "cpu_fp64_exact" not in row
    with pytest.raises(SystemExit) as exc:
        ef_steps.main(["--steps", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize("change", [None, "warmup", "reused", "stress", "nan", "shape", "missing", "uncertain"])
def test_single_card_pair_compares_every_requested_output(tmp_path, monkeypatch, capsys, change):
    from bench.gaudi import ab
    from turbomace import gaudi

    # Deliberately share a scratch array. A second call must not erase a previous difference.
    scratch = np.zeros((4, 3))

    class Config:
        def __init__(self, path, candidate=False):
            self.candidate = candidate
            self.step = 0

        def compute(self, atoms, stress):
            self.step += 1
            scratch.fill(0.)
            out = dict(energy=0., forces=scratch)
            if stress:
                out["stress"] = np.eye(3)
            if self.candidate and self.step == (1 if change == "warmup" else 2):
                if change in ("warmup", "reused"):
                    out["forces"][0, 1] = .001
                elif change == "stress":
                    out["stress"][0, 0] += .001
                elif change == "nan":
                    out["energy"] = np.nan
                elif change == "shape":
                    out["forces"] = out["forces"][:1]
                elif change == "missing":
                    del out["forces"]
            return out

    monkeypatch.setattr(gaudi, "GaudiModel", Config)
    monkeypatch.setattr(ab, "ratio_interval", lambda a, b: (1., .99, 1.04 if change == "uncertain" else 1.01))
    args = [*_timing_input(tmp_path), "--warmup", "1", "--calls", "3", "--b", '{"candidate": true}']
    if change == "stress":
        args.append("--stress")
    if change in ("nan", "shape", "missing"):
        with pytest.raises(ValueError, match="finite"):
            ab.main(args)
    else:
        assert ab.main(args) == int(change is not None)
        row = json.loads(capsys.readouterr().out)
        assert row["parity"] == (change in (None, "uncertain"))
        assert (row["verdict"] == "inconclusive") == (change == "uncertain")
        assert len(row["a_seconds"]) == len(row["b_seconds"]) == 3
        assert row["force_diff"] == (.001 if change in ("warmup", "reused") else 0.)
        if change == "stress":
            assert row["stress_diff"] == pytest.approx(.001)
        else:
            assert row["stress_diff"] is None


@pytest.mark.parametrize("option", ["--b-slowdown", "--rattle", "--threshold"])
def test_nonfinite_perturbations_cannot_start_a_timing_loop(option, capsys):
    from bench.gaudi import ab

    with pytest.raises(SystemExit) as exc:
        ab.main([option, "inf"])
    assert exc.value.code == 2 and "finite nonnegative" in capsys.readouterr().err
