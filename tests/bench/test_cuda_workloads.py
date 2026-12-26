"""CPU-only contract checks for the single-GPU workload drivers."""
import numpy as np
import pytest

from bench.cuda_history import history
from bench.cuda_simulation import initial, workloads
from bench.cuda_workloads import Case, errors, fixture, frames, matrix, packed, selected


def test_manifest():
    counts = dict(scale=24, systems=48, motion=48, interfaces=53, models=22,
                  precision=6, public=15, smoke=13)
    for section, count in counts.items():
        assert len(set(matrix(section))) == len(matrix(section)) == count
    assert len(set(workloads())) == 35
    assert [c.system for c in history()] == list(dict.fromkeys(c.system for c in matrix("systems")))
    public = selected(["public", "public-large", "public-materials"])
    assert len({case for _, case in public}) == len(public) == 34
    assert len(selected(["public-materials"], ["Si", "sheet", "Cu", "slab", "cluster"])) == 7
    with pytest.raises(ValueError):
        selected(["scale"], ["Cu"])


def test_sizes_and_periodicity():
    for c in matrix("scale") + matrix("systems"):
        a = fixture(c)
        assert len(a) == c.n
        assert a.pbc.sum() == {"sheet": 2, "slab": 2, "cluster": 0}.get(c.system, 3)
        assert a.get_volume() > 0


def test_replay_bound_and_motion():
    a = fixture(Case("MgO", 64))
    original = a.positions.copy()
    xyz, cell = frames(a, "smooth")
    assert xyz.shape == (32, 64, 3)
    # Two atoms can each move relative to their initial positions.
    assert 0 < 2*np.linalg.norm(xyz - xyz[0], axis=-1).max() < .04
    np.testing.assert_array_equal(xyz, frames(a, "smooth")[0])
    np.testing.assert_array_equal(original, a.positions)
    assert (cell == cell[0]).all()
    assert (cell != frames(a, "strain")[1]).any()
    assert np.linalg.norm(frames(a, "jump")[0] - original, axis=-1).max() > .16


def test_comparison_normalises_virial_and_snapshots_outputs():
    c = Case("Si", 8)
    a = fixture(c)
    f = np.ones((8, 3))
    v = np.arange(1., 7.)
    efs = packed((16., f, v, None), c, a)
    ase = packed(dict(energy=16., forces=f, stress=-v[[0, 1, 2, 5, 4, 3]] / a.get_volume()), c, a)
    f[:] = 0.
    assert errors(efs, ase) == [0., 0., 0.]
    assert efs[0][0] == 2.
    assert efs[1].min() == 1.
    with pytest.raises(ValueError, match="missing forces"):
        packed(dict(energy=16.), c, a)
    with pytest.raises(ValueError, match="missing stress"):
        packed(dict(energy=16., forces=f), c, a)
    with pytest.raises(ValueError, match="shape"):
        errors(efs, ase[:2])
    with pytest.raises(ValueError, match="nonfinite"):
        errors((np.array([np.nan]),), (np.array([0.]),))


def test_simulation_uses_same_start():
    a, h, temp, dt = initial(Case("LiH", 512, api="nve"))
    b, h2, _, _ = initial(Case("LiH", 512, api="ase_nve"))
    assert (temp, dt) == (900, .25)
    assert h == h2
    np.testing.assert_array_equal(a[0].get_velocities(), b[0].get_velocities())
    np.testing.assert_allclose(a[0].get_momenta().sum(axis=0), 0., atol=1e-12)


def test_density_batch_changes_the_mean_without_changing_the_dense_cell():
    from turbomace.neighbors import build_graph

    cases = matrix("mixed-density")
    assert len(set(cases)) == 9
    dense = fixture(cases[1])
    for i, c in enumerate(cases[:5]):
        aa = [fixture(c, j) for j in range(c.batch)]
        g, *_ = build_graph(aa, 6.015, lambda z: np.zeros_like(z))
        counts = np.bincount(g.system[g.receiver]) / c.n
        np.testing.assert_array_equal(counts > 80, np.arange(4) < i)
        if i:
            np.testing.assert_array_equal(aa[0].positions, dense.positions)
        assert (counts.mean() <= 64) == (i <= 1)
        assert (counts.mean() <= 80) == (i <= 2)
        assert c.batch * c.n == 512
    assert fixture(cases[5]).get_distance(0, 1) == pytest.approx(1.3)
    assert [len(fixture(c)) for c in cases[6:]] == [512, 1000, 4096]


def test_mixed_density_driver_uses_each_system_and_all_calls(monkeypatch, capsys):
    import json
    import sys
    from types import SimpleNamespace

    import turbomace
    from bench import cuda_workloads

    calls = []

    def predict(graph, node_energy):
        assert node_energy
        out = dict(energy=np.zeros(4), node_energy=np.zeros(512), forces=np.zeros((512, 3)),
                   dE_dstrain=np.zeros((4, 3, 3)))
        if len(calls) == 1:  # first mixed call after the reference
            out["energy"][1] += 128
            out["node_energy"][255] -= 2
            out["forces"][256, 1] -= 3
            out["dE_dstrain"][:, 0, 0] += 4
        calls.append(graph)
        return out

    def to_device(g, repeated):
        assert repeated is False
        return g

    model = SimpleNamespace(compute_graph=predict, r_max=6., notices=[], spline_error=1.1e-7,
                            device_graph=to_device, species_of=lambda z: np.zeros_like(z))

    def load(path, device, precision, radial):
        assert (device, precision, radial) == ("cuda", "fp64", "exact")
        return model

    def load_mixed(path, revision, script, precision, radial):
        assert (precision, radial) == ("mixed", "spline")
        return model, {}

    monkeypatch.setattr(cuda_workloads, "load_model", load_mixed)
    monkeypatch.setattr(turbomace, "load", load)
    monkeypatch.setenv("TM_LIN_SMALL_N", "768")
    argv = ["bench.cuda_workloads", "--model", "m.tmace", "--revision", "test", "--systems", "Si-batch-1",
            "--section", "mixed-density"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        cuda_workloads.main()
    monkeypatch.setattr(sys, "argv", argv + ["--precision", "mixed"])
    cuda_workloads.main()
    header, row = map(json.loads, capsys.readouterr().out.splitlines())
    assert header["metadata"]["selectors"]["TM_LIN_SMALL_N"] == "768"
    assert row["repeats"] == 3 and len(calls) == 4 and all(g is calls[0] for g in calls)
    assert row["edges"] == sum(row["edges_by_system"])
    assert row["spline_error"] == 1.1e-7
    assert row["edges_per_atom"] <= 64 and row["edges_by_system"][0] / 128 > 80
    observed = row["max_abs_error"]
    assert observed["energy_ev_atom"] == [0., 1., 0., 0.]
    assert observed["site_ev"] == [0., 2., 0., 0.]
    assert observed["force_ev_a"] == [0., 0., 3., 0.]
    np.testing.assert_allclose(observed["stress_ev_a3"], 4 / np.array(row["volume_a3"]))
    bad = predict(calls[0], node_energy=True)
    bad["node_energy"][17] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        cuda_workloads._density_values(bad, matrix("mixed-density")[1], np.ones(4))
    bad["node_energy"] = np.zeros((512, 1))
    with pytest.raises(ValueError, match="shape"):
        cuda_workloads._density_values(bad, matrix("mixed-density")[1], np.ones(4))


def test_mixed_precision_section_keeps_the_cpu_oracle(monkeypatch):
    import sys

    import turbomace
    from bench import cuda_workloads

    oracle = object()
    seen = []

    def reference(path, device, precision, radial):
        assert (device, precision, radial) == ("cpu", "fp64", "exact")
        return oracle

    def run(model, case, public, ref, blocks):
        assert ref is oracle and public is None
        seen.append(case)
        return {"cpu_max": [0., 0., 0.]}

    monkeypatch.setattr(cuda_workloads, "case_run", run)
    monkeypatch.setattr(cuda_workloads, "load_model", lambda *args: (object(), {}))
    monkeypatch.setattr(turbomace, "load", reference)
    monkeypatch.setattr(sys, "argv", ["bench.cuda_workloads", "--model", "m.tmace", "--revision", "test",
                                     "--section", "precision", "--precision", "mixed"])
    cuda_workloads.main()
    assert seen == matrix("precision")
