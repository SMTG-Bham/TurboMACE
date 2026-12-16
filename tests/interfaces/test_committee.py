"""A committee of models: mean, per-member values and variance; one graph; MD logs and the threshold stop."""

import numpy as np
import pytest
from ase.build import bulk

from support.helpers import make_model, sample_structures
from turbomace import Committee, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def members():
    # three seeds, the third with a shorter cutoff: the graph is built at 4.5 A and it drops its longer edges
    return [load(export_model(make_model(seed=0))), load(export_model(make_model(seed=1))),
            load(export_model(make_model(seed=2, r_max=3.7)))]


def test_plain_md_skips_committee_import(members, monkeypatch):
    import sys

    from turbomace.md.driver import _is_committee

    assert _is_committee(Committee(members))
    monkeypatch.setitem(sys.modules, "turbomace.committee", None)
    assert not _is_committee(members[0])


def test_mean_members_and_variance_equal_separate_calls(members):
    ats = sample_structures()
    c = Committee(members)
    res = c.compute(ats, node_energy=True)
    each = [m.compute(ats, node_energy=True) for m in members]
    for k in ("energy", "forces", "stress", "node_energy"):
        comm = np.stack([r[k] for r in each])
        np.testing.assert_allclose(res[k + "_comm"], comm, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res[k], comm.mean(0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(res[k + "_var"], comm.var(0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(res["force_dev"], np.sqrt(res["forces_var"].sum(-1)), rtol=0, atol=1e-14)
    one = c.compute(ats[0])
    assert isinstance(one["energy"], float) and one["energy_comm"].shape == (3,)


def test_one_graph_per_call_for_members_sharing_species(members, monkeypatch):
    import turbomace.neighbors as nb

    calls = []
    real = nb.build_graph

    def counting(*a, **k):
        calls.append(a[1])
        return real(*a, **k)

    monkeypatch.setattr(nb, "build_graph", counting)
    Committee(members).compute(sample_structures())
    assert calls == [4.5]  # one graph, at the largest cutoff


def test_committee_rules():
    m = load(export_model(make_model()))
    with pytest.raises(ValueError, match="at least two"):
        Committee([m])
    with pytest.raises(ValueError, match="max_force_dev"):
        Committee([m, m], max_force_dev=0)
    c = Committee([m, m])
    res = c.compute(sample_structures()[0])
    assert res["energy_var"] == 0 and not res["force_dev"].any()


def test_ase_calculator(members):
    from turbomace.committee import CommitteeCalculator

    at = bulk("C", "diamond", a=3.6) * (2, 1, 1)
    at.rattle(0.05, seed=1)
    at.calc = CommitteeCalculator(Committee(members))
    ref = Committee(members).compute(at)
    assert at.get_potential_energy() == pytest.approx(ref["energy"], abs=1e-12)
    np.testing.assert_allclose(at.get_forces(), ref["forces"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(at.calc.results["forces_var"], ref["forces_var"], rtol=0, atol=1e-14)
    assert at.calc.results["energy_comm"].shape == (3,) and at.calc.results["stress_comm"].shape == (3, 6)


def test_md_runs_on_the_mean_and_logs_the_force_deviation(members):
    from turbomace.md import MD, NVE

    at = bulk("C", "diamond", a=3.6) * (2, 2, 1)
    at.numbers[::3] = 8
    at.rattle(0.05, seed=2)
    c = Committee(members)
    res = MD(c, ensemble=NVE(), log_interval=5).run([at], temperature=300, steps=10)[0]
    assert "force_dev" in res.log.dtype.names and not res.failed
    first = res.log[0]
    ref = c.compute(at)
    assert first["energy"] == pytest.approx(ref["energy"], abs=1e-9)
    assert first["force_dev"] == pytest.approx(ref["force_dev"].max(), rel=1e-9)


def test_threshold_stops_an_out_of_distribution_structure(members):
    """A compressed, disordered frame (far from anything the seeds agree on) stops; a gentle one runs on."""
    from turbomace.md import MD, NVE

    calm = bulk("C", "diamond", a=3.6) * (2, 2, 1)
    calm.rattle(0.01, seed=3)
    c = Committee(members)
    devs = [c.compute(calm)["force_dev"].max()]
    wild = calm.copy()
    wild.set_cell(calm.cell.array * 0.75, scale_atoms=True)
    wild.rattle(0.3, seed=4)
    devs.append(c.compute(wild)["force_dev"].max())
    assert devs[1] > 2 * devs[0]
    thr = float(np.sqrt(devs[0] * devs[1]))
    out = MD(Committee(members, max_force_dev=thr), ensemble=NVE()).run([calm, wild], temperature=10, steps=4)
    assert not out[0].failed and out[1].failed
    assert out[0].log["force_dev"].max() < thr
