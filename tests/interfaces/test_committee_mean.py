"""The compiled mean of a shared-trunk committee (#791) against the members evaluated one by one.

Members are the heads of a multi-head MACE model (exported per head, and the multi-head program itself), and
synthetic committees made from one model by changing only its readouts, scales, shifts and E0. The compiled mean must
give the members' mean energy, forces, stress and per-atom energies to rounding, for any member order, and members
that differ anywhere else must be refused.
"""

import itertools

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import Program, load
from turbomace.committee import Committee, CommitteeMergeError, mean_model, mean_program
from turbomace.export.mace_export import export_model

KEYS = ("energy", "forces", "stress", "node_energy")


def _structures():
    out = []
    for i, at in enumerate(sample_structures()):
        at = at.copy()
        at.rattle(0.03, seed=i)
        out.append(at)
    return out


def _copy(program):
    return Program(dict(program.meta), [type(o)(o.op, list(o.inputs), o.output, dict(o.attrs), dict(o.params))
                                        for o in program.ops], dict(program.tensors))


def _perturbed(program, seed, scale=True):
    """A synthetic member: ``program`` with new readout weights (every linear feeding the energy only through
    linears and activations), and new energy scale, shift and E0."""
    rng = np.random.default_rng(seed)
    p = _copy(program)
    producer = {o.output: o for o in p.ops}
    energy = next(o for o in p.ops if o.op == "energy")
    readers = {}
    for o in p.ops:
        for x in o.inputs:
            readers[x] = readers.get(x, 0) + 1
    for term in energy.inputs:
        o = producer.get(term)
        while o is not None and o.op in ("linear", "act") and readers.get(o.output) == 1:
            for name in o.params.values():
                t = np.asarray(p.tensors[name])
                p.tensors[name] = t * (1 + 0.3 * rng.standard_normal(t.shape)) + 0.05 * rng.standard_normal(t.shape)
            o = producer.get(o.inputs[0])
    e0 = np.asarray(p.tensors[energy.params["e0"]])
    p.tensors[energy.params["e0"]] = e0 + rng.normal(size=e0.shape)
    energy.attrs = dict(energy.attrs, shift=float(energy.attrs.get("shift", 0.0)) + rng.normal())
    if scale:
        energy.attrs["scale"] = float(energy.attrs.get("scale", 1.0)) * (1 + 0.2 * rng.random())
    p.meta = dict(p.meta, head=f"member{seed}")
    return p


def _sequential_mean(programs, structures, weights=None, **opts):
    models = [load(p, **opts) for p in programs]
    w = np.full(len(models), 1 / len(models)) if weights is None else np.asarray(weights)
    out = []
    for at in structures:
        rs = [m.compute(at, forces=True, stress=bool(at.cell.rank == 3), node_energy=True) for m in models]
        out.append({k: sum(wi * np.asarray(r[k], dtype=np.float64) for wi, r in zip(w, rs)) for k in KEYS if k in rs[0]})
    return out


def _compiled(program, structures, **opts):
    m = load(program, **opts)
    return [{k: np.asarray(v, dtype=np.float64) for k, v in
             m.compute(at, forces=True, stress=bool(at.cell.rank == 3), node_energy=True).items() if k in KEYS}
            for at in structures]


def _close(a, b, rtol):
    for ra, rb in zip(a, b):
        assert set(ra) == set(rb)
        for k in ra:
            scale = max(1.0, float(np.abs(ra[k]).max()))
            assert float(np.abs(ra[k] - rb[k]).max()) <= rtol * scale, k


@pytest.fixture(scope="module")
def multihead():
    kw = VARIANTS["bias_readout_multihead"]  # NonLinearBias readouts (two hidden layers), heads a, b, c
    model = make_model(**kw)
    return dict(multi=export_model(model, heads="all"), single=[export_model(model, head=h) for h in kw["heads"]])


@pytest.fixture(scope="module")
def zbl_program():
    return export_model(make_model(seed=3, **VARIANTS["agnesi_zbl"]))  # a shared scaled ZBL term


def test_heads_of_a_multihead_model(multihead):
    structures = _structures()
    ref = _sequential_mean(multihead["single"], structures)
    _close(_compiled(mean_program(multihead["single"]), structures), ref, 1e-11)
    _close(_compiled(mean_program([multihead["multi"]]), structures), ref, 1e-11)  # the multi-head program alone


def test_readout_count_shrinks(multihead):
    merged = mean_program(multihead["single"])
    single = multihead["single"][0]
    assert merged.meta["head"] == "committee_mean" and merged.meta["committee"]["heads"] == ["a", "b", "c"]
    shared = [o for o in single.ops if o.op not in ("linear", "act", "energy")]
    assert [o.op for o in merged.ops if o.op not in ("linear", "act", "energy")] == [o.op for o in shared]
    assert len(merged.ops) == len(single.ops)  # one widened readout per term, not one per member


@pytest.mark.parametrize("n", [2, 5])
def test_synthetic_committee_with_scales_and_shared_zbl(zbl_program, n):
    members = [_perturbed(zbl_program, seed) for seed in range(n)]
    structures = _structures()
    _close(_compiled(mean_program(members), structures), _sequential_mean(members, structures), 1e-11)


def test_member_order_and_weights(zbl_program):
    members = [_perturbed(zbl_program, seed) for seed in range(3)]
    structures = _structures()[:2]
    first = _compiled(mean_program(members), structures)
    for perm in itertools.permutations(range(3)):
        _close(_compiled(mean_program([members[i] for i in perm]), structures), first, 1e-12)
    w = [0.5, 0.3, 0.2]
    _close(_compiled(mean_program(members, weights=w), structures), _sequential_mean(members, structures, w), 1e-11)
    with pytest.raises(CommitteeMergeError, match="summing to one"):
        mean_program(members, weights=[0.5, 0.5, 0.5])


def test_fp32(multihead):
    structures = _structures()
    ref = _sequential_mean(multihead["single"], structures)
    _close(_compiled(mean_program(multihead["single"]), structures, precision="fp32"), ref, 2e-5)


def test_forces_are_the_mean_energy_gradient(zbl_program):
    at = _structures()[1]
    m = load(mean_program([_perturbed(zbl_program, s) for s in range(3)]))
    f = m.compute(at)["forces"]
    h = 1e-5
    for i, c in [(0, 0), (1, 2), (len(at) - 1, 1)]:
        e = []
        for d in (h, -h):
            b = at.copy()
            b.positions[i, c] += d
            e.append(m.compute(b, forces=False, stress=False)["energy"])
        assert abs(-(e[0] - e[1]) / (2 * h) - f[i, c]) < 1e-6


def test_committee_object_and_loaded_members(zbl_program):
    members = [load(_perturbed(zbl_program, s)) for s in range(3)]
    at = _structures()[0]
    comm = Committee(members).compute(at)
    mm = Committee(members).mean_model()
    assert mm.precision == members[0].precision
    r = mm.compute(at)
    assert abs(r["energy"] - comm["energy"]) < 1e-10 * max(1.0, abs(comm["energy"]))
    assert np.abs(r["forces"] - comm["forces"]).max() < 1e-10
    assert np.abs(mean_model(members).compute(at)["forces"] - r["forces"]).max() == 0


def test_an_early_difference_is_refused(zbl_program):
    a, b = _perturbed(zbl_program, 0), _perturbed(zbl_program, 1)
    radial = next(o for o in b.ops if o.op == "radial")
    name = sorted(radial.params.values())[0]
    b.tensors[name] = np.asarray(b.tensors[name]) * (1 + 1e-9)
    with pytest.raises(CommitteeMergeError, match="differs"):
        mean_program([a, b])


def test_other_differences_are_refused(zbl_program, multihead):
    a = _perturbed(zbl_program, 0)
    b = _perturbed(zbl_program, 1)
    b.meta = dict(b.meta, r_max=float(b.meta["r_max"]) + 0.5)
    with pytest.raises(CommitteeMergeError, match="metadata"):
        mean_program([a, b])
    with pytest.raises(CommitteeMergeError, match="two or more"):
        mean_program([a])
    with pytest.raises(CommitteeMergeError, match="multi-head"):
        mean_program([multihead["multi"], a])
    # a readout of another layout (one member's hidden layer narrower than the shared input admits) still merges;
    # one with another activation does not
    c = _perturbed(zbl_program, 2)
    act = [o for o in c.ops if o.op == "act" and o.output.startswith("e")]
    if act:
        act[-1].attrs = dict(act[-1].attrs, cst=float(act[-1].attrs["cst"]) * 1.01)
        with pytest.raises(CommitteeMergeError, match="activations differ"):
            mean_program([a, c])


def test_saved_mean_program_round_trips(tmp_path, multihead):
    merged = mean_program(multihead["single"])
    path = tmp_path / "mean.tmace"
    merged.save(str(path))
    at = _structures()[1]
    a = load(merged).compute(at)
    b = load(str(path)).compute(at)
    assert a["energy"] == b["energy"] and np.array_equal(a["forces"], b["forces"])


def test_compiled_mean_nve_trajectory(multihead):
    from turbomace.md import MD, NVE

    committee = Committee([load(p, precision="fp64") for p in multihead["single"]])
    atoms = _structures()[0]
    runs = []
    for model in (committee, committee.mean_model()):
        run = MD(model, ensemble=NVE(), seed=16, timestep=0.25, log_interval=1,
                 trajectory_interval=1).run([atoms.copy()], temperature=100, steps=32)[0]
        assert not run.failed and run.steps == 32
        runs.append(run)
    reference, compiled = runs
    for field in ("energy", "kinetic"):
        np.testing.assert_allclose(compiled.log[field], reference.log[field], rtol=0, atol=1e-9)
    np.testing.assert_allclose(compiled.trajectory, reference.trajectory, rtol=0, atol=1e-10)
