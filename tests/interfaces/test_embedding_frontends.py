"""Joint-embedding charge and spin reach the engine through every frontend (#355 defect 1).

``TurboMACE.compute`` reads ``total_charge``/``total_spin`` from ``atoms.info``; MD, relaxation (batches and
refills), PIMD (bead expansion and microbatches), ``bead_energies`` and ``torch_op.energy`` must evaluate the same
inputs instead of silently falling back to the neutral singlet. Every structure gets a different charge and spin,
so an all-default or permuted selection fails.
"""

import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from turbomace import _core, load
from turbomace.embedding import driver_features
from turbomace.export import export_model
from turbomace.md import MD, NVE
from turbomace.neighbors import build_graph
from turbomace.pimd import pimd
from turbomace.pimd.isotopes import bead_energies
from turbomace.program import Program
from turbomace.relax import NoCell, Relaxation
from turbomace.torch_op import energy

# CONTRIBUTING.md section 3 (exact fp64): the frontends run the same engine on the same inputs, so they meet the
# exact-mode targets against compute(); the charge/spin effect itself is ~0.1-1 eV, far above them.
E_ATOM, F_TOL = 1e-10, 1e-9
CHARGE_SPIN = [(1.0, 3.0), (-2.0, 2.0), (3.0, 1.0), (0.0, 4.0)]


@pytest.fixture(scope="module")
def exported():
    return export_model(make_model(embedding=True))


@pytest.fixture(scope="module")
def model(exported):
    return load(exported, radial="exact")


def _charged():
    base = sample_structures()
    out = []
    for i, (q, s) in enumerate(CHARGE_SPIN):
        a = base[i % len(base)].copy()
        a.info.update(total_charge=q, total_spin=s)
        out.append(a)
    return out


def _neutral(a):
    b = a.copy()
    b.info.update(total_charge=0.0, total_spin=1.0)
    return b


def _check(model, atoms, energy_, forces, e_tol=E_ATOM, f_tol=F_TOL):
    ref = model.compute(atoms)
    n = len(atoms)
    assert abs(energy_ - ref["energy"]) <= e_tol * n
    np.testing.assert_allclose(forces, ref["forces"], atol=f_tol, rtol=0)
    # the inputs matter: the neutral singlet is clearly different
    assert abs(model.compute(_neutral(atoms))["energy"] - ref["energy"]) > 1e-3


def test_issue_reproduction_every_frontend(model):
    a = sample_structures()[2]
    a.info.update(total_charge=1.0, total_spin=3.0)
    ref = model.compute(a)
    md = MD(model, ensemble=NVE()).run(a, steps=0, temperature=0)
    rx = Relaxation(model, cell=NoCell()).run(a, steps=1, fmax=1e6)
    for res in (md, rx):
        assert not res.failed
        _check(model, a, res.energy, res.atoms.get_forces())
    pi = pimd(a, model, beads=1, steps=0, init="classical")
    assert abs(float(np.asarray(pi.log["potential"])[0]) - ref["energy"]) <= E_ATOM * len(a)


def test_md_batches_keep_each_structures_features(model):
    structures = _charged()
    results, stats = MD(model, ensemble=NVE(), max_systems=2).run(structures, steps=0, temperature=0,
                                                                  return_stats=True)
    assert stats.batches == 2  # the second batch selects structures 2 and 3
    assert len(results) == len(structures)
    for a, res in zip(structures, results):
        assert not res.failed
        _check(model, a, res.energy, res.atoms.get_forces())


def test_relaxation_refill_keeps_each_structures_features(model):
    structures = _charged()
    # two batch slots: converged structures leave at a refill and the queued ones are admitted into them
    results, stats = Relaxation(model, cell=NoCell(), max_systems=2, refill="eager").run(
        structures, steps=3, fmax=1e6, return_stats=True)
    assert stats.refills >= 1
    assert len(results) == len(structures)
    for a, res in zip(structures, results):
        assert not res.failed
        final = res.atoms.copy()
        final.info.update(total_charge=a.info["total_charge"], total_spin=a.info["total_spin"])
        _check(model, final, res.energy, res.atoms.get_forces())


@pytest.mark.parametrize("max_atoms", [None, 16])
def test_pimd_bead_expansion_keeps_each_walkers_features(model, max_atoms):
    structures = [a for a in _charged() if a.pbc.all() or not a.pbc.any()]
    beads = 3
    res = pimd(structures, model, beads=beads, steps=0, init="classical", max_atoms=max_atoms)
    results = res if isinstance(res, list) else [res]
    assert len(results) == len(structures) > 1
    for a, r in zip(structures, results):
        # classical start: every bead sits at the structure, so the bead-averaged potential is its energy
        assert abs(float(np.asarray(r.log["potential"])[0]) - model.compute(a)["energy"]) <= E_ATOM * len(a)


def test_bead_energies_use_the_structures_features(model):
    a = sample_structures()[2]
    a.info.update(total_charge=-1.0, total_spin=2.0)
    rng = np.random.default_rng(0)
    beads = a.positions[None, None] + 0.02 * rng.normal(size=(2, 3, len(a), 3))
    out = bead_energies(model, a, beads)
    for f in range(2):
        for p in range(3):
            b = a.copy()
            b.positions = beads[f, p]
            assert abs(out[f, p] - model.compute(b)["energy"]) <= E_ATOM * len(a)


def _graph_args(model, a):
    g, _, _ = build_graph([a], model.r_max, model.species_of)
    t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt)  # noqa: E731
    pos = t(g.positions, torch.float64).requires_grad_(True)
    args = (t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
            t(g.receiver, torch.int32), t(g.shifts, torch.float64), g.n_systems)
    return pos, args


@pytest.mark.parametrize("how", ["features", "metadata", "both"])
def test_torch_op_energy_takes_charge_and_spin(model, how):
    a = sample_structures()[2]
    a.info.update(total_charge=1.0, total_spin=3.0)
    ref = model.compute(a)
    pos, args = _graph_args(model, a)
    kw = {}
    if how in ("features", "both"):
        kw["features"] = {"total_charge": np.array([1.0]), "total_spin": np.array([3.0])}
    if how in ("metadata", "both"):
        kw.update(total_charges=torch.tensor([1.0], dtype=torch.float64), total_spins=[3.0])
    e = energy(model, pos, *args, **kw)
    (grad,) = torch.autograd.grad(e.sum(), pos)
    assert abs(float(e[0]) - ref["energy"]) <= E_ATOM * len(a)
    np.testing.assert_allclose(-grad.numpy(), ref["forces"], atol=F_TOL, rtol=0)


def test_torch_op_energy_default_is_the_neutral_singlet(model):
    a = sample_structures()[2]
    pos, args = _graph_args(model, a)
    assert abs(float(energy(model, pos, *args)[0]) - model.compute(_neutral(a))["energy"]) <= E_ATOM * len(a)


def test_torch_op_energy_rejects_conflicting_charge(model):
    pos, args = _graph_args(model, sample_structures()[2])
    with pytest.raises(ValueError, match="total_charge"):
        energy(model, pos, *args, features={"total_charge": [1.0]}, total_charges=[2.0])


def test_torch_op_energy_rejects_feature_gradients(model):
    pos, args = _graph_args(model, sample_structures()[2])
    spin = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="total_spin"):
        energy(model, pos, *args, features={"total_spin": spin})


def test_invalid_feature_fails_before_the_run(model):
    a = sample_structures()[2]
    a.info.update(total_charge=9.0)  # outside the categorical table (offset 5, 11 classes)
    with pytest.raises(ValueError, match="total_charge"):
        MD(model, ensemble=NVE()).run(a, steps=0, temperature=0)


def test_per_atom_features_come_from_atoms_arrays():
    """The drivers read a per-atom feature from atoms.arrays (#431; tests/interfaces/test_per_atom_features.py runs
    them): one array per structure, selected in batch order; a missing one fails by name before the run."""
    from turbomace.embedding import PerAtom, select_features

    identity = {"fn": "identity", "cst": 1.0}

    class Stand:
        program = Program(meta={"embedding": {
            "features": [{"name": "site", "type": "continuous", "per": "atom", "w1": "w", "w2": "w",
                          "act": identity}],
            "proj": "w", "proj_act": identity}}, ops=[], tensors={"w": np.eye(1)})

    structures = sample_structures()[:2]
    with pytest.raises(ValueError, match="per-atom feature 'site'"):
        driver_features(Stand(), structures)
    for i, a in enumerate(structures):
        a.arrays["site"] = np.arange(len(a), dtype=float) + 100 * i
    feats = driver_features(Stand(), structures)
    assert isinstance(feats["site"], PerAtom) and len(feats["site"]) == 2
    np.testing.assert_array_equal(select_features(feats, [1, 0])["site"].ravel(),
                                  np.concatenate([structures[1].arrays["site"], structures[0].arrays["site"]]))
    assert driver_features(object(), sample_structures()[:1]) == {}  # no joint embedding: nothing to pass


def test_domain_decomposition_reads_charge_and_spin(model):
    """domains= hands every rank the structure's charge and spin (the CUDA ranks run in
    tests/domain_decomposition/test_embedding_domains.py)."""
    from turbomace.domain_decomposition.execution import _embedding_features

    a = sample_structures()[0]
    assert _embedding_features(model, None) is None  # DistributedAtoms input: no info, the defaults
    got = _embedding_features(model, a)  # no info: the defaults, as compute(a) reads them
    assert got["total_charge"].tolist() == [0.0] and got["total_spin"].tolist() == [1.0]
    for info, key, value in (({"total_charge": 1.0}, "total_charge", 1.0), ({"spin": 3.0}, "total_spin", 3.0)):
        b = a.copy()
        b.info.update(info)
        assert _embedding_features(model, b)[key].tolist() == [value]
    b = a.copy()
    b.info.update(total_charge=9.0)  # outside the categorical table: fails at setup, before the first evaluation
    with pytest.raises(ValueError, match="total_charge"):
        _embedding_features(model, b)
    plain = load(export_model(make_model()), radial="exact")
    assert _embedding_features(plain, a) is None  # no joint embedding


metal = pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device")


@pytest.mark.metal
@metal
def test_metal_md_and_pimd_keep_features(exported):
    tm = load(exported, device="metal", precision="fp32")
    a = sample_structures()[2]
    a.info.update(total_charge=1.0, total_spin=3.0)
    ref = tm.compute(a)
    # spline fp32 targets (CONTRIBUTING.md section 3): 1e-6 eV/atom and 1e-5 eV/Angstrom
    res = MD(tm, ensemble=NVE()).run(a, steps=0, temperature=0)
    _check(tm, a, res.energy, res.atoms.get_forces(), e_tol=1e-6, f_tol=1e-5)
    pi = pimd(a, tm, beads=2, steps=0, init="classical")
    assert abs(float(np.asarray(pi.log["potential"])[0]) - ref["energy"]) <= 1e-6 * len(a)


def test_fixed_features_fold_into_the_element_table(exported, model):
    """fix_features (#429): a copy with the charge and spin folded into the element table has no per-atom input
    and gives the original model's results for those values, on structures without charge or spin."""
    from turbomace.embedding import fix_features

    fixed_prog = fix_features(exported, total_charge=1.0, total_spin=3.0)
    assert not any(o.op == "node_input" for o in fixed_prog.ops) and "embedding" not in fixed_prog.meta
    assert fixed_prog.meta["fixed_features"] == {"total_charge": 1.0, "total_spin": 3.0}
    assert any(o.op == "node_input" for o in exported.ops)  # the original is unchanged
    fixed = load(fixed_prog, radial="exact")
    for a in sample_structures():
        charged = a.copy()
        charged.info.update(total_charge=1.0, total_spin=3.0)
        ref, got = model.compute(charged), fixed.compute(a)
        assert abs(got["energy"] - ref["energy"]) <= E_ATOM * len(a)
        np.testing.assert_allclose(got["forces"], ref["forces"], atol=F_TOL, rtol=0)
    neutral = fix_features(exported)  # every feature at its default
    a = sample_structures()[2]
    assert abs(load(neutral, radial="exact").compute(a)["energy"] - model.compute(a)["energy"]) <= E_ATOM * len(a)
    with pytest.raises(ValueError, match="unknown features"):
        fix_features(exported, charge=1.0)
    with pytest.raises(ValueError, match="total_charge"):
        fix_features(exported, total_charge=9.0)  # outside the categorical table
    with pytest.raises(ValueError, match="no joint embedding"):
        fix_features(export_model(make_model()))
