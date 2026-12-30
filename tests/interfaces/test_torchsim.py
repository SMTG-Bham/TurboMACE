import numpy as np
import pytest
import torch
from ase import Atoms

torch_sim = pytest.importorskip("torch_sim")

from support.helpers import make_model, sample_structures  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.torchsim import TorchSimModel  # noqa: E402


@pytest.fixture(scope="module")
def models():
    model = make_model(zs=(1, 6, 8, 12, 14, 26))  # elements used by torch-sim's validator
    return model, load(export_model(model), radial="exact")


def test_validate_model_outputs(models):
    from torch_sim.models.interface import validate_model_outputs

    _, tm = models
    validate_model_outputs(TorchSimModel(tm), torch.device("cpu"), torch.float64)


def test_invalid_skin_is_rejected(models):
    _, tm = models
    with pytest.raises(ValueError, match="skin must be finite and non-negative"):
        TorchSimModel(tm, skin=float("nan"))


@pytest.mark.parametrize("skin, message", [(-0.1, "finite and non-negative"), (float("inf"), "finite and non-negative"),
                                           ("-1", "'auto' or a finite"), ("0.25", "'auto' or a finite")])
def test_skin_is_checked_as_given(models, skin, message):
    """The torch-sim skin goes to ``neighbors.check_skin`` unconverted, as in the ASE calculator."""
    _, tm = models
    with pytest.raises(ValueError, match=message):
        TorchSimModel(tm, skin=skin)


def test_auto_skin_is_the_default_and_follows_the_call_size(models, monkeypatch):
    """``skin="auto"`` (the default) is resolved from the atoms of each call; a change of skin rebuilds."""
    import turbomace.torchsim as ts

    _, tm = models
    model = TorchSimModel(tm)
    assert model._auto_skin and model.skin == 0.5  # CPU: the large-call skin at any size
    assert TorchSimModel(tm, skin=0.3).skin == 0.3
    state = torch_sim.io.atoms_to_state(sample_structures(zs=(1, 6, 8))[:2], device=torch.device("cpu"),
                                       dtype=torch.float64)
    model(state)
    version = model._cache["version"]
    model(state)
    assert model._cache["version"] == version  # reused at the same skin
    # a resolver that sees a different size class: the stored list is dropped and rebuilt at the new skin
    monkeypatch.setattr(ts, "resolve_skin", lambda skin, n, cuda: 0.7)
    out = model(state)
    assert model.skin == 0.7 and model._cache["version"] != version
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(out[name], expected[name], atol=1e-10, rtol=0)


def test_auto_skin_asks_for_the_wide_list_of_a_batch(models, monkeypatch):
    """Each search of an engine-owned list takes the wider of the usual skin and the packed one of this batch."""
    import turbomace.torchsim as ts

    _, tm = models
    atoms = [a for a in sample_structures(zs=(1, 6, 8)) if a.pbc.all()]
    atoms = (atoms * 8)[:8]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    asked = []

    def packed(model, n, cells, pbc, atoms, numbers):
        asked.append((model, n, cells, pbc, atoms, numbers))
        return 1.5

    monkeypatch.setattr(ts, "packed_skin", packed)
    model = TorchSimModel(tm)
    model(state)
    assert not asked and model.skin == 0.5  # (the CPU engine reads the caller's list)
    system, cell = state.system_idx.to(torch.int64), state.row_vector_cell
    model._engine_list = True
    assert model._packed_skin(cell, state.pbc, system, state.atomic_numbers) == 1.5
    got, n, cells, pbc, counts, numbers = asked[0]
    assert got is tm and n == sum(map(len, atoms)) and np.all(pbc) and pbc.size in (3, 24)
    np.testing.assert_array_equal(cells, [a.cell.array for a in atoms])
    np.testing.assert_array_equal(counts, [len(a) for a in atoms])
    np.testing.assert_array_equal(numbers, np.concatenate([a.numbers for a in atoms]))


@pytest.mark.parametrize("backend", ["native", "vesin"])
def test_neighbor_backend_matches_torchsim_list(models, backend):
    """``neighbor_backend`` selects the list by the ASE calculator's names, with the same results."""
    _, tm = models
    atoms = sample_structures(zs=(1, 6, 8))[:2]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    ours = TorchSimModel(tm, neighbor_backend=backend, skin=0.4)
    assert ours.nl_fn.__name__ == f"{backend}_neighbor_list"
    reference = TorchSimModel(tm, skin=0.4, neighbor_list_fn=torch_sim.neighbors.torchsim_nl)  # torch-sim's own list
    expected, actual = reference(state), ours(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)
    assert ours._cache["sender"].numel() == reference._cache["sender"].numel()


def test_neighbor_backend_is_checked(models):
    _, tm = models
    with pytest.raises(ValueError, match="neighbor_backend must be one of"):
        TorchSimModel(tm, neighbor_backend="nativ")
    with pytest.raises(ValueError, match="not both"):
        TorchSimModel(tm, neighbor_backend="native", neighbor_list_fn=lambda *a: None)
    with pytest.raises(ValueError, match="needs a CUDA model"):
        TorchSimModel(tm, neighbor_backend="cuda")


def test_matches_mace_torchsim_with_skin(models):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model, tm = models
    atoms = sample_structures(zs=(1, 6, 8))[:2]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    ours = TorchSimModel(tm, skin=0.6)
    ref = MaceTorchSimModel(model, device=torch.device("cpu"), dtype=torch.float64)
    rng = np.random.default_rng(0)
    rebuilds = 0
    for step in range(6):
        a, b = ours(state), ref(state)
        for k in ("energy", "forces", "stress"):
            assert torch.allclose(a[k], b[k], atol=1e-9, rtol=0), (step, k)
        v_before = ours._cache["version"]
        state.positions = state.positions + 0.03 * torch.from_numpy(rng.normal(size=(state.n_atoms, 3)))
        ours(state)
        rebuilds += ours._cache["version"] != v_before
    assert rebuilds < 6  # the skin was actually reused


def test_cell_compression_rebuilds_initially_empty_graph(models):
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    previous_version = cached._cache["version"]
    assert cached._cache["sender"].numel() == 0

    state.cell.mul_(0.5)
    actual = cached(state)
    assert cached._cache["version"] != previous_version
    assert cached._cache["sender"].numel() > 0
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


def test_pbc_changes_rebuild_neighbors_and_refresh_stress(models):
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=False)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    assert cached._cache["sender"].numel() == 0

    for flags in ([True, False, False], [False, True, False], [True] * 3, [False] * 3):
        pbc = torch.tensor(flags, device=state.pbc.device)
        previous_version = cached._cache["version"]
        state.pbc.copy_(pbc)
        actual = cached(state)
        assert cached._cache["version"] != previous_version
        if all(flags) or not any(flags):
            assert bool(cached._cache["sender"].numel()) == all(flags)
        assert cached._cache["periodic"] == all(flags)
        assert not cached._cache["shifts_idx"][:, ~pbc].any()
        expected = TorchSimModel(tm, skin=0)(state)
        for name in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


def test_a_model_shared_with_another_caller_keeps_its_results(models):
    """The engine holds one list. A call of another adapter or of ``compute`` replaces it between two calls that reuse
    the first adapter's."""
    _, tm = models
    states = [torch_sim.io.atoms_to_state([a], device=torch.device("cpu"), dtype=torch.float64)
              for a in sample_structures()[:2]]
    first, second = TorchSimModel(tm, skin=0.5), TorchSimModel(tm, skin=0.5)
    expected = first(states[0])
    for other in (lambda: second(states[1]), lambda: tm.compute(sample_structures()[1])):
        other()
        actual = first(states[0])
        for name in ("energy", "forces", "stress"):
            torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


def test_zero_skin_rebuilds_unchanged_state(models):
    _, tm = models
    state = torch_sim.io.atoms_to_state(sample_structures()[:1], device=torch.device("cpu"),
                                       dtype=torch.float64)
    model = TorchSimModel(tm, skin=0)
    first = model(state)
    previous_version = model._cache["version"]
    second = model(state)
    assert model._cache["version"] != previous_version
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(first[name], second[name], atol=1e-10, rtol=0)


# ------------------------------------------------------------------ strain-based reuse and value comparison
def _h2_state(tm, gap, box_factor=3.0):
    """Two atoms ``gap`` apart in a large periodic cubic cell (their images are far away)."""
    box = box_factor * tm.r_max
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [gap, 0.0, 0.0]], cell=[box] * 3, pbc=True)
    return torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)


def _scale(state, f):
    state.cell.mul_(f)
    state.positions.mul_(f)


def test_small_strain_reuses_the_list_and_matches_a_fresh_one(models):
    _, tm = models
    state = torch_sim.io.atoms_to_state(sample_structures()[:1], device=torch.device("cpu"),
                                       dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    version = cached._cache["version"]
    _scale(state, 1.0005)  # an NPT-like step: strain 5e-4, no atomic motion beyond the affine part
    actual = cached(state)
    assert cached._cache["version"] == version  # reused although the cell changed
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)
    _scale(state, 1.2)  # a large strain must rebuild
    cached(state)
    assert cached._cache["version"] != version


def test_pair_pulled_into_the_cutoff_by_cell_shrinkage_alone_forces_a_rebuild(models):
    """A periodic-image pair just outside the list enters r_max although no atom moves.

    The atoms keep their Cartesian positions while the cell shrinks, so the image distance
    ``gap - delta`` drops below r_max. Only the strain term (and the displacement relative to the
    affinely deformed reference positions) can see this: a rule that looks at atomic displacements
    alone would reuse the stale list.
    """
    _, tm = models
    skin = 0.5
    box = 3.0 * tm.r_max
    gap = tm.r_max + skin + 0.05  # image distance: just outside the list (r_max + skin)

    def state_for(delta):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [box - gap, 0.0, 0.0]],
                      cell=[box - delta] * 3, pbc=True)
        return torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)

    cached = TorchSimModel(tm, skin=skin)
    cached(state_for(0.0))
    version = cached._cache["version"]
    crossing = gap - tm.r_max  # shrinkage at which the image distance equals r_max
    rebuilt_at = None
    for k in range(1, 60):
        delta = 0.02 * k
        state = state_for(delta)
        actual = cached(state)
        if cached._cache["version"] != version and rebuilt_at is None:
            rebuilt_at = delta
        expected = TorchSimModel(tm, skin=0)(state)
        torch.testing.assert_close(actual["energy"], expected["energy"], atol=1e-10, rtol=0)
        torch.testing.assert_close(actual["forces"], expected["forces"], atol=1e-10, rtol=0)
        if delta > crossing + 0.3:
            break
    assert rebuilt_at is not None and rebuilt_at < crossing  # rebuilt before the pair entered r_max


@pytest.mark.parametrize("field,index,new", [("atomic_numbers", 0, 8), ("system_idx", 1, 1)])
def test_unversioned_atom_identity_changes_rebuild_the_list(models, field, index, new):
    _, tm = models
    atoms = [Atoms("HC", positions=[[0, 0, 0], [1.22, 0, 0]], cell=[6]*3, pbc=True),
             Atoms("OH", positions=[[0, 1.3, 0], [1., 1.3, 0]], cell=[6]*3, pbc=True)]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    version = cached._cache["version"]
    getattr(state, field).numpy()[index] = new
    actual = cached(state)
    assert cached._cache["version"] != version
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


def test_cell_written_without_bumping_the_version_counter_still_rebuilds(models):
    """A write through .data or a numpy view does not change tensor._version."""
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    version = cached._cache["version"]
    counter = state.cell._version
    state.cell.numpy()[...] *= 0.5
    assert state.cell._version == counter  # the write really is invisible to the counter
    actual = cached(state)
    assert cached._cache["version"] != version
    assert cached._cache["sender"].numel() > 0
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


def test_singular_cell_with_periodic_directions_rebuilds_on_cell_changes(models):
    """A slab whose open direction has a zero cell vector: the default C++ list searches it, and the list is
    reused or rebuilt as the cell changes."""
    _, tm = models
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[[6, 0, 0], [0, 6, 0], [0, 0, 0]],
                  pbc=[True, True, False])
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    assert cached._cache["mode"] == "cell_must_match"
    version = cached._cache["version"]
    cached(state)
    assert cached._cache["version"] == version  # nothing changed: reused
    state.cell.data[0, 0, 0] *= 1.001
    cached(state)
    assert cached._cache["version"] != version  # no strain bound without C0^-1: any change rebuilds


@pytest.fixture(scope="module")
def polar_model():
    from turbomace._testing import make_polar_model

    try:
        torch.set_default_dtype(torch.float64)
        return load(export_model(make_polar_model(num_interactions=1, recursion_steps=1)), radial="exact")
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")


def _water(field):
    a = Atoms("OH2", positions=[[0, 0, 0], [.96, 0, 0], [-.24, .93, 0]], cell=[12] * 3, pbc=False)
    a.info.update(total_charge=0., total_spin=1., external_field=list(field))
    return a


def _polar_state(atoms_list, field):
    state = torch_sim.io.atoms_to_state(atoms_list, device=torch.device("cpu"), dtype=torch.float64)
    state.spin = torch.ones(len(atoms_list), dtype=torch.float64)
    if field is not None:
        state.external_field = torch.as_tensor(field, dtype=torch.float64)
    return state


def test_polar_external_field_matches_direct_evaluation(polar_model):
    fields = [[.1, .05, 0.], [0., 0., .2]]
    atoms = [_water(f) for f in fields]
    direct = [polar_model.compute(a) for a in atoms]
    zero = polar_model.compute(_water([0., 0., 0.]))
    assert abs(direct[0]["energy"] - zero["energy"]) > 1e-4  # the field matters for this case

    out = TorchSimModel(polar_model)(_polar_state(atoms, fields))
    np.testing.assert_allclose(out["energy"].numpy(), [d["energy"] for d in direct], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["forces"].numpy(), np.concatenate([d["forces"] for d in direct]),
                               rtol=0, atol=1e-10)


def test_polar_missing_external_field_is_zero_and_single_field_broadcasts(polar_model):
    zero = polar_model.compute(_water([0., 0., 0.]))
    out = TorchSimModel(polar_model)(_polar_state([_water([.1, .05, 0.])], None))
    np.testing.assert_allclose(out["energy"].numpy(), [zero["energy"]], rtol=0, atol=1e-10)

    field = [.1, .05, 0.]
    direct = polar_model.compute(_water(field))
    out = TorchSimModel(polar_model)(_polar_state([_water(field)], field))  # shape (3,), one system
    np.testing.assert_allclose(out["energy"].numpy(), [direct["energy"]], rtol=0, atol=1e-10)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_polar_outputs_match_compute(polar_model, precision):
    """A polar model's charges, atomic dipoles and total dipole are in the output dict on every call, as ``compute``
    returns them; ``per_atom_energies`` adds the per-atom energies; per-atom stresses are refused."""
    tm = polar_model if precision == "fp64" else load(polar_model.program, radial="exact", precision="fp32")
    fields = [[.1, .05, 0.], [0., 0., .2]]
    atoms = [_water(f) for f in fields]
    atoms[1].positions += [0.3, -0.2, 0.1]
    direct = tm.compute(atoms, node_energy=True)
    out = TorchSimModel(tm, per_atom_energies=True)(_polar_state(atoms, fields))
    tol = 1e-10 if precision == "fp64" else 1e-5
    for k in ("charges", "dipoles", "dipole", "node_energy"):
        got = out["energies" if k == "node_energy" else k]
        assert got.dtype == torch.float64
        np.testing.assert_allclose(got.numpy(), direct[k], rtol=0, atol=tol, err_msg=k)
    assert out["dipole"].shape == (2, 3) and out["dipoles"].shape == (6, 3) and out["charges"].shape == (6,)
    plain = TorchSimModel(tm)(_polar_state(atoms, fields))
    assert "energies" not in plain and "charges" in plain
    with pytest.raises(ValueError, match="not available for polar models"):
        TorchSimModel(tm, per_atom_stresses=True)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_per_atom_energies_and_stresses(models, precision):
    """``per_atom_energies`` and ``per_atom_stresses`` (torch-sim's names): ``"energies"`` sum to ``"energy"``
    and equal ``compute``'s ``node_energy``; ``"stresses"`` sum to ``"stress"`` and equal ``compute``'s
    ``atom_virial`` over the volume; the other outputs are bit-identical to a model without them."""
    model, _ = models
    tm = load(export_model(model), radial="exact", precision=precision)
    ats = sample_structures(zs=(1, 6, 8))[:2]  # periodic: torch-sim's SimState takes one pbc for the batch
    counts = [len(a) for a in ats]
    sys_of = torch.as_tensor(np.repeat(np.arange(len(ats)), counts))
    state = torch_sim.io.atoms_to_state(ats, device=torch.device("cpu"), dtype=torch.float64)
    plain = TorchSimModel(tm, skin=0.5)(state)
    ours = TorchSimModel(tm, skin=0.5, per_atom_energies=True, per_atom_stresses=True)
    out = ours(state)
    assert set(plain) == {"energy", "forces", "stress"}
    for k in ("energy", "forces", "stress"):
        assert torch.equal(out[k], plain[k]), k
    assert out["energies"].shape == (sum(counts),) and out["stresses"].shape == (sum(counts), 3, 3)
    tol = 1e-10 if precision == "fp64" else 1e-5
    e_sum = torch.zeros(len(ats), dtype=torch.float64).index_add_(0, sys_of, out["energies"])
    np.testing.assert_allclose(e_sum.numpy(), out["energy"].numpy(), rtol=0, atol=tol)
    s_sum = torch.zeros((len(ats), 3, 3), dtype=torch.float64).index_add_(0, sys_of, out["stresses"])
    scale = max(1e-3, float(out["stress"].abs().max()))
    np.testing.assert_allclose(s_sum.numpy(), out["stress"].numpy(), rtol=0, atol=1e-11 * scale)
    ref = tm.compute(ats, node_energy=True, atom_virial=True)
    np.testing.assert_allclose(out["energies"].numpy(), ref["node_energy"], rtol=0, atol=tol)
    vol = np.array([a.get_volume() for a in ats])
    np.testing.assert_allclose(out["stresses"].numpy(), ref["atom_virial"] / vol[sys_of.numpy()][:, None, None],
                               rtol=0, atol=(1e-12 if precision == "fp64" else 1e-5) * scale)
    if precision == "fp64":
        from torch_sim.models.interface import validate_model_outputs

        validate_model_outputs(ours, torch.device("cpu"), torch.float64)


def test_per_atom_stresses_are_zero_where_the_stress_is(models):
    """In a batch of mixed periodicity, the atoms of a system without stress get zero per-atom stresses."""
    from types import SimpleNamespace

    _, tm = models
    ats = sample_structures(zs=(1, 6, 8))  # a crystal, a small triclinic cell and an open molecule
    ats[2].cell = np.zeros((3, 3))  # without a cell volume the molecule has no stress
    state = SimpleNamespace(
        positions=torch.tensor(np.concatenate([a.positions for a in ats])),
        row_vector_cell=torch.tensor(np.stack([a.cell.array for a in ats])),
        pbc=torch.tensor(np.stack([a.pbc for a in ats])),
        atomic_numbers=torch.tensor(np.concatenate([a.numbers for a in ats])),
        system_idx=torch.tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats])))
    out = TorchSimModel(tm, skin=0.5, per_atom_stresses=True)(state)
    n0, n1 = len(ats[0]), len(ats[0]) + len(ats[1])
    assert not out["stresses"][n1:].any() and not out["stress"][2].any()
    assert out["stresses"][:n1].abs().max() > 1e-6
    for s, (lo, hi) in enumerate(((0, n0), (n0, n1))):
        torch.testing.assert_close(out["stresses"][lo:hi].sum(0), out["stress"][s], rtol=0, atol=1e-13)


def test_polar_outputs_are_passed_through_without_the_oracle(models, monkeypatch):
    """Needs no graph_longrange: an engine call that returns polar outputs (a stand-in for a polar model) has them in
    the output dict, cast to ``dtype``; a polar model refuses per-atom stresses."""
    model, _ = models
    tm = load(export_model(model), radial="exact")
    real = tm.compute_torch
    extra = {}

    def stand_in(*args, **kwargs):
        tm.is_polar = False  # the stand-in has no polar ops: evaluate it as an ordinary model
        try:
            res = real(*args, **{k: v for k, v in kwargs.items()
                                 if k not in ("pbc", "total_charges", "total_spins", "external_fields")})
        finally:
            tm.is_polar = True
        n, s = res["forces"].shape[0], res["energy"].shape[0]
        extra.update(charges=torch.linspace(-1, 1, n, dtype=torch.float64),
                     dipoles=torch.arange(3 * n, dtype=torch.float64).reshape(n, 3) / 7,
                     dipole=torch.arange(3 * s, dtype=torch.float64).reshape(s, 3) / 3)
        return {**res, **extra}

    monkeypatch.setattr(tm, "compute_torch", stand_in)
    monkeypatch.setattr(tm, "is_polar", True)
    state = torch_sim.io.atoms_to_state(sample_structures()[:2], device=torch.device("cpu"), dtype=torch.float64)
    state.spin = torch.ones(2, dtype=torch.float64)
    out = TorchSimModel(tm, per_atom_energies=True)(state)
    for k in ("charges", "dipoles", "dipole"):
        assert torch.equal(out[k], extra[k]), k
    assert "energies" in out
    out32 = TorchSimModel(tm, dtype=torch.float32)(state)
    for k in ("charges", "dipoles", "dipole"):
        assert out32[k].dtype == torch.float32 and torch.equal(out32[k], extra[k].float()), k
    with pytest.raises(ValueError, match="not available for polar models"):
        TorchSimModel(tm, per_atom_stresses=True)


def test_polar_branch_forwards_state_external_field_without_the_oracle(models):
    """Needs no graph_longrange: a stub engine call records the polar keywords the TorchSim wrapper passes."""
    _, tm = models
    seen = {}
    real = tm.compute_torch

    def spy(*args, **kwargs):
        seen.update(kwargs)
        tm.is_polar = False  # the stub model has no polar ops: evaluate it as an ordinary model
        try:
            return real(*args, **{k: v for k, v in kwargs.items()
                                  if k not in ("pbc", "total_charges", "total_spins", "external_fields")})
        finally:
            tm.is_polar = True

    field = torch.tensor([[.1, .05, 0.]], dtype=torch.float64)
    state = torch_sim.io.atoms_to_state([sample_structures()[2]], device=torch.device("cpu"), dtype=torch.float64)
    state.spin = torch.ones(1, dtype=torch.float64)
    state.external_field = field
    tm.compute_torch, tm.is_polar = spy, True
    try:
        TorchSimModel(tm)(state)
        assert torch.equal(seen["external_fields"], field)
        del state.external_field
        TorchSimModel(tm)(state)
        assert seen["external_fields"] is None
    finally:
        del tm.compute_torch, tm.is_polar


def _mixed_head_case():
    model = make_model(heads=["a", "b"])
    multi = TorchSimModel(load(export_model(model, heads="all")))
    single = {h: TorchSimModel(load(export_model(model, head=h))) for h in "ab"}
    atoms = [a for a in sample_structures() if a.pbc.all()]  # a torch-sim state has one pbc for all systems
    atoms += [a.copy() for a in atoms]
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    return multi, single, state


def _check_heads(multi, single, state, names):
    """Every system of ``state`` has the bits of its head's single-head model on the same state."""
    out = multi(state)
    ref = {h: m(state) for h, m in single.items()}
    rows = np.cumsum([0] + state.n_atoms_per_system.tolist())
    for s, h in enumerate(names):
        assert out["energy"][s] == ref[h]["energy"][s]
        assert torch.equal(out["forces"][rows[s]:rows[s + 1]], ref[h]["forces"][rows[s]:rows[s + 1]])
        assert torch.equal(out["stress"][s], ref[h]["stress"][s])


def test_state_head_selects_each_systems_head():
    """A program with several heads reads the head of every system: state.system_extras["head"] (program-head
    indices) or a plain state.head (indices or names); each system gets the bits of its head's single-head model on
    the same state. A state without a head raises instead of taking the default head."""
    multi, single, state = _mixed_head_case()
    names = ["b", "a", "a", "b"]
    if hasattr(state, "system_extras"):  # torch-sim 0.6 or later
        state.system_extras["head"] = torch.tensor([1, 0, 0, 1])
        _check_heads(multi, single, state, names)
        del state.system_extras["head"]
    for heads in (names, torch.tensor([1, 0, 0, 1])):
        state.head = heads
        _check_heads(multi, single, state, names)
    del state.head
    with pytest.raises(ValueError, match="several heads"):
        multi(state)


def test_state_head_survives_torch_sims_split_and_concatenation():
    """torch-sim's autobatchers split, slice and concatenate states: a head stored as a per-system extra follows its
    systems, and a plain attribute, which torch-sim drops, makes the copy raise rather than fall back to the default
    head."""
    multi, single, state = _mixed_head_case()
    if not hasattr(state, "system_extras"):
        pytest.skip("per-system extras (state.system_extras) need torch-sim 0.6 or later")
    heads = torch.tensor([1, 0, 0, 1])
    state.system_extras["head"] = heads
    parts = state.split()
    mixed = torch_sim.concatenate_states([parts[3], state[[2, 0]], parts[1]])  # systems 3, 2, 0, 1
    assert torch.equal(mixed.system_extras["head"], heads[[3, 2, 0, 1]])
    _check_heads(multi, single, mixed, ["ab"[int(i)] for i in heads[[3, 2, 0, 1]]])
    rest = state.clone()
    popped = rest.pop([1])[0]
    _check_heads(multi, single, rest, ["b", "a", "b"])
    _check_heads(multi, single, popped, ["a"])

    plain = state.clone()
    del plain.system_extras["head"]
    plain.head = heads
    multi(plain)  # the state it was set on
    with pytest.raises(ValueError, match="several heads"):
        multi(torch_sim.concatenate_states(plain.split()))


def test_swap_monte_carlo_energies_follow_the_accepted_configurations(models):
    from ase.units import kB
    from turbomace.md import Langevin, MD, NVT

    _, tm = models
    box = Atoms("CHOH", positions=[[0, 0, 0], [1, 0.2, 0], [-0.3, 1.5, 0.3], [0.2, -0.1, 1.7]],
                cell=[9, 9, 9], pbc=True)
    second = box.copy()
    second.rattle(0.05, seed=8)
    state = torch_sim.io.atoms_to_state([box, second], device=torch.device("cpu"), dtype=torch.float64)
    model = TorchSimModel(tm, compute_forces=False, compute_stress=False, skin=0.5)
    mc = torch_sim.swap_mc_init(state, model)
    initial = mc.positions.clone()
    rng = torch.Generator().manual_seed(7)
    moved = False
    for cycle in range(2):
        for _ in range(6):
            mc = torch_sim.swap_mc_step(mc, model, kT=0.1, rng=rng)
            moved |= not torch.equal(mc.positions, initial)
            structures = mc.to_atoms()
            for atoms in structures:
                np.testing.assert_array_equal(np.sort(atoms.numbers), np.sort(box.numbers))
            energies = tm.compute(structures, forces=False, stress=False)["energy"]
            np.testing.assert_allclose(mc.energy.numpy(), energies, rtol=0, atol=1e-9)
        # A hybrid sweep continues from the accepted sites with newly sampled Maxwell momenta.
        for atoms in structures:
            atoms.set_momenta(None)
        md = MD(tm, ensemble=NVT(Langevin(friction=0.02)), timestep=0.25, fix_com=False, seed=cycle)
        runs = md.run(structures, steps=2, temperature=0.1 / kB)
        assert all(not r.failed for r in runs)
        state = torch_sim.io.atoms_to_state([r.atoms for r in runs], device=torch.device("cpu"), dtype=torch.float64)
        mc = torch_sim.swap_mc_init(state, model)
        np.testing.assert_allclose(mc.energy.numpy(), [r.atoms.get_potential_energy() for r in runs], atol=1e-9, rtol=0)
    assert moved


def test_mixed_periodicity_batch_gets_per_system_stress(models):
    """A batch of periodic and open systems gets stress per system, as compute() (DR4): the virial over the cell volume
    for every cell with a positive volume, the slab and the boxed molecule too. torch-sim's SimState requires one pbc for the whole batch, so the
    (S, 3) flags come in a duck-typed state; the neighbour list takes them."""
    from types import SimpleNamespace

    from ase.build import bulk, molecule

    _, tm = models
    water = molecule("H2O")
    water.cell, water.pbc = [8.0, 8.0, 8.0], False
    slab = bulk("Si", "diamond", a=5.5)
    slab.pbc = [True, True, False]
    ats = [bulk("Si", "diamond", a=5.43), water, slab, bulk("Si", "diamond", a=5.6)]
    state = SimpleNamespace(
        positions=torch.tensor(np.concatenate([a.positions for a in ats])),
        row_vector_cell=torch.tensor(np.stack([a.cell.array for a in ats])),
        pbc=torch.tensor(np.stack([a.pbc for a in ats])),
        atomic_numbers=torch.tensor(np.concatenate([a.numbers for a in ats])),
        system_idx=torch.tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats])))
    out = TorchSimModel(tm, skin=0.5)(state)
    ref = tm.compute(ats)
    np.testing.assert_allclose(out["energy"].numpy(), ref["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["stress"].numpy(), ref["stress"], rtol=0, atol=1e-10)
    assert np.abs(out["stress"].numpy()).reshape(4, 9).max(1).min() > 1e-6  # every system really has stress


def _duck_state(ats):
    from types import SimpleNamespace

    return SimpleNamespace(
        positions=torch.tensor(np.concatenate([a.positions for a in ats])),
        row_vector_cell=torch.tensor(np.stack([a.cell.array for a in ats])),
        pbc=torch.tensor(np.stack([a.pbc for a in ats])),
        atomic_numbers=torch.tensor(np.concatenate([a.numbers for a in ats])),
        system_idx=torch.tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats])))


def _turbomace_nl(pos, cell, pbc, cutoff, system):
    """TurboMACE's CPU search with torch-sim's neighbour-list signature."""
    from turbomace.neighbors import batched_neighbor_list

    cell = cell.reshape(-1, 3, 3)
    snd, rcv, esys, sh = batched_neighbor_list(pos, cell, pbc, float(cutoff), system, cell.shape[0])
    return torch.stack([snd, rcv]).long(), esys.long(), sh


def test_partial_pbc_singular_cell(models):
    """torch-sim's ``torchsim_nl`` gives wrong energies for a slab with a singular cell (ASE's
    ``[a, b, 0]``), so the adapter refuses it, naming the system; a zero cell of an open molecule is fine. With
    TurboMACE's own search the slab gives compute()'s energies."""
    from support.helpers import open_cell_cases, sample_structures

    _, tm = models
    cases = open_cell_cases()
    ats = [sample_structures()[0], cases["slab_zero_c"][0], cases["wire_z"][0]]
    from torch_sim.neighbors import torchsim_nl

    with pytest.raises(ValueError, match=r"system\(s\) \[1, 2\] are periodic in some directions only"):
        TorchSimModel(tm, skin=0.5, neighbor_list_fn=torchsim_nl)(_duck_state(ats))
    mol = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])  # zero cell, not periodic
    out = TorchSimModel(tm, skin=0.5, neighbor_list_fn=torchsim_nl)(_duck_state([ats[0], mol]))
    np.testing.assert_allclose(out["energy"].numpy(), tm.compute([ats[0], mol])["energy"], rtol=0, atol=1e-10)
    out = TorchSimModel(tm, skin=0.5, neighbor_list_fn=_turbomace_nl)(_duck_state(ats))
    ref = tm.compute(ats)
    np.testing.assert_allclose(out["energy"].numpy(), ref["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["forces"].numpy(), ref["forces"], rtol=0, atol=1e-10)
    assert not out["stress"][1:].any()


@pytest.mark.parametrize("cubic", [False, True])
def test_default_host_list_keeps_the_images_of_partially_periodic_systems(models, cubic):
    """The default list on the CPU gives ASE's edges and shifts for slabs and wires, with atoms outside the cell,
    whether the pbc flags come per system or once for the batch. torch-sim 0.5's ``torchsim_nl``, the default
    before, falls back (without vesin's torch module or a working nvalchemiops) to a list that drops every periodic
    image of a system that is not periodic in all three directions."""
    from ase.build import bulk
    from ase.neighborlist import neighbor_list

    _, tm = models
    nl_fn = TorchSimModel(tm).nl_fn
    assert nl_fn.__name__ == "native_neighbor_list"
    cutoff = 5.0
    rng = np.random.default_rng(7)

    def crystal(pbc):
        a = bulk("Si", "diamond", a=5.5, cubic=cubic)
        a.pbc = pbc
        a.positions += rng.normal(scale=0.1, size=a.positions.shape) + [6.1, -3.7, 9.2]  # off the lattice, outside
        return a

    mixed = [crystal(pbc) for pbc in ([1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 0], [0, 0, 1], [0, 0, 0])]
    slabs = [crystal([1, 1, 0]) for _ in range(3)]
    # pbc per system, and once for the whole batch
    for ats, pbc in ((mixed, torch.tensor(np.stack([a.pbc for a in mixed]))),
                     (slabs, torch.tensor([True, True, False]))):
        offsets = np.cumsum([0] + [len(a) for a in ats])
        mapping, systems, shifts = nl_fn(torch.tensor(np.concatenate([a.positions for a in ats])),
                                         torch.tensor(np.stack([a.cell.array for a in ats])), pbc,
                                         torch.tensor(cutoff, dtype=torch.float64),
                                         torch.tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats])))
        for s, a in enumerate(ats):
            sel = systems == s
            # torch-sim's dr = pos[mapping[1]] - pos[mapping[0]] + shifts @ cell is ASE's D for (i, j, S)
            got = sorted(zip((mapping[0][sel] - offsets[s]).tolist(), (mapping[1][sel] - offsets[s]).tolist(),
                             map(tuple, shifts[sel].tolist())))
            i, j, S = neighbor_list("ijS", a, cutoff)
            assert got == sorted(zip(i.tolist(), j.tolist(), map(tuple, S.tolist()))), a.pbc
            assert len(got) > 0
