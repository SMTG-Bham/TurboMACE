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


@pytest.mark.parametrize("skin", [-0.1, float("inf"), "-1"])
def test_skin_is_converted_to_float_then_checked(models, skin):
    """The torch-sim skin is ``float(skin)`` checked by ``neighbors.check_skin``: numeric strings convert first."""
    _, tm = models
    with pytest.raises(ValueError, match="skin must be finite and non-negative"):
        TorchSimModel(tm, skin=skin)
    assert TorchSimModel(tm, skin="0.25").skin == 0.25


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


# ------------------------------------------------------------------ strain-based reuse (#1) and value comparison (#2)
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


def test_cell_written_without_bumping_the_version_counter_still_rebuilds(models):
    """A write through .data or a numpy view does not change tensor._version (#2)."""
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
    _, tm = models
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[[6, 0, 0], [0, 6, 0], [0, 0, 0]],
                  pbc=[True, True, False])
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    # TurboMACE's search: torch-sim's default list is refused for such cells (#490)
    cached = TorchSimModel(tm, skin=0.5, neighbor_list_fn=_turbomace_nl)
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
                                  if k not in ("cells", "pbc", "total_charges", "total_spins", "external_fields")})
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
    """A program with several heads (#516) reads the head of every system: state.system_extras["head"] (program-head
    indices) or a plain state.head (indices or names); each system gets the bits of its head's single-head model on
    the same state. A state without a head raises instead of taking the default head."""
    multi, single, state = _mixed_head_case()
    names = ["b", "a", "a", "b"]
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
    """A batch of periodic and open systems gets stress per system, as compute() (DR4): a system has stress if it is
    periodic in all three directions. torch-sim's SimState requires one pbc for the whole batch, so the
    (S, 3) flags come in a duck-typed state; torch-sim's own neighbour list takes them."""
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
    assert np.abs(out["stress"][[0, 3]].numpy()).max() > 1e-4  # the periodic systems really have stress
    assert not out["stress"][[1, 2]].any()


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
    """#490: torch-sim's default neighbour list gave wrong energies for a slab with a singular cell (ASE's
    ``[a, b, 0]``), so the adapter refuses it, naming the system; a zero cell of an open molecule is fine. With
    TurboMACE's own search the slab gives compute()'s energies."""
    from support.helpers import open_cell_cases, sample_structures

    _, tm = models
    cases = open_cell_cases()
    ats = [sample_structures()[0], cases["slab_zero_c"][0], cases["wire_z"][0]]
    with pytest.raises(ValueError, match=r"system\(s\) \[1, 2\] are periodic in some directions only"):
        TorchSimModel(tm, skin=0.5)(_duck_state(ats))
    mol = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])  # zero cell, not periodic
    out = TorchSimModel(tm, skin=0.5)(_duck_state([ats[0], mol]))
    np.testing.assert_allclose(out["energy"].numpy(), tm.compute([ats[0], mol])["energy"], rtol=0, atol=1e-10)
    out = TorchSimModel(tm, skin=0.5, neighbor_list_fn=_turbomace_nl)(_duck_state(ats))
    ref = tm.compute(ats)
    np.testing.assert_allclose(out["energy"].numpy(), ref["energy"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(out["forces"].numpy(), ref["forces"], rtol=0, atol=1e-10)
    assert not out["stress"][1:].any()
