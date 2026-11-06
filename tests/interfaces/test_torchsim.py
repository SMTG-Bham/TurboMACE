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


@pytest.mark.parametrize("skin", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_invalid_skin_is_rejected(models, skin):
    _, tm = models
    with pytest.raises(ValueError, match="skin must be finite and non-negative"):
        TorchSimModel(tm, skin=skin)


@pytest.mark.parametrize("zbl", [False, True])
def test_matches_mace_torchsim_with_skin(models, zbl):
    from mace.calculators.mace_torchsim import MaceTorchSimModel

    model, tm = models
    if zbl:
        model = make_model(zs=(1, 6, 8, 12, 14, 26), pair_repulsion=True,
                           distance_transform="Agnesi", r_max=3.0)
        tm = load(export_model(model), radial="exact")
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


@pytest.mark.parametrize("inplace", [False, True])
def test_cell_compression_rebuilds_initially_empty_graph(models, inplace):
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    previous_version = cached._cache["version"]
    assert cached._cache["sender"].numel() == 0

    if inplace:
        state.cell.mul_(0.5)
    else:
        state.cell = state.cell * 0.5
    actual = cached(state)
    assert cached._cache["version"] != previous_version
    assert cached._cache["sender"].numel() > 0
    expected = TorchSimModel(tm, skin=0)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-10, rtol=0)


@pytest.mark.parametrize("inplace", [False, True])
def test_pbc_changes_rebuild_neighbors_and_refresh_stress(models, inplace):
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=False)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    assert cached._cache["sender"].numel() == 0

    for flags in ([True, False, False], [False, True, False], [True] * 3, [False] * 3):
        pbc = torch.tensor(flags, device=state.pbc.device)
        previous_version = cached._cache["version"]
        if inplace:
            state.pbc.copy_(pbc)
        else:
            state.pbc = pbc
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


@pytest.mark.parametrize("how", ["data", "numpy"])
def test_cell_written_without_bumping_the_version_counter_still_rebuilds(models, how):
    """A write through .data or a numpy view does not change tensor._version (#2)."""
    _, tm = models
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[6, 6, 6], pbc=True)
    state = torch_sim.io.atoms_to_state(atoms, device=torch.device("cpu"), dtype=torch.float64)
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    version = cached._cache["version"]
    counter = state.cell._version
    if how == "data":
        state.cell.data.mul_(0.5)
    else:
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
    cached = TorchSimModel(tm, skin=0.5)
    cached(state)
    assert cached._cache["mode"] == "cell_must_match"
    version = cached._cache["version"]
    cached(state)
    assert cached._cache["version"] == version  # nothing changed: reused
    state.cell.data[0, 0, 0] *= 1.001
    cached(state)
    assert cached._cache["version"] != version  # no strain bound without C0^-1: any change rebuilds
