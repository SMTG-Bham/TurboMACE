"""TorchSim contracts use public state construction and opt-in ROCm hardware tests."""
import pytest
import torch
from ase import Atoms

ts = pytest.importorskip("torch_sim")

from turbomace import _hip_backend, load, neighbors  # noqa: E402
from turbomace.torchsim import TorchSimModel  # noqa: E402


def batch(device):
    cells = [
        Atoms("HOH", positions=[[.1, .1, .3], [1., .2, .1], [3.9, .2, 1.]],
              cell=[[4.4, .3, .5], [.1, 4.2, .2], [.2, .2, 4.6]], pbc=True),
        Atoms("CH", positions=[[.4, .1, .2], [2.8, .2, .4]], cell=[4.6, 4.1, 5.1], pbc=True)]
    state = ts.io.atoms_to_state(cells, device=device, dtype=torch.float64)
    state.charge = torch.tensor([1., -2.], dtype=torch.float64, device=device)
    state.spin = torch.tensor([1., 3.], dtype=torch.float64, device=device)
    return state


def exercise(adapter, fresh, atol):
    """Mutate features, positions, cell and elements through unversioned views."""
    state = batch(adapter.device)
    host = batch(torch.device("cpu"))

    def compare():
        actual, expected = adapter(state), fresh(host)
        assert actual.keys() == expected.keys() == {"energy", "forces", "stress", "energies"}
        for name, value in actual.items():
            assert value.device == adapter.device
            torch.testing.assert_close(value.cpu(), expected[name], atol=atol, rtol=0)
        return actual["energy"].clone(), adapter._cache["version"]

    first, version = compare()
    assert adapter._cache["shifts_idx"].dtype == torch.int32
    assert adapter._cache["sys_map"] is None
    for current in state, host:
        current.charge[0] = -1.
    changed, same = compare()
    assert same == version and not torch.equal(first, changed)
    for current in state, host:
        current.positions.data[0, 0] += .01
        current.cell.data.mul_(1.001)
    assert compare()[1] == version
    for current in state, host:
        current.positions.data[1, 0] += .65
    shifted = compare()[1]
    assert shifted != version
    for current in state, host:
        current.atomic_numbers.data[0] = 6
    assert compare()[1] != shifted


def host_adapter(program, monkeypatch):
    """Stand in for HIP search and inference at their boundaries only."""
    from turbomace import torchsim

    monkeypatch.setenv("TM_HIP_TORCHSIM", "1")
    model = load(program, radial="spline")
    cpu = load(program, radial="spline")
    model.is_hip, model.device = True, "hip:2"
    devices = []

    def available(tm, torch, *required):
        devices.append((tm.device, required))
        return torch.device("cpu")

    monkeypatch.setattr(_hip_backend, "resident_backend", available)
    original = neighbors.batched_neighbor_list

    def search(pos, cell, pbc, cutoff, system, count, *, compact=False, with_system=True):
        if not compact:
            return original(pos, cell, pbc, cutoff, system, count)
        assert not with_system
        i, j, _, shifts = original(pos, cell, pbc, cutoff, system, count)
        return i.int(), j.int(), None, shifts.int()

    def inference(pos, species, system, i, j, shifts, count, version, *, cells, **kwargs):
        assert shifts.dtype == torch.int32 and cells.is_contiguous()
        assert all(t.dtype == torch.int32 for t in (species, system, i, j))
        cartesian = torch.einsum("ni,nij->nj", shifts.double(), cells[system[i].long()]).contiguous()
        return cpu.compute_torch(pos, species, system, i, j, cartesian, count, version, **kwargs)

    monkeypatch.setattr(neighbors, "batched_neighbor_list", search)
    monkeypatch.setattr(model, "compute_torch", inference)
    adapter = torchsim.TorchSimModel(model, device="hip:2", skin=.5, per_atom_energies=True)
    assert devices == [("hip:2", ("has_caller_streams", "has_prepared_graph", "has_experimental_neighbors"))]
    return adapter


def test_torchsim_host_contract(variant_cases, monkeypatch):
    program = variant_cases("embedding")[0][0]
    adapter = host_adapter(program, monkeypatch)
    fresh = TorchSimModel(load(program, radial="spline"), skin=0., per_atom_energies=True)
    exercise(adapter, fresh, 1e-9)
    model = adapter.tm
    with pytest.raises(ValueError, match="device"):
        TorchSimModel(model, device="hip:1")
    for option in (dict(neighbor_backend="cuda"), dict(neighbor_backend="native"), dict(neighbor_list_fn=object())):
        with pytest.raises(ValueError, match="built-in HIP"):
            TorchSimModel(model, **option)
    with pytest.raises(NotImplementedError, match="per-atom"):
        TorchSimModel(model, per_atom_stresses=True)
    with pytest.raises(ValueError, match="HIP model"):
        TorchSimModel(fresh.tm, neighbor_backend="hip")
    for option in (dict(dispersion=object()), dict(is_polar=True), dict(_head_id=1)):
        with monkeypatch.context() as patch:
            for name, item in option.items():
                patch.setattr(model, name, item)
            with pytest.raises(NotImplementedError, match="short-range"):
                TorchSimModel(model)


@pytest.mark.parametrize("values,error", [([119], IndexError), ([-1], IndexError), ([2], ValueError), ([1.], TypeError)])
def test_species_indices(variant_cases, values, error):
    from turbomace._hip_sim import species_indices

    model = load(variant_cases("embedding")[0][0])
    with pytest.raises(error):
        species_indices(model, torch.tensor(values))


@pytest.mark.hip
@pytest.mark.parametrize("precision,atol", [("fp64", 1e-9), ("fp32", 2e-5)], ids=["fp64", "fp32"])
def test_torchsim_on_amd(variant_cases, monkeypatch, precision, atol):
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    monkeypatch.setenv("TM_HIP_TORCHSIM", "1")
    program = variant_cases("embedding")[0][0]
    index = torch.cuda.current_device()
    with torch.cuda.stream(torch.cuda.Stream(device=index)):
        adapter = TorchSimModel(program, device=f"cuda:{index}", precision=precision, radial="spline",
                                skin=.5, per_atom_energies=True)
        assert adapter.tm.device == f"hip:{index}" and adapter.device == torch.device("cuda", index)
        fresh = TorchSimModel(load(program, radial="spline", precision=precision), skin=0., per_atom_energies=True)
        exercise(adapter, fresh, atol)
        with pytest.raises(ValueError, match="HIP TorchSimModel needs"):
            adapter(batch(torch.device("cpu")))
