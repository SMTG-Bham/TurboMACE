"""Configuration, metadata and additive correctness of integrated dispersion."""

import numpy as np
import pytest

from turbomace import Dispersion, load
from turbomace import _core
from turbomace.dispersion import _DispersionState


def test_pinned_method_resolution_and_cutoff_units():
    d3 = Dispersion(model="d3", method="P-BE", cutoff={"disp2": 8.0})
    p = d3.resolved_parameters
    assert (p["s6"], p["s8"], p["a1"], p["a2"], p["s9"]) == (1.0, 0.7875, 0.4289, 4.4407, 0.0)
    assert p["cutoff_disp2"] == pytest.approx(8.0 / 0.5291772105638411)
    d4 = Dispersion(model="d4", method="PBE/def2-TZVP")
    q = d4.resolved_parameters
    assert (q["s8"], q["a1"], q["a2"], q["s9"]) == (0.95948085, 0.38574991, 4.80688534, 1.0)
    assert Dispersion(model="d4", method="pbe", atm=False).resolved_parameters["s9"] == 0
    p["s8"] = 900
    assert d3.resolved_parameters["s8"] == 0.7875


@pytest.mark.parametrize("kwargs,match", [
    ({"model": "d2", "method": "pbe"}, "model"),
    ({}, "method"),
    ({"method": "not-a-functional"}, "unknown"),
    ({"method": "pbe", "atm": 1}, "atm"),
    ({"method": "pbe", "skin": -0.1}, "skin"),
    ({"method": "pbe", "skin": np.nan}, "skin"),
    ({"method": "pbe", "cutoff": {"cn": 0}}, "positive"),
    ({"method": "pbe", "cutoff": {"typo": 5}}, "cutoff"),
    ({"method": "pbe", "charge": 0}, "D4"),
    ({"model": "d4", "method": "pbe", "charge": np.inf}, "charge"),
    ({"method": "pbe", "parameters": {}}, "either"),
])
def test_invalid_dispersion_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Dispersion(**kwargs)


def test_explicit_parameters_are_copied_and_validated():
    params = {"s6": 1, "s8": 0.5, "a1": 0.4, "a2": 4, "s9": 0, "alp": 14}
    config = Dispersion(parameters=params)
    params["s8"] = 10
    assert config.resolved_parameters["s8"] == 0.5
    with pytest.raises(ValueError, match="exactly"):
        Dispersion(parameters={"s6": 1})
    with pytest.raises(ValueError, match="positive"):
        Dispersion(parameters={**params, "alp": 0})


def test_dispersion_backend_and_native_support(monkeypatch):
    from turbomace.model import TurboMACE
    config = Dispersion(method="pbe")
    with pytest.raises(ValueError, match="Metal backend"):
        TurboMACE(None, device="metal", dispersion=config)
    monkeypatch.setattr(_core, "has_dispersion", False, raising=False)
    with pytest.raises(RuntimeError, match="without CUDA dispersion"):
        TurboMACE(None, device="cuda", dispersion=config)
    with pytest.raises(RuntimeError, match="without CUDA dispersion"):
        config.create_context(np.array([1, 1], dtype=np.int32))
    monkeypatch.setattr(_core, "has_host_dispersion", False, raising=False)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        TurboMACE(None, dispersion=config)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        config.create_context(np.array([1, 1], dtype=np.int32), device="cpu")


@pytest.mark.parametrize("indices", [
    [0.0, 1.0], [0.5, 1.5], [np.nan, 1.0], [False, True],
    [0, 2**32], [-1, 0], [0], [[0, 1]],
])
def test_context_rejects_invalid_indices_before_native_conversion(monkeypatch, indices):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    calls = []
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: calls.append((a, kw)), raising=False)
    with pytest.raises(ValueError, match="indices must be"):
        Dispersion(method="pbe").create_context([1, 8], indices=indices)
    assert not calls


@pytest.mark.parametrize("device", [True, np.bool_(False), 0.0, 0.5, np.nan, -1, 2**32])
def test_context_rejects_invalid_device_before_native_conversion(monkeypatch, device):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    calls = []
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: calls.append((a, kw)), raising=False)
    with pytest.raises(ValueError, match="device must be"):
        Dispersion(method="pbe").create_context([1, 8], device=device)
    assert not calls


def test_context_converts_valid_integer_indices_without_changing_values(monkeypatch):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    calls = []
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: calls.append((a, kw)), raising=False)
    Dispersion(method="pbe").create_context([1, 8], device=np.int64(2),
                                          indices=np.array([1, 2**31 - 1], dtype=np.uint64))
    args, kwargs = calls[0]
    assert args[3] == 2
    assert kwargs["indices"].dtype == np.int32
    np.testing.assert_array_equal(kwargs["indices"], [1, 2**31 - 1])


def test_charge_contract_uses_atoms_info_and_rejects_conflicts():
    from ase import Atoms
    at = Atoms("HH", positions=[[0, 0, 0], [0, 0, 1]])
    at.set_initial_charges([1, 1])
    d4 = Dispersion(model="d4", method="pbe")
    np.testing.assert_array_equal(d4.charges_from_atoms([at]), [0])
    at.info["charge"] = -1.0
    np.testing.assert_array_equal(d4.charges_from_atoms([at]), [-1])
    at.info["total_charge"] = 0.5
    np.testing.assert_array_equal(d4.charges_from_atoms([at]), [0.5])
    with pytest.raises(ValueError, match="conflict"):
        Dispersion(model="d4", method="pbe", charge=0).charges_from_atoms([at])
    with pytest.raises(ValueError, match="one value per system"):
        d4.total_charges(2, [0])
    with pytest.raises(ValueError, match="finite"):
        d4.total_charges(1, [np.nan])


def test_ase_invalidates_d4_charge_without_a_model_embedding():
    from ase import Atoms
    from types import SimpleNamespace
    from turbomace.ase import TurboMACECalculator
    from turbomace.model import TurboMACE
    # Exercise ASE cache invalidation independently of CUDA availability.
    model = object.__new__(TurboMACE)
    model.program = SimpleNamespace(meta={})
    model.radial, model.spline_tol = "spline", 1e-7
    model.device, model.r_max = "cuda:0", 5.0
    model.dispersion = Dispersion(model="d4", method="pbe")
    calc = TurboMACECalculator(model)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    calc.atoms = atoms.copy()
    calc._dispersion_charge_state = np.array([0.0])
    assert "dispersion_charge" not in calc.check_state(atoms)
    atoms.info["total_charge"] = 1
    assert "dispersion_charge" in calc.check_state(atoms)


def test_batch_contexts_preserve_interleaved_systems_and_update_charge(monkeypatch):
    class Context:
        def __init__(self, numbers, model, parameters, device, skin, charge, ewald, indices=None):
            self.numbers, self.indices = numbers.copy(), indices.copy()
            self.charge = charge
        def set_charge(self, value):
            self.charge = value
        @property
        def stats(self):
            return {"n_atoms": len(self.numbers)}
    monkeypatch.setattr(_core, "DispersionContext", Context, raising=False)
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    config = Dispersion(model="d4", method="pbe")
    state = _DispersionState(config, [1, 8], 0)
    species = np.array([0, 1, 1, 0], dtype=np.int32)
    system = np.array([1, 0, 1, 0], dtype=np.int32)
    cells = np.repeat(np.eye(3)[None], 2, axis=0)
    contexts, _, _ = state.prepare(species, system, 2, 100, cells, [False] * 3,
                                    total_charges=[0, 1])
    np.testing.assert_array_equal(contexts[0].indices, [1, 3])
    np.testing.assert_array_equal(contexts[1].indices, [0, 2])
    np.testing.assert_array_equal(contexts[0].numbers, [8, 1])
    reused, _, _ = state.prepare(species, system, 2, 101, cells, [False] * 3,
                                total_charges=[-1, 0])
    assert reused[0] is contexts[0] and reused[1] is contexts[1]
    assert [context.charge for context in reused] == [-1, 0]
    assert state.stats == [{"n_atoms": 2}, {"n_atoms": 2}]
    with pytest.raises(ValueError, match="requires cells and pbc"):
        state.prepare(species, system, 2, 100, None, None)
    with pytest.raises(ValueError, match="partial PBC"):
        state.prepare(species, system, 2, 100, cells, [True, False, False])
    with pytest.raises(ValueError, match="disagree"):
        state.prepare(species, system, 2, 102, cells, [False] * 3,
                      atomic_numbers=[1, 1, 1, 1])
    with pytest.raises(ValueError, match="disagree"):
        state.prepare(species, system, 2, 101, cells, [False] * 3,
                      atomic_numbers=[1, 1, 1, 1])
    changed = species.copy()
    changed[1] = 0
    refreshed, _, _ = state.prepare(changed, system, 2, 103, cells, [False] * 3,
                                   total_charges=[-1, 0])
    assert refreshed[0] is not reused[0]
    assert refreshed[0].charge == -1
    assert refreshed[1] is reused[1]


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_combined_outputs_equal_independent_native_correction(kind, precision):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    program = export_model(make_model())
    atoms = sample_structures()[0].copy()
    atoms.pbc = False
    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    base = load(program, device="cuda", precision=precision)
    combined = load(program, device="cuda", precision=precision, dispersion=config)
    graph, cells, pbcs = build_graph([atoms], base.r_max, base.species_of)
    reference = base.compute_graph(graph, node_energy=True)
    correction = config.create_context(atoms.numbers).evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    actual = combined.compute_graph(graph, node_energy=True, cells=cells, pbc=pbcs)
    np.testing.assert_allclose(actual["energy"], reference["energy"] + correction["energy"], atol=1e-9)
    np.testing.assert_allclose(actual["forces"], reference["forces"] + correction["forces"], atol=1e-9)
    np.testing.assert_allclose(actual["dE_dstrain"], reference["dE_dstrain"] + correction["virial"], atol=1e-9)
    np.testing.assert_allclose(actual["node_energy"], reference["node_energy"] + correction["node_energy"], atol=1e-9)
    np.testing.assert_allclose(actual["node_energy"].sum(), actual["energy"].sum(), atol=1e-9)
    with pytest.raises(ValueError, match="requires cells and pbc"):
        combined.compute_graph(graph)
    from turbomace.torch_op import energy
    tensor = lambda value, dtype: torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device="cuda")
    positions = tensor(graph.positions, torch.float64).requires_grad_(True)
    args = [tensor(value, torch.int32) for value in (graph.species, graph.system, graph.sender, graph.receiver)]
    values = energy(combined, positions, *args, tensor(graph.shifts, torch.float64), 1,
                    cells=cells, pbc=pbcs)
    gradient, = torch.autograd.grad(values.sum(), positions)
    np.testing.assert_allclose(gradient.cpu().numpy(), -actual["forces"], atol=1e-9)


def test_energy_op_rejects_cell_and_charge_gradients():
    import torch
    from turbomace.torch_op import energy
    for name in ("cells", "total_charges"):
        with pytest.raises(ValueError, match=f"gradients with respect to {name}"):
            energy(None, None, None, None, None, None, None, 1,
                   **{name: torch.ones(1, requires_grad=True)})


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_interleaved_batch_equals_independent_systems(kind):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from helpers import make_model, sample_structures
    from turbomace import Graph, next_graph_version
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    program = export_model(make_model())
    first = sample_structures()[0].copy()
    first.pbc = False
    second = first.copy()
    second.positions += np.random.default_rng(341).normal(scale=0.03, size=second.positions.shape)
    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    combined = load(program, device="cuda", dispersion=config)
    reference_model = load(program, device="cuda", dispersion=config)
    graph, cells, pbcs = build_graph([first, second], combined.r_max, combined.species_of)
    n = len(first)
    order = np.stack([np.arange(n), np.arange(n, 2 * n)], axis=1).reshape(-1)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    interleaved = Graph(graph.positions[order], graph.species[order], graph.system[order],
                        inverse[graph.sender].astype(np.int32), inverse[graph.receiver].astype(np.int32),
                        graph.shifts, 2, next_graph_version())
    refs = [reference_model.compute(at, node_energy=True) for at in [first, second]]
    with torch.cuda.stream(torch.cuda.Stream()):
        actual = combined.compute_graph(interleaved, node_energy=True, cells=cells, pbc=pbcs)
    np.testing.assert_allclose(actual["energy"], [r["energy"] for r in refs], atol=1e-9)
    np.testing.assert_allclose(actual["forces"], np.concatenate([r["forces"] for r in refs])[order], atol=1e-9)
    np.testing.assert_allclose(actual["node_energy"], np.concatenate([r["node_energy"] for r in refs])[order], atol=1e-9)
    if kind == "d4":
        first.info["total_charge"], second.info["total_charge"] = -1.0, 1.0
        charged_refs = [reference_model.compute(at) for at in [first, second]]
        charged = combined.compute_graph(interleaved, cells=cells, pbc=pbcs, total_charges=[-1, 1])
        np.testing.assert_allclose(charged["energy"], [r["energy"] for r in charged_refs], atol=1e-9)
        np.testing.assert_allclose(charged["forces"], np.concatenate([r["forces"] for r in charged_refs])[order], atol=1e-9)


def _periodic_water():
    from ase import Atoms
    return Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
                 cell=[12, 12, 12], pbc=True)


def _independent_corrected_result(base, config, atoms):
    result = base.compute(atoms, node_energy=True)
    charge = None if config.model == "d3" else config.charges_from_atoms([atoms])[0]
    correction = config.create_context(atoms.numbers, charge=charge).evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    return {"energy": result["energy"] + correction["energy"],
            "forces": result["forces"] + correction["forces"],
            "stress": result["stress"] + correction["virial"] / atoms.get_volume(),
            "node_energy": result["node_energy"] + correction["node_energy"]}


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_ase_combined_runtime_matches_independent_calculation(kind):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from helpers import make_model
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model

    program = export_model(make_model())
    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    base = load(program, device="cuda")
    combined = load(program, device="cuda", dispersion=config)
    atoms = _periodic_water()
    atoms.calc = TurboMACECalculator(combined)
    for step in range(2):
        if step:
            if kind == "d4":
                # Change charge only: ASE's ordinary geometry cache would miss it.
                atoms.info["total_charge"] = 1.0
            else:
                atoms.positions[1, 0] += 0.01
        expected = _independent_corrected_result(base, config, atoms)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_stress(voigt=False), expected["stress"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_potential_energies(), expected["node_energy"], atol=1e-9, rtol=1e-9)


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_torchsim_combined_runtime_matches_independent_calculation(kind):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    ts = pytest.importorskip("torch_sim")
    from helpers import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.torchsim import TorchSimModel

    program = export_model(make_model())
    config = Dispersion(model=kind, method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    base = load(program, device="cuda")
    combined = load(program, device="cuda", dispersion=config)
    adapter = TorchSimModel(combined, skin=0.5)
    atoms = [_periodic_water(), _periodic_water()]
    atoms[1].positions[2, 1] += 0.02
    state = ts.io.atoms_to_state(atoms, device=torch.device("cuda"), dtype=torch.float64)
    previous_version = None
    for step in range(2):
        if step:
            displacement = np.zeros_like(state.positions.cpu().numpy())
            displacement[1, 0] = 0.01
            state.positions.add_(torch.as_tensor(displacement, device="cuda"))
            atoms[0].positions[1, 0] += 0.01
        if kind == "d4":
            values = [0.0, float(step)]
            state.charge = torch.tensor(values, dtype=torch.float64, device="cuda")
            for at, value in zip(atoms, values):
                at.info["total_charge"] = value
        expected = [_independent_corrected_result(base, config, at) for at in atoms]
        result = adapter(state)
        np.testing.assert_allclose(result["energy"].cpu().numpy(), [item["energy"] for item in expected], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(result["forces"].cpu().numpy(), np.concatenate([item["forces"] for item in expected]), atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(result["stress"].cpu().numpy(), [item["stress"] for item in expected], atol=1e-9, rtol=1e-9)
        if previous_version is not None:
            assert adapter._cache["version"] == previous_version
        previous_version = adapter._cache["version"]


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_combined_force_and_strain_derivatives_by_finite_difference(kind):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from helpers import make_model
    from turbomace.export.mace_export import export_model

    program = export_model(make_model(hidden="4x0e+4x1o", max_ell=1, correlation=2))
    model = load(program, device="cuda", dispersion=Dispersion(
        model=kind, method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6}))
    atoms = _periodic_water()
    reference = model.compute(atoms)
    step = 1e-5
    for atom, axis in ((1, 0), (2, 1)):
        energies = []
        for sign in (-1, 1):
            displaced = atoms.copy()
            displaced.positions[atom, axis] += sign * step
            energies.append(model.compute(displaced, forces=False, stress=False)["energy"])
        derivative = (energies[1] - energies[0]) / (2 * step)
        np.testing.assert_allclose(derivative, -reference["forces"][atom, axis], atol=1e-5, rtol=1e-5)
    strain_modes = (np.diag([1.0, 0, 0]), np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]))
    virial = reference["stress"] * atoms.get_volume()
    for mode in strain_modes:
        energies = []
        for sign in (-1, 1):
            deformed = atoms.copy()
            deformation = np.eye(3) + sign * step * mode
            deformed.set_cell(atoms.cell.array @ deformation, scale_atoms=True)
            energies.append(model.compute(deformed, forces=False, stress=False)["energy"])
        derivative = (energies[1] - energies[0]) / (2 * step)
        np.testing.assert_allclose(derivative, np.sum(virial * mode), atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize("periodic", [False, True])
def test_compute_torch_accepts_readonly_cells_and_broadcast_pbc(periodic):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from helpers import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    program = export_model(make_model(hidden="4x0e+4x1o", max_ell=1, correlation=2))
    model = load(program, device="cuda", dispersion=Dispersion(
        method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6}))
    atoms = _periodic_water()
    atoms.pbc = periodic
    graph, cells, pbcs = build_graph([atoms], model.r_max, model.species_of)
    expected = model.compute_graph(graph, cells=cells, pbc=pbcs, node_energy=True)
    readonly_cells = np.asarray(cells, dtype=np.float64)
    readonly_cells.flags.writeable = False
    # Broadcast [3] -> [1, 3] produces a read-only contiguous view, so both
    # metadata arrays must be accepted without requiring mutable storage.
    flags = [periodic] * 3
    tensor = lambda value, dtype: torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device="cuda")
    args = [tensor(value, torch.int32) for value in (graph.species, graph.system, graph.sender, graph.receiver)]
    actual = model.compute_torch(tensor(graph.positions, torch.float64), *args,
                                 tensor(graph.shifts, torch.float64), 1,
                                 cells=readonly_cells, pbc=flags, node_energy=True)
    for name in ("energy", "forces", "dE_dstrain", "node_energy"):
        np.testing.assert_allclose(actual[name].cpu().numpy(), expected[name], atol=1e-9, rtol=1e-9)
