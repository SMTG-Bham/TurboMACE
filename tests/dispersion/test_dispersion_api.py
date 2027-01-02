"""Configuration, metadata and additive correctness of integrated dispersion."""

from types import SimpleNamespace

import numpy as np
import pytest

from support.dispersion_helpers import periodic_water as _periodic_water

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
    ({"model": "d5", "method": "pbe"}, "model"),
    ({}, "method"),
    ({"method": "not-a-functional"}, "unknown"),
    ({"method": "pbe", "atm": 1}, "atm"),
    ({"method": "pbe", "skin": -0.1}, "skin"),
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
    monkeypatch.setattr(_core, "has_dispersion", False, raising=False)
    with pytest.raises(RuntimeError, match="without CUDA dispersion"):
        TurboMACE(None, device="cuda", dispersion=config)
    with pytest.raises(RuntimeError, match="without CUDA dispersion"):
        config.create_context(np.array([1, 1], dtype=np.int32))
    monkeypatch.setattr(_core, "has_host_dispersion", False, raising=False)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        TurboMACE(None, dispersion=config)
    with pytest.raises(RuntimeError, match="without dispersion support"):  # Metal adds the host correction
        TurboMACE(None, device="metal", dispersion=config)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        config.create_context(np.array([1, 1], dtype=np.int32), device="cpu")


@pytest.mark.parametrize("indices", [[0.5, 1.5], [-1, 0], [[0, 1]]])
def test_context_rejects_invalid_indices_before_native_conversion(monkeypatch, indices):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    calls = []
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: calls.append((a, kw)), raising=False)
    with pytest.raises(ValueError, match="indices must be"):
        Dispersion(method="pbe").create_context([1, 8], indices=indices)
    assert not calls


@pytest.mark.parametrize("device", [True, 0.5, -1, "gpu"])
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


@pytest.mark.parametrize("device", ["cpu", "hip:0"])
def test_molecules_require_cuda(device):
    # Treating the two atoms as one system would include a spurious pair interaction.
    with pytest.raises(ValueError, match="molecules.*CUDA"):
        Dispersion(method="pbe").create_context([1, 1], device, molecules=[0, 1, 2])


@pytest.mark.parametrize("first", [[], [0], [[0, 2]], [0, 1.7, 2], [1, 2], [0, 1], [0, 2, 1, 2],
                                   np.array([0, 2**32 + 1, 2], dtype=np.uint64)])
def test_molecule_boundaries_checked_before_native_conversion(monkeypatch, first):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: pytest.fail("invalid molecules"), raising=False)
    with pytest.raises(ValueError, match="molecules"):
        Dispersion(method="pbe").create_context([1, 1], molecules=first)


def test_molecule_boundaries_keep_empty_systems(monkeypatch):
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    monkeypatch.setattr(_core, "DispersionContext", lambda *a, **kw: kw["molecules"], raising=False)
    first = np.array([0, 1, 1, 2], dtype=np.uint32)
    assert Dispersion(method="pbe").create_context([1, 1], molecules=first) == [0, 1, 1, 2]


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
    monkeypatch.setenv("TM_D3_IMAGES", "0")  # a context per system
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


def test_contexts_of_an_fp32_model_take_single_pairs(monkeypatch):
    """D2, D3 and D4 beside a model that is not in fp64 ask for the terms of pairs and triangles in fp32."""
    monkeypatch.setenv("TM_D3_IMAGES", "0")  # a context per system
    made = lambda self, numbers, device, **kw: SimpleNamespace(single=kw.get("single_pairs", False), set_charge=lambda q: None)
    monkeypatch.setattr(Dispersion, "create_context", made)
    for form, single, expected in (("d3", True, True), ("d2", True, True), ("d4", True, True), ("d3", False, False)):
        state = _DispersionState(Dispersion(model=form, method="pbe"), [1, 8], 0, single=single)
        contexts, _, _ = state.prepare(np.array([0, 1]), np.array([0, 0]), 1, 1, np.eye(3), [True] * 3)
        assert [context.single for context in contexts] == [expected], (form, single)


def test_cuda_state_prefers_one_evaluator_for_the_batch(monkeypatch):
    """D3 without the three-body term takes one native evaluator, kept while the atoms are the same; a cell it refuses,
    another form of the correction or TM_D3_IMAGES=0 take a context per system."""
    class Batch:
        refuse = False
        max_atoms = staticmethod(lambda smallest: 2)
        supports = staticmethod(lambda parameters: parameters["s9"] == 0.0)

        def __init__(self, numbers, system, n_systems, parameters, device):
            self.numbers, self.system, self.checks = numbers.tolist(), system.tolist(), 0
            self.stats = {"systems": n_systems}

        def set_cells(self, cells, pbc):
            return not self.refuse and cells.shape == (self.stats["systems"], 3, 3) and pbc.shape == cells.shape[:2]

        def check(self):
            self.checks += 1

    monkeypatch.setattr(_core, "DispersionBatch", Batch, raising=False)
    monkeypatch.setattr(Dispersion, "create_context", lambda self, numbers, device, **kw: numbers.tolist())
    monkeypatch.delenv("TM_D3_IMAGES", raising=False)
    species, system, cells = np.array([0, 1, 1, 0]), np.array([1, 0, 1, 0]), np.eye(3)[None].repeat(2, axis=0)
    state = _DispersionState(Dispersion(method="pbe"), [1, 8], 0)
    contexts, _, _ = state.prepare(species, system, 2, 1, cells, [True] * 3)
    batch = state.batch
    assert contexts == [] and batch.numbers == [1, 8, 8, 1] and batch.system == [1, 0, 1, 0]
    assert state.stats == [{"systems": 2}]
    state.check()
    assert batch.checks == 1
    state.prepare(species, system, 2, 2, cells, [True] * 3)
    assert state.batch is batch
    monkeypatch.setattr(Batch, "refuse", True)
    contexts, _, _ = state.prepare(species, system, 2, 2, cells, [True] * 3)
    assert state.batch is None and contexts == [[8, 1], [1, 8]]
    state.check()  # contexts raise when they evaluate
    monkeypatch.setattr(Batch, "refuse", False)
    assert state.prepare(species, system, 2, 2, cells, [True] * 3)[0] == [] and state.batch is batch
    state.prepare(species[[0, 1, 1, 0]], system, 3, 3, np.eye(3)[None].repeat(3, axis=0), [True] * 3)
    assert state.batch is not batch and state.stats == [{"systems": 3}]
    state.prepare(np.zeros(3, dtype=int), np.zeros(3, dtype=int), 1, 4, np.eye(3), [True] * 3)
    assert state.batch is None  # a system larger than max_atoms
    for config, value in ((Dispersion(method="pbe", atm=True), "1"), (Dispersion(method="pbe"), "0")):
        monkeypatch.setenv("TM_D3_IMAGES", value)
        state = _DispersionState(config, [1, 8], 0)
        assert len(state.prepare(species, system, 2, 1, cells, [True] * 3)[0]) == 2 and state.batch is None


def test_cuda_state_takes_molecules_together(monkeypatch):
    """Systems without periodic axes share one context with D2, D4, zero damping and the three-body term. A periodic one,
    a single system, one that is too large or TM_D3_IMAGES=0 mean a context for each."""
    made = []

    class Context:
        largest_molecule = staticmethod(lambda model, device: 3 if model == "d4" else 4)

        def __init__(self, numbers, *args, indices=None, molecules=None, single_pairs=False, **kwargs):
            self.numbers, self.indices, self.molecules = numbers.tolist(), indices.tolist(), molecules
            self.single, self.charges, self.calls = single_pairs, [], []
            self.stats = {"evaluations": 7}
            made.append(self)

        def set_charges(self, charges):
            self.charges.append(charges)

        def set_charge(self, charge):
            pass

        def prepare_ptr(self, *args):
            self.calls.append(args)

        def compute_ptr(self, *args, prepared=False):
            self.calls.append((*args, prepared))

    monkeypatch.setattr(_core, "DispersionBatch", type("Batch", (), {"supports": staticmethod(lambda parameters: False)}),
                        raising=False)
    monkeypatch.setattr(_core, "DispersionContext", Context, raising=False)
    monkeypatch.setattr(_core, "has_dispersion", True, raising=False)
    monkeypatch.delenv("TM_D3_IMAGES", raising=False)
    species, system, cells = np.array([0, 1, 1, 0, 0]), np.array([1, 0, 1, 0, 1]), np.zeros((2, 3, 3))
    args = (species, system, 2)
    state = _DispersionState(Dispersion(model="d4", method="pbe"), [1, 8], 0, single=True)
    assert state.prepare(*args, 1, cells, [False] * 3, total_charges=[1, 0])[0] == [] and len(made) == 1
    context, batch = made[0], state.batch
    assert context.numbers == [8, 1, 1, 8, 1] and context.indices == [1, 3, 0, 2, 4] and context.molecules == [0, 2, 5]
    assert context.single and context.charges == [[1.0, 0.0]] and state.stats == [{"evaluations": 7}]
    batch.compute_ptr(1, 2, 3, 4, 5, 6)
    batch.compute_ptr(1, 2, 3, 4, 5, 6, **batch.prepare(1, 6))
    state.check()
    assert all(call[0] == 1 and not call[1].any() for call in context.calls)
    whole = ([False] * 3, 2, 3, 4, 5, 0, 6, True)
    assert [call[2:] for call in context.calls] == [(*whole, False), ([False] * 3, 6), (*whole, True)]
    state.prepare(*args, 2, cells, [False] * 3, total_charges=[1, 0])
    assert state.batch is batch and len(context.charges) == 1
    state.prepare(*args, 2, cells, [False] * 3, total_charges=[1, 2])
    assert state.batch is batch and context.charges[1:] == [[1.0, 2.0]]
    flags = np.array([[False] * 3, [True, False, False]])
    for version in (2, 3):  # the same atoms, and another graph
        contexts = state.prepare(*args, version, np.stack([np.eye(3)] * 2), flags, total_charges=[1, 2])[0]
        assert state.batch is None and [c.molecules for c in contexts] == [None, None]
    for form in ({"model": "d2"}, {"damping": "zero"}, {"atm": True}):
        state = _DispersionState(Dispersion(method="pbe", **form), [1, 8], 0)
        state.prepare(*args, 1, cells, [False] * 3)
        assert state.batch is not None and made[-1].molecules == [0, 2, 5] and made[-1].charges == []
    large = (np.zeros(5, dtype=int), np.array([0, 0, 0, 0, 1]), 2)
    for form, count in (({"atm": True}, None), ({"model": "d4"}, 2)):
        state = _DispersionState(Dispersion(method="pbe", **form), [1, 8], 0)
        contexts = state.prepare(*large, 1, cells, [False] * 3)[0]
        assert (state.batch is None) == (count is not None) and len(contexts) == (count or 0)
        assert len(state.prepare(species, np.zeros(5, dtype=int), 1, 2, cells[:1], [False] * 3)[0]) == 1
    monkeypatch.setenv("TM_D3_IMAGES", "0")
    state = _DispersionState(Dispersion(model="d4", method="pbe"), [1, 8], 0)
    assert len(state.prepare(*args, 1, cells, [False] * 3)[0]) == 2 and state.batch is None


def test_cuda_batch_replacement_releases_previous_evaluator_first(monkeypatch):
    """Only one batch fits. A new graph with the same atoms should still reuse it."""
    import weakref

    live = weakref.WeakSet()
    built = []

    class Batch:
        max_atoms = staticmethod(lambda smallest: 8)
        supports = staticmethod(lambda parameters: True)

        def __init__(self, numbers, system, n_systems, parameters, device):
            assert not live, "the previous batch still holds its device buffers"
            live.add(self)
            built.append(numbers.tolist())

        def set_cells(self, cells, pbc):
            return True

    monkeypatch.setattr(_core, "DispersionBatch", Batch, raising=False)
    monkeypatch.delenv("TM_D3_IMAGES", raising=False)
    state = _DispersionState(Dispersion(method="pbe"), [1, 8], 0)
    for version, species in enumerate(([0, 1], [0, 1], [1, 0])):
        state.prepare(np.array(species), np.array([0, 0]), 1, version, np.eye(3), [True] * 3)
        assert state.batch in live
    assert built == [[1, 8], [8, 1]]


def test_partial_charge_update_reapplies_previous_batch(monkeypatch):
    from types import SimpleNamespace

    def create(*args, **kwargs):
        context = SimpleNamespace(charge=kwargs["charge"])
        context.set_charge = lambda value: setattr(context, "charge", value)
        return context

    monkeypatch.setattr(Dispersion, "create_context", create)
    state = _DispersionState(Dispersion(model="d4", method="pbe"), [1], "cpu")
    args = (np.zeros(2, dtype=int), np.arange(2), 2, 7, np.zeros((2, 3, 3)), [False] * 3)
    ctx, _, _ = state.prepare(*args, total_charges=[0., -1.])

    def fail(value):
        raise RuntimeError("charge upload failed")

    with monkeypatch.context() as update:
        update.setattr(ctx[1], "set_charge", fail)
        with pytest.raises(RuntimeError, match="upload failed"):
            state.prepare(*args, total_charges=[.5, 1.])
    assert ctx[0].charge == .5
    retry, _, _ = state.prepare(*args, total_charges=[0., -1.])
    assert retry[0] is ctx[0] and [c.charge for c in retry] == [0., -1.]


def test_polar_charge_independent_d3_context(monkeypatch):
    created = []
    monkeypatch.setattr(Dispersion, "create_context", lambda *args, **kwargs: created.append(kwargs["charge"]))
    state = _DispersionState(Dispersion(model="d3", method="pbe"), [1], "cpu")
    for version, charge in [(7, .5), (7, 0.), (8, -2.)]:
        state.prepare(np.zeros(2, dtype=int), np.zeros(2, dtype=int), 1, version, np.eye(3), [False] * 3,
                      total_charges=[charge])
    assert created == [0.]


def _cuda_program(**kwargs):
    import torch
    if not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("native CUDA dispersion required")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model
    return export_model(make_model(**kwargs))


@pytest.fixture(scope="module")
def program():
    return _cuda_program()


@pytest.fixture(scope="module")
def small_program():
    return _cuda_program(hidden="4x0e+4x1o", max_ell=1, correlation=2)


@pytest.mark.cuda
@pytest.mark.parametrize("kind,precision", [("d3", "fp64"), ("d4", "fp32")])
def test_combined_outputs_equal_independent_native_correction(program, kind, precision):
    import torch
    from support.helpers import sample_structures
    from turbomace.neighbors import build_graph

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


@pytest.mark.cuda
def test_interleaved_batch_equals_independent_systems(program):
    import torch
    from support.helpers import sample_structures
    from turbomace import Graph, next_graph_version
    from turbomace.neighbors import build_graph

    first = sample_structures()[0].copy()
    first.pbc = False
    second = first.copy()
    second.positions += np.random.default_rng(341).normal(scale=0.03, size=second.positions.shape)
    config = Dispersion(model="d4", method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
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
    first.info["total_charge"], second.info["total_charge"] = -1.0, 1.0
    charged_refs = [reference_model.compute(at) for at in [first, second]]
    charged = combined.compute_graph(interleaved, cells=cells, pbc=pbcs, total_charges=[-1, 1])
    np.testing.assert_allclose(charged["energy"], [r["energy"] for r in charged_refs], atol=1e-9)
    np.testing.assert_allclose(charged["forces"], np.concatenate([r["forces"] for r in charged_refs])[order], atol=1e-9)


def _independent_corrected_result(base, config, atoms):
    result = base.compute(atoms, node_energy=True)
    correction = config.create_context(atoms.numbers, charge=config.charges_from_atoms([atoms])[0]).evaluate(
        atoms.positions, atoms.cell.array, atoms.pbc.tolist(), True, True, True)
    return {"energy": result["energy"] + correction["energy"],
            "forces": result["forces"] + correction["forces"],
            "stress": result["stress"] + correction["virial"] / atoms.get_volume(),
            "node_energy": result["node_energy"] + correction["node_energy"]}


@pytest.mark.cuda
def test_ase_combined_runtime_matches_independent_calculation(program):
    from turbomace.ase import TurboMACECalculator

    config = Dispersion(model="d4", method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    base = load(program, device="cuda")
    combined = load(program, device="cuda", dispersion=config)
    atoms = _periodic_water()
    atoms.calc = TurboMACECalculator(combined)
    for step in range(2):
        if step:
            # Change charge only: ASE's ordinary geometry cache would miss it.
            atoms.info["total_charge"] = 1.0
        expected = _independent_corrected_result(base, config, atoms)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_stress(voigt=False), expected["stress"], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(atoms.get_potential_energies(), expected["node_energy"], atol=1e-9, rtol=1e-9)


@pytest.mark.cuda
def test_torchsim_combined_runtime_matches_independent_calculation(program):
    import torch
    ts = pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    config = Dispersion(model="d4", method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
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
def test_combined_force_and_strain_derivatives_by_finite_difference(small_program):
    model = load(small_program, device="cuda", dispersion=Dispersion(
        model="d4", method="pbe", atm=True, cutoff={"cn": 6, "disp2": 8, "disp3": 6}))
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
def test_compute_torch_accepts_readonly_cells_and_broadcast_pbc(small_program):
    import torch
    from turbomace.neighbors import build_graph

    model = load(small_program, device="cuda", dispersion=Dispersion(
        method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6}))
    atoms = _periodic_water()
    graph, cells, pbcs = build_graph([atoms], model.r_max, model.species_of)
    expected = model.compute_graph(graph, cells=cells, pbc=pbcs, node_energy=True)
    readonly_cells = np.asarray(cells, dtype=np.float64)
    readonly_cells.flags.writeable = False
    # Broadcast [3] -> [1, 3] produces a read-only contiguous view, so both
    # metadata arrays must be accepted without requiring mutable storage.
    flags = [True] * 3
    tensor = lambda value, dtype: torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device="cuda")
    args = [tensor(value, torch.int32) for value in (graph.species, graph.system, graph.sender, graph.receiver)]
    actual = model.compute_torch(tensor(graph.positions, torch.float64), *args,
                                 tensor(graph.shifts, torch.float64), 1,
                                 cells=readonly_cells, pbc=flags, node_energy=True)
    for name in ("energy", "forces", "dE_dstrain", "node_energy"):
        np.testing.assert_allclose(actual[name].cpu().numpy(), expected[name], atol=1e-9, rtol=1e-9)
