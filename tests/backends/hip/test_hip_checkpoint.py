"""Native AMD checkpoint replay acceptance; no CPU stand-in for execution."""
from importlib import import_module

import numpy as np
import pytest


pytestmark = pytest.mark.hip


@pytest.fixture(scope="module")
def hip_native():
    try:
        backend = import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("the optional HIP extension was not built")
        raise
    if backend.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    assert hasattr(backend.HipEngine, "checkpointing"), "rebuild HIP with checkpoint controls"
    return backend


def same(expected, actual):
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_checkpoint_all_variants_outputs_repeats_and_release(hip_native, variant_cases, precision, radial):
    from support.helpers import assert_spline_tables_used
    from support.model_cases import VARIANTS
    from turbomace import Graph, load

    for name in VARIANTS:
        for program, oracle in variant_cases(name, reference_forces=True):
            model = load(program, device="hip", precision=precision, radial=radial,
                         spline_tol=1e-10 if precision == "fp64" else 1e-7,
                         spline_mem_budget=1536 << 20)
            engine = model.engine
            assert not engine.checkpointing and engine.auto_checkpoint == 0
            sender, receiver = oracle["edge_index"]
            shifts = np.einsum("ei,eij->ej", oracle["unit_shifts"], oracle["cell"][oracle["batch"][sender]])
            graph = Graph(positions=oracle["positions"], species=oracle["species"].astype(np.int32),
                          system=oracle["batch"].astype(np.int32), sender=sender.astype(np.int32),
                          receiver=receiver.astype(np.int32), shifts=shifts,
                          n_systems=oracle["n_systems"], version=31)

            def compute():
                return model.compute_graph(graph, features=oracle.get("features"), node_energy=True)

            reference = compute()
            assert not engine.checkpoint_active
            if radial == "spline":
                assert_spline_tables_used(model)
            engine.checkpointing = True
            try:
                actual = compute()
                assert engine.checkpoint_active
                same(reference, actual)
                same(actual, compute())
                engine.release_workspace()
                same(actual, compute())
                engine.checkpointing = False
                engine.auto_checkpoint = 1
                same(actual, compute())
                assert engine.checkpoint_active
                engine.auto_checkpoint = 0
                same(reference, compute())
                assert not engine.checkpoint_active
            except AssertionError as error:
                raise AssertionError(f"HIP checkpoint {name}/{precision}/{radial}: {error}") from error


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
@pytest.mark.parametrize("forces,virial,node_energy", [(False, False, True), (True, False, False),
                                                     (False, True, True), (True, True, True)])
def test_checkpoint_optional_outputs_and_controls(hip_native, variant_cases, precision, radial,
                                                 forces, virial, node_energy):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    for variant in ("residual", "density", "nonlinear", "att"):
        program, _ = variant_cases(variant)[0]
        model = load(program, device="hip", precision=precision, radial=radial,
                     spline_tol=1e-10, spline_mem_budget=1536 << 20)
        graph, _, _ = build_graph(sample_structures(), model.r_max, model.species_of)
        options = dict(forces=forces, virial=virial, node_energy=node_energy)
        baseline = model.compute_graph(graph, **options)
        model.engine.checkpointing = True
        same(baseline, model.compute_graph(graph, **options))
        model.engine.checkpointing = False
        model.engine.auto_checkpoint = 1
        same(baseline, model.compute_graph(graph, **options))
        assert model.engine.checkpoint_active == (forces or virial)
        model.engine.auto_checkpoint = -1
        same(baseline, model.compute_graph(graph, **options))
        # These tiny fixtures fit comfortably on the qualification GPU.
        assert not model.engine.checkpoint_active
        for invalid in (-2, 2):
            with pytest.raises(ValueError, match="auto_checkpoint"):
                model.engine.auto_checkpoint = invalid
        assert model.engine.auto_checkpoint == -1


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_checkpoint_reduces_live_and_allocated_arena(hip_native, variant_cases, precision, radial):
    from turbomace import load
    from turbomace._testing import bulk_structures
    from turbomace.neighbors import build_graph

    program, _ = variant_cases("three_layers")[0]
    model = load(program, device="hip", precision=precision, radial=radial, spline_tol=1e-10)
    atoms = bulk_structures(512, 1, program.meta["atomic_numbers"], seed=19)
    graph, _, _ = build_graph(atoms, model.r_max, model.species_of)
    baseline = model.compute_graph(graph, node_energy=True)
    before = model.engine.memory_report()
    model.engine.release_workspace()
    model.engine.checkpointing = True
    same(baseline, model.compute_graph(graph, node_energy=True))
    after = model.engine.memory_report()
    assert 0 < after["node_arena_used"] < before["node_arena_used"]
    assert after["node_values"] < before["node_values"]
    model.engine.checkpointing = False
    same(baseline, model.compute_graph(graph, node_energy=True))
