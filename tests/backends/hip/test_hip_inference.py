"""AMD hardware acceptance for generic HIP inference; never emulated on the CPU."""

from contextlib import nullcontext
from importlib import import_module
import json
import os
from pathlib import Path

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
    assert backend.has_inference, "rebuild the HIP extension to include inference"
    if backend.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    return backend


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_experimental_generated_add(hip_native, variant_cases, monkeypatch, tmp_path, precision):
    """Actual engine integration; a cache hit alone cannot satisfy this test."""
    from support.helpers import sample_structures
    from turbomace import load

    provider = os.environ.get("TM_HIP_RTC_LIBRARY")
    if not provider:
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY to qualify optional generated add")
    assert Path(provider).is_absolute()
    program, _ = variant_cases("residual")[0]
    structures = sample_structures()
    monkeypatch.setenv("TM_HIP_RTC_ADD", "0")
    generic = load(program, device="hip", precision=precision)
    expected = generic.compute(structures, node_energy=True)
    monkeypatch.setenv("TM_HIP_RTC_ADD", "1")
    monkeypatch.delenv("TM_JIT", raising=False)
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    first = load(program, device="hip", precision=precision)
    for selection in (structures, structures[:1], structures):
        actual = first.compute(selection, node_energy=True)
        reference = generic.compute(selection, node_energy=True)
        for key in reference:
            np.testing.assert_array_equal(actual[key], reference[key])
    stats = first.engine.memory_report()
    assert stats["rtc_add_preparations"] > 0 and stats["rtc_add_launches"] > 0
    assert stats["rtc_add_fallbacks"] == 0
    warm = load(program, device="hip", precision=precision)
    actual = warm.compute(structures, node_energy=True)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    stats = warm.engine.memory_report()
    assert stats["rtc_add_cache_hits"] == stats["rtc_add_preparations"] > 0
    assert stats["rtc_add_launches"] > 0
    monkeypatch.setenv("TM_JIT", "0")
    disabled = load(program, device="hip", precision=precision)
    actual = disabled.compute(structures, node_energy=True)
    assert disabled.engine.memory_report()["rtc_add_launches"] == 0
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_experimental_add_unavailable_provider_uses_generic(hip_native, variant_cases, monkeypatch, tmp_path):
    from support.helpers import sample_structures
    from turbomace import load

    program, _ = variant_cases("residual")[0]
    structures = sample_structures()
    monkeypatch.setenv("TM_HIP_RTC_ADD", "0")
    expected = load(program, device="hip").compute(structures, node_energy=True)
    monkeypatch.setenv("TM_HIP_RTC_ADD", "1")
    monkeypatch.delenv("TM_JIT", raising=False)
    monkeypatch.setenv("TM_HIP_RTC_LIBRARY", str(tmp_path / "missing.so"))
    model = load(program, device="hip")
    for _ in range(2):
        actual = model.compute(structures, node_energy=True)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    assert model.engine.memory_report()["rtc_add_launches"] == 0
    assert sum("HIPRTC add uses generic fallback" in notice for notice in model.engine.notices) == 1


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("nodes", [1, 2])
def test_experimental_generated_symcon(hip_native, variant_cases, monkeypatch, tmp_path, precision, nodes):
    """Use three fresh engines and exercise element-table changes and workspace release."""
    from support.helpers import sample_structures
    from turbomace import load

    provider = os.environ.get("TM_HIP_RTC_LIBRARY")
    if not provider:
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY for generated symmetric contractions")
    assert Path(provider).is_absolute()
    program, _ = variant_cases("residual")[0]
    structures = sample_structures()
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TM_HIP_RTC_ADD", "0")
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.delenv("TM_SYMCON_JIT_PART", raising=False)
    monkeypatch.setenv("TM_HIP_SYMCON_NODES", str(nodes))
    reference = []
    for mode in ("walk", "block", "rtc"):
        monkeypatch.setenv("TM_SYMCON_DFS", "0" if mode == "block" else "1")
        monkeypatch.setenv("TM_HIP_RTC_SYMCON", "1" if mode == "rtc" else "0")
        model = load(program, device="hip", precision=precision, radial="exact")
        for i, atoms in enumerate((structures[:1], structures, structures[-1:], structures)):
            actual = model.compute(atoms, node_energy=True)
            model.engine.release_workspace()
            repeated = model.compute(atoms, node_energy=True)
            if mode == "walk":
                reference.append(actual)
            for key, values in actual.items():
                np.testing.assert_array_equal(values, repeated[key])
                tolerance = 1e-9 if precision == "fp64" else 2e-5
                np.testing.assert_allclose(values, reference[i][key], rtol=tolerance, atol=tolerance)
        stats = model.engine.memory_report()
        assert stats["rtc_symcon_fallbacks"] == 0
        assert (stats["rtc_symcon_launches"] > 0) == (mode == "rtc")
        assert (stats["rtc_symcon_preparations"] > 0) == (mode == "rtc")
        assert stats["rtc_symcon_nodes"] == (nodes if mode == "rtc" else 0)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline", "exact"])
def test_generated_convolution_modes(hip_native, variant_cases, monkeypatch, tmp_path, precision, radial):
    from support.helpers import sample_structures
    from turbomace import load

    if not os.environ.get("TM_HIP_RTC_LIBRARY"):
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY for generated convolution")
    program, _ = variant_cases("residual")[0]
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.setenv("TM_HIP_CONV_GHBUF", "0")
    structures = sample_structures()
    reference = []
    for fwd, recv in ((False, False), (True, False), (False, True), (True, True)):
        monkeypatch.setenv("TM_HIP_RTC_CONV_FWD", str(int(fwd)))
        monkeypatch.setenv("TM_HIP_RTC_CONV_RECV", str(int(recv)))
        model = load(program, device="hip", precision=precision, radial=radial)
        for i, atoms in enumerate((structures[-1:], structures, structures[:1])):
            actual = model.compute(atoms, node_energy=True)
            model.engine.release_workspace()
            repeat = model.compute(atoms, node_energy=True)
            if not fwd and not recv:
                reference.append(actual)
            for key, values in actual.items():
                np.testing.assert_array_equal(values, repeat[key])
                tolerance = 1e-9 if precision == "fp64" else 2e-5
                np.testing.assert_allclose(values, reference[i][key], rtol=tolerance, atol=tolerance)
        stats = model.engine.memory_report()
        for stage, enabled in (("fwd", fwd), ("recv", recv)):
            assert stats[f"rtc_conv_{stage}_fallbacks"] == 0
            assert (stats[f"rtc_conv_{stage}_launches"] > 0) == enabled
            assert (stats[f"hip_conv_{stage}_generic"] == 0) == enabled
            assert (stats[f"hip_conv_{stage}_parts"] > 0) == enabled


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline", "exact"])
def test_generated_convolution_locations(hip_native, variant_cases, monkeypatch, tmp_path, precision, radial):
    from support.helpers import sample_structures
    from turbomace import load, next_graph_version
    from turbomace.neighbors import build_graph

    if not os.environ.get("TM_HIP_RTC_LIBRARY"):
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY for generated convolution")
    program, _ = variant_cases("residual")[0]
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.setenv("TM_HIP_RTC_CONV_FWD", "1")
    monkeypatch.setenv("TM_HIP_RTC_CONV_RECV", "1")
    monkeypatch.setenv("TM_HIP_CONV_GHBUF", "0")
    reference = []
    for mode in ("direct", "cached", "pressure"):
        monkeypatch.setenv("TM_HIP_CONV_LOC", "0" if mode == "direct" else "1")
        monkeypatch.setenv("TM_HIP_CONV_LOC_BYTES", "1" if mode == "pressure" else str(1 << 20))
        model = load(program, device="hip", precision=precision, radial=radial)
        cutoff = model.r_max
        atoms = sample_structures()[-1]
        atoms.positions[1] = [cutoff, 0., 0.]
        graph, _, _ = build_graph([atoms], cutoff + .25, model.species_of)
        graph.version = next_graph_version()
        for i, distance in enumerate((cutoff - .1, np.nextafter(cutoff, 0.), cutoff,
                                      np.nextafter(cutoff, np.inf), cutoff - .2)):
            graph.positions[1, 0] = distance
            before = model.engine.memory_report()
            actual = model.compute_graph(graph, node_energy=True)
            stats = model.engine.memory_report()
            repeat = model.compute_graph(graph, node_energy=True)
            if mode == "direct":
                reference.append(actual)
            for key, values in actual.items():
                np.testing.assert_array_equal(values, repeat[key])
                tolerance = 1e-9 if precision == "fp64" else 2e-5
                np.testing.assert_allclose(values, reference[i][key], rtol=tolerance, atol=tolerance)
            assert stats["rtc_conv_fwd_fallbacks"] == stats["rtc_conv_recv_fallbacks"] == 0
            fills = stats["hip_loc_fills"] - before["hip_loc_fills"]
            hits = stats["hip_loc_hits"] - before["hip_loc_hits"]
            if mode == "cached" and radial == "spline":
                assert fills == 1 and hits == 2 * stats["hip_conv_ops"] - 1
                assert stats["conv_spline_loc"] == len(graph.sender) * (12 if precision == "fp32" else 20)
                assert stats["hip_loc_refusals"] == 0
            else:
                assert not (fills or hits or stats["conv_spline_loc"])
                if mode != "direct":
                    assert stats["hip_loc_refusals"] > before["hip_loc_refusals"]
        model.engine.release_workspace()
        assert model.engine.memory_report()["conv_spline_loc"] == 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline", "exact"])
def test_reverse_convolution_gradients(hip_native, variant_cases, monkeypatch, tmp_path, precision, radial):
    from copy import deepcopy

    from support.helpers import sample_structures
    from turbomace import load, next_graph_version
    from turbomace.neighbors import build_graph

    if not os.environ.get("TM_HIP_RTC_LIBRARY"):
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY for reverse-edge receivers")
    program, _ = variant_cases("residual")[0]
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    for switch in ("TM_JIT", "TM_HIP_RTC_CONV_FWD", "TM_HIP_RTC_CONV_RECV"):
        monkeypatch.setenv(switch, "1")
    for switch in ("TM_HIP_CONV_LOC", "TM_HIP_CONV_GHBUF", "TM_HIP_EXPERIMENTAL_GRAPH"):
        monkeypatch.setenv(switch, "0")
    monkeypatch.setenv("TM_HIP_CONV_TERMS", "32")
    reference = []
    for reverse in (False, True):
        monkeypatch.setenv("TM_HIP_CONV_REVERSE", str(int(reverse)))
        model = load(program, device="hip", precision=precision, radial=radial)
        # Include periodic self images, mixed species, batches and an isolated atom.
        graph, _, _ = build_graph(sample_structures(), model.r_max, model.species_of)
        graph.version = next_graph_version()
        asymmetric = deepcopy(graph)
        asymmetric.shifts[0, 0] += .01
        resized = deepcopy(graph)
        resized.shifts *= 1.01  # Shift values are live under the same topology version.
        cases = [(graph, True), (asymmetric, False), (resized, True)]
        for index in (slice(1, None), np.r_[0:len(graph.sender), 0, 1]):
            invalid = deepcopy(graph)
            invalid.version = next_graph_version()
            for key in ("sender", "receiver", "shifts"):
                setattr(invalid, key, np.ascontiguousarray(getattr(graph, key)[index]))
            cases.append((invalid, False))
        cases.append((graph, True))
        for i, (current, paired) in enumerate(cases):
            before = model.engine.memory_report()
            result = model.compute_graph(current, node_energy=True)
            stats = model.engine.memory_report()
            repeat = model.compute_graph(current, node_energy=True)
            if not reverse:
                reference.append(result)
            for key, values in result.items():
                np.testing.assert_array_equal(values, repeat[key])
                tol = 1e-9 if precision == "fp64" else 2e-5
                np.testing.assert_allclose(values, reference[i][key], rtol=tol, atol=tol)
            used = reverse and paired and radial == "spline"
            assert stats["rtc_conv_reverse_fallbacks"] == stats["rtc_conv_recv_fallbacks"] == 0
            assert stats["hip_reverse_checks"] - before["hip_reverse_checks"] == int(reverse)
            assert stats["hip_reverse_rejected"] - before["hip_reverse_rejected"] == int(reverse and not paired)
            assert (stats["hip_reverse_passes"] > before["hip_reverse_passes"]) == used
            assert (stats["rtc_conv_reverse_launches"] > before["rtc_conv_reverse_launches"]) == used
            assert stats["conv_gh_edge"] == 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("variant,radial", [("residual", "spline"), ("residual", "exact"), ("att", "exact")])
def test_buffered_convolution_gradients(hip_native, variant_cases, monkeypatch, tmp_path,
                                        precision, variant, radial):
    from support.helpers import sample_structures
    from turbomace import load

    if not os.environ.get("TM_HIP_RTC_LIBRARY"):
        pytest.skip("set an absolute TM_HIP_RTC_LIBRARY for buffered receivers")
    program, _ = variant_cases(variant)[0]
    monkeypatch.setenv("TM_HIP_RTC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TM_HIP_RTC_CONV_RECV", "1")
    monkeypatch.setenv("TM_JIT", "1")
    structures = sample_structures()
    reference = []
    for mode in ("recompute", "buffer", "pressure"):
        monkeypatch.setenv("TM_HIP_CONV_GHBUF", "0" if mode == "recompute" else "1")
        monkeypatch.setenv("TM_HIP_CONV_GHBUF_BYTES", "1" if mode == "pressure" else str(1 << 28))
        model = load(program, device="hip", precision=precision, radial=radial)
        for i, atoms in enumerate((structures, structures[:1], structures)):
            before = model.engine.memory_report()
            actual = model.compute(atoms, node_energy=True)
            stats = model.engine.memory_report()
            assert stats["rtc_conv_recv_fallbacks"] == stats["rtc_conv_buffer_fallbacks"] == 0
            assert stats["hip_conv_recv_generic"] == 0
            gathered = stats["hip_gh_gathers"] - before["hip_gh_gathers"]
            if mode == "buffer":
                assert gathered > 0
                assert 0 < stats["conv_gh_edge"] <= stats["hip_gh_budget"]
                assert stats["rtc_conv_buffer_launches"] > before["rtc_conv_buffer_launches"]
            else:
                assert stats["conv_gh_edge"] == 0 and gathered == 0
                assert stats["rtc_conv_recv_launches"] > before["rtc_conv_recv_launches"]
            if mode == "pressure":
                assert stats["hip_gh_refusals"] > before["hip_gh_refusals"]
            if mode == "recompute":
                reference.append(actual)
            repeat = model.compute(atoms, node_energy=True)
            for key, values in actual.items():
                np.testing.assert_array_equal(values, repeat[key])
                tolerance = 1e-9 if precision == "fp64" else 2e-5
                np.testing.assert_allclose(values, reference[i][key], rtol=tolerance, atol=tolerance)
        model.engine.release_workspace()
        assert model.engine.memory_report()["conv_gh_edge"] == 0


@pytest.mark.parametrize("cause", ["missing_compiler", "part_limits"])
def test_generated_convolution_fallback(hip_native, variant_cases, monkeypatch, tmp_path, cause):
    from support.helpers import sample_structures
    from turbomace import load

    program, _ = variant_cases("residual")[0]
    if cause == "missing_compiler":
        monkeypatch.setenv("TM_HIP_RTC_LIBRARY", str(tmp_path / "missing.so"))
    else:
        if not os.environ.get("TM_HIP_RTC_LIBRARY"):
            pytest.skip("convolution partition validation follows HIPRTC provider selection")
        monkeypatch.setenv("TM_HIP_CONV_OUTPUTS", "0")
        monkeypatch.setenv("TM_HIP_CONV_TERMS", "1")
    monkeypatch.setenv("TM_HIP_RTC_CONV_FWD", "1")
    monkeypatch.setenv("TM_HIP_RTC_CONV_RECV", "1")
    monkeypatch.setenv("TM_JIT", "0")
    expected = load(program, device="hip").compute(sample_structures(), node_energy=True)
    monkeypatch.setenv("TM_JIT", "1")
    model = load(program, device="hip")
    for _ in range(2):
        actual = model.compute(sample_structures(), node_energy=True)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    stats = model.engine.memory_report()
    for stage, label in (("fwd", "forward"), ("recv", "receiver")):
        assert stats[f"rtc_conv_{stage}_fallbacks"] > 0
        assert stats[f"rtc_conv_{stage}_launches"] == 0
        assert stats[f"hip_conv_{stage}_generic"] > 0
        assert stats[f"hip_conv_{stage}_parts"] == 0
        assert sum(f"HIPRTC convolution {label} uses generic fallback" in n for n in model.engine.notices) == 1


@pytest.mark.parametrize("cause", ["provider", "limit"])
def test_experimental_symcon_generic_fallback(hip_native, variant_cases, monkeypatch, tmp_path, cause):
    from support.helpers import sample_structures
    from turbomace import load

    if cause == "limit" and not os.environ.get("TM_HIP_RTC_LIBRARY"):
        pytest.skip("the source size check follows HIPRTC provider selection")
    program, _ = variant_cases("residual")[0]
    monkeypatch.setenv("TM_JIT", "1")
    monkeypatch.setenv("TM_SYMCON_DFS", "1")
    monkeypatch.setenv("TM_HIP_RTC_SYMCON", "0")
    expected = load(program, device="hip").compute(sample_structures(), node_energy=True)
    monkeypatch.setenv("TM_HIP_RTC_SYMCON", "1")
    if cause == "provider":
        monkeypatch.setenv("TM_HIP_RTC_LIBRARY", str(tmp_path / "missing.so"))
    else:
        monkeypatch.setenv("TM_SYMCON_JIT_MAX", "1")
    model = load(program, device="hip")
    for _ in range(2):
        actual = model.compute(sample_structures(), node_energy=True)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    stats = model.engine.memory_report()
    assert stats["rtc_symcon_fallbacks"] > 0 and stats["rtc_symcon_launches"] == 0
    assert sum("HIPRTC symcon uses generic fallback" in n for n in model.engine.notices) == 1


@pytest.mark.parametrize("variant,radial,precision", [("embedding", "exact", "fp64"), ("embedding", "spline", "fp32")])
def test_host_batch_budget_preserves_native_results(hip_native, variant_cases, precision, radial, variant):
    from support.helpers import FEATURES, sample_structures
    from turbomace import load

    program, _ = variant_cases(variant)[0]
    model = load(program, device="hip", precision=precision, radial=radial)
    structures = sample_structures()
    if variant == "embedding":
        for index, atoms in enumerate(structures):
            atoms.info.update({key: values[index] for key, values in FEATURES.items()})
    structures = [structures[index].copy() for index in (2, 0, 1, 2, 1)]
    tolerance = 1e-10 if precision == "fp64" else 2e-6
    for forces, stress, node_energy in ((True, True, True), (False, False, False),
                                        (True, False, True), (False, True, True)):
        options = dict(forces=forces, stress=stress, node_energy=node_energy)
        expected = model.compute(structures, max_atoms=1000, **options)
        actual = model.compute(structures, max_atoms=7, **options)
        repeated = model.compute(structures, max_atoms=7, **options)
        assert actual.keys() == expected.keys() == repeated.keys()
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)
            np.testing.assert_array_equal(actual[key], repeated[key])
        automatic = model.compute(structures, **options)
        for key in expected:
            np.testing.assert_allclose(automatic[key], expected[key], rtol=tolerance, atol=tolerance)
        empty = model.compute([], **options)
        assert empty["energy"].shape == (0,)
        if forces:
            assert empty["forces"].shape == (0, 3)
        if stress:
            assert empty["stress"].shape == (0, 3, 3)
        if node_energy:
            assert empty["node_energy"].shape == (0,)


@pytest.mark.parametrize("variant,radial,precision", [("embedding", "spline", "fp32")])
def test_grouped_retry_restores_native_outputs_and_features(
        hip_native, variant_cases, monkeypatch, precision, radial, variant):
    """Inject one routing error; all successful evaluations use the real HIP engine.

    Actual allocation-pressure qualification is scripts/hip/qualify_batching.py.
    This test isolates grouped result/feature ownership from available GPU memory.
    """
    from support.helpers import FEATURES, sample_structures
    from turbomace import load

    program, _ = variant_cases(variant)[0]
    model = load(program, device="hip", precision=precision, radial=radial)
    examples = sample_structures()
    structures = []
    for index, (source, species) in enumerate(((2, 1), (0, 6), (1, 1), (2, 6))):
        atoms = examples[source].copy()
        atoms.numbers[:] = species
        atoms.info["batch_test_index"] = index
        if variant == "embedding":
            atoms.info.update({key: values[index % len(values)] for key, values in FEATURES.items()})
        structures.append(atoms)
    expected = model.compute(structures, max_atoms=1000, node_energy=True)
    original = model._compute_built
    calls = []
    failed = False

    def once(chunk, *args):
        nonlocal failed
        ids = [atoms.info["batch_test_index"] for atoms in chunk]
        if not failed:
            failed = True
            raise hip_native.OutOfMemoryError("test-only first-call routing failure")
        calls.append(ids)
        return original(chunk, *args)

    monkeypatch.setattr(model, "_compute_built", once)
    actual = model.compute(structures, max_atoms=1000, node_energy=True)
    assert [index for chunk in calls for index in chunk] == [0, 2, 1, 3]
    assert all(len({int(structures[index].numbers[0]) for index in chunk}) == 1 for chunk in calls)
    tolerance = 1e-10 if precision == "fp64" else 2e-6
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_all_variants_against_cpu_and_oracle(hip_native, variant_cases, precision, radial, record_testsuite_property):
    # Imports stay after the HIP fixture so CPU-only discovery needs neither
    # mace-torch nor a numerical stand-in for the native AMD implementation.
    from support.helpers import assert_spline_tables_used, gpu_spline_table, load_spline_for_accuracy
    from support.hip_accuracy import compare_fp64, cpu_reference
    from support.model_cases import VARIANTS, check, engine_on_oracle_graph
    from support.tolerances import FP32_CONTRACT
    from turbomace import load

    if precision == "fp64":
        record_testsuite_property(f"turbomace.hip.cpu_reference.{radial}", json.dumps(cpu_reference()))
    if precision == "fp64" and radial == "exact":
        expected = [(name, head) for name, spec in VARIANTS.items() for head in (spec.get("heads") or [None])]
        record_testsuite_property("turbomace.hip.fp64.cases", json.dumps(expected))
    for name in VARIANTS:
        heads = VARIANTS[name].get("heads") or [None]
        for head, (program, oracle) in zip(heads, variant_cases(name, reference_forces=True), strict=True):
            if radial == "spline" and precision == "fp64":
                model = load_spline_for_accuracy(program, device="hip")
                cpu = load_spline_for_accuracy(program)
            else:
                model = load(program, device="hip", radial=radial, precision=precision)
                cpu = load(program, radial=radial)
            actual = engine_on_oracle_graph(model, oracle, version=19)
            stats = model.engine.memory_report()
            tables = {k: v for k, v in stats.items() if k.startswith("radial ")}
            assert tables and all(k.endswith(" exact") == (radial == "exact") for k in tables)
            assert stats["spline_tables"] == sum(tables.values())
            assert (stats["spline_tables"] > 0) == (radial == "spline")
            if os.environ.get("TM_HIP_RTC_CONV_FWD") == "1":
                assert stats["rtc_conv_fwd_launches"] > 0 and stats["rtc_conv_fwd_fallbacks"] == 0
                assert stats["hip_conv_fwd_generic"] == 0
            if os.environ.get("TM_HIP_RTC_CONV_RECV") == "1":
                assert stats["rtc_conv_recv_launches"] + stats["rtc_conv_buffer_launches"] > 0
                assert stats["rtc_conv_recv_fallbacks"] == stats["rtc_conv_buffer_fallbacks"] == 0
                assert stats["hip_conv_recv_generic"] == 0
            if os.environ.get("TM_HIP_RTC_SYMCON") == "1":
                assert stats["rtc_symcon_launches"] > 0 and stats["rtc_symcon_fallbacks"] == 0
            if radial == "spline":
                assert_spline_tables_used(model)
            try:
                if precision == "fp64":
                    # Build both tables with double coefficients. The grid searches can round differently.
                    with gpu_spline_table() if radial == "spline" else nullcontext():
                        reference = engine_on_oracle_graph(cpu, oracle)
                    if radial == "spline":
                        assert_spline_tables_used(cpu)
                    cpu_tables = {k: v for k, v in cpu.engine.memory_report().items() if k.startswith("radial ")}
                    compare_fp64(actual, reference, radial=radial, variant=name, head=head,
                                 tables={"cpu": cpu_tables, "hip": tables}, record=record_testsuite_property)
                    check(oracle, actual, *((1e-10, 1e-9, 1e-10) if radial == "exact" else (1e-6, 1e-5, 1e-6)))
                else:
                    check(oracle, actual, *FP32_CONTRACT)
                repeated = engine_on_oracle_graph(model, oracle, version=19)
                model.engine.release_workspace()
                released = engine_on_oracle_graph(model, oracle, version=19)
                for key in ("energy", "forces", "stress"):
                    np.testing.assert_array_equal(actual[key], repeated[key])
                    np.testing.assert_array_equal(actual[key], released[key])
            except AssertionError as error:
                raise AssertionError(f"HIP {precision}/{radial}/{name}: {error}") from error


@pytest.mark.parametrize("forces,virial,radial,precision", [(False, False, "exact", "fp64"),
                                                            (True, True, "spline", "fp32")])
def test_optional_outputs_and_host_apis(hip_native, variant_cases, precision, radial, forces, virial):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    program, _ = variant_cases("residual")[0]
    model = load(program, device="hip", precision=precision, radial=radial)
    cpu = load(program, precision=precision, radial=radial)
    structures = sample_structures()[::-1]
    graph, _, _ = build_graph(structures, model.r_max, model.species_of)
    actual = model.compute_graph(graph, forces=forces, virial=virial, node_energy=True)
    expected = cpu.compute_graph(graph, forces=forces, virial=virial, node_energy=True)
    tolerance = 1e-9 if precision == "fp64" else 2e-5
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)
    sums = np.bincount(graph.system, weights=actual["node_energy"], minlength=graph.n_systems)
    np.testing.assert_allclose(sums, actual["energy"], rtol=1e-12, atol=1e-12)
    result = model.compute(structures, forces=forces, stress=virial, node_energy=True)
    np.testing.assert_allclose(result["energy"], actual["energy"], rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(result["node_energy"], actual["node_energy"], rtol=tolerance, atol=tolerance)
    atoms = structures[0].copy()
    atoms.calc = TurboMACECalculator(model)
    one = model.compute(atoms, node_energy=True)
    np.testing.assert_allclose(atoms.get_potential_energy(), one["energy"], rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(atoms.get_forces(), one["forces"], rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(atoms.get_potential_energies(), one["node_energy"], rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_forces_and_stress_are_energy_derivatives(hip_native, variant_cases, radial):
    from support.helpers import sample_structures
    from turbomace import load

    program, _ = variant_cases("residual")[0]
    model = load(program, device="hip", radial=radial)
    atoms = sample_structures(seed=5)[0]
    result = model.compute(atoms)
    errors = []
    for step in (1e-3, 1e-4, 1e-5):
        plus, minus = atoms.copy(), atoms.copy()
        plus.positions[0, 0] += step
        minus.positions[0, 0] -= step
        finite_difference = -(model.compute(plus, forces=False, stress=False)["energy"]
                              - model.compute(minus, forces=False, stress=False)["energy"]) / (2 * step)
        errors.append(abs(finite_difference - result["forces"][0, 0]))
    assert min(errors) <= (1e-6 if radial == "exact" else 1e-4), errors
    step = 1e-4
    energies = []
    for sign in (1, -1):
        strain = np.eye(3)
        strain[0, 0] += sign * step
        trial = atoms.copy()
        trial.set_cell(atoms.cell.array @ strain, scale_atoms=True)
        energies.append(model.compute(trial, forces=False, stress=False)["energy"])
    finite_difference = (energies[0] - energies[1]) / (2 * step * atoms.get_volume())
    assert abs(finite_difference - result["stress"][0, 0]) <= (1e-6 if radial == "exact" else 1e-5)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_zero_edges_empty_graphs_and_rejected_rebuild_recovery(hip_native, variant_cases, precision):
    from copy import deepcopy
    from turbomace import Graph, load

    program, _ = variant_cases("residual")[0]
    model = load(program, device="hip", precision=precision)
    cpu = load(program, precision=precision)
    tolerance = 1e-9 if precision == "fp64" else 2e-5
    graph = Graph(positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
                  species=np.zeros(2, dtype=np.int32), system=np.zeros(2, dtype=np.int32),
                  sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
                  shifts=np.zeros((2, 3)), n_systems=1, version=1)

    def compare(candidate):
        actual = model.compute_graph(candidate, node_energy=True)
        expected = cpu.compute_graph(candidate, node_energy=True)
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)
        return actual

    baseline = compare(graph)
    bad = deepcopy(graph)
    bad.version = 2
    bad.sender[0] = len(bad.positions)
    with pytest.raises((ValueError, RuntimeError), match="sender|index|range"):
        model.compute_graph(bad)
    recovered = compare(graph)
    for key in baseline:
        np.testing.assert_array_equal(recovered[key], baseline[key])
    isolated = deepcopy(graph)
    isolated.sender = isolated.receiver = np.zeros(0, dtype=np.int32)
    isolated.shifts = np.zeros((0, 3))
    isolated.version = 3
    isolated_result = compare(isolated)
    np.testing.assert_array_equal(isolated_result["forces"], np.zeros((2, 3)))
    empty = Graph(positions=np.zeros((0, 3)), species=np.zeros(0, dtype=np.int32),
                  system=np.zeros(0, dtype=np.int32), sender=np.zeros(0, dtype=np.int32),
                  receiver=np.zeros(0, dtype=np.int32), shifts=np.zeros((0, 3)), n_systems=0, version=4)
    compare(empty)
    compare(graph)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["spline"])
def test_owned_host_topology_live_geometry_features_and_recovery(hip_native, variant_cases, precision, radial):
    """A cache hit must not freeze live geometry, embedding inputs or outputs."""
    from copy import deepcopy
    from turbomace import Graph, load

    program, _ = variant_cases("embedding")[0]
    model = load(program, device="hip", precision=precision, radial=radial)
    cpu = load(program, precision=precision, radial=radial)
    graph = Graph(positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
                  species=np.zeros(2, dtype=np.int32), system=np.zeros(2, dtype=np.int32),
                  sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
                  shifts=np.zeros((2, 3)), n_systems=1, version=19)
    features = {"total_charge": np.array([1.]), "total_spin": np.array([1.])}
    tolerance = 1e-9 if precision == "fp64" else 2e-5

    def compare(**outputs):
        reference = deepcopy(graph)
        reference.version = -1  # The oracle must rebuild even when the candidate reuses topology.
        expected = cpu.compute_graph(reference, features=features, **outputs)
        actual = model.compute_graph(graph, features=features, **outputs)
        for key in expected:
            assert np.isfinite(actual[key]).all()
            np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)
        return actual

    compare(node_energy=True)
    graph = deepcopy(graph)  # New host addresses under the same immutable topology version.
    graph.positions[1, 0] += .03
    graph.shifts[:, 0] = [.02, -.02]
    features["total_charge"][0] = -1.
    compare(node_energy=True)
    compare(forces=False, virial=False)
    before = compare(node_energy=True)
    bad = deepcopy(graph)
    bad.version += 1
    bad.sender[0] = len(bad.positions)
    with pytest.raises((ValueError, RuntimeError), match="sender|index|range"):
        model.compute_graph(bad, features=features)
    after = compare(node_energy=True)
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])
    model.engine.release_workspace()
    compare(node_energy=True)
    graph.version = -1
    compare(node_energy=True)


@pytest.mark.parametrize("bad_geometry", ["coincident", "nonfinite_position", "nonfinite_shift"])
def test_invalid_geometry_is_rejected_synchronously(hip_native, variant_cases, bad_geometry):
    from turbomace import Graph, load

    program, _ = variant_cases("residual")[0]
    model = load(program, device="hip")
    graph = Graph(positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
                  species=np.zeros(2, dtype=np.int32), system=np.zeros(2, dtype=np.int32),
                  sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
                  shifts=np.zeros((2, 3)), n_systems=1)
    if bad_geometry == "coincident":
        graph.positions[1] = graph.positions[0]
    elif bad_geometry == "nonfinite_position":
        graph.positions[1, 0] = np.nan
    else:
        graph.shifts[0, 0] = np.inf
    with pytest.raises((ValueError, RuntimeError), match="coincid|finite|distance|geometry"):
        model.compute_graph(graph)


@pytest.mark.parametrize("engine_class", ["HipEngine"])
def test_native_binding_rejects_invalid_in_place_outputs(hip_native, engine_class):
    # Exercise the real binding before execution; output conversion must never
    # silently replace the user's writable buffers with temporary copies.
    engine = getattr(hip_native, engine_class)(3, 1, 1, 5.0, device=0)
    positions = np.array([[0., 0., 0.], [1., 0., 0.]])
    species = system = np.zeros(2, dtype=np.int32)
    sender = np.array([0, 1], dtype=np.int32)
    receiver = sender[::-1].copy()
    inputs = (positions, species, system, sender, receiver, np.zeros((2, 3)), 1, -1, True, True)
    readonly = np.zeros((2, 3))
    readonly.setflags(write=False)
    for field, value, message in (
        ("energy", np.zeros(2), "energy.*shape"),
        ("forces", np.zeros((2, 3), dtype=np.float32), "forces.*float64"),
        ("forces", np.zeros((2, 6))[:, ::2], "forces.*contiguous"),
        ("forces", readonly, "forces.*writable"),
        ("forces", None, "need_forces"),
        ("virial", None, "need_virial"),
        ("node_energy", np.zeros((2, 1)), "node_energy.*shape"),
    ):
        outputs = dict(energy=np.zeros(1), forces=np.zeros((2, 3)),
                       virial=np.zeros((1, 3, 3)), node_energy=None)
        outputs[field] = value
        with pytest.raises(ValueError, match=message):
            engine.compute(*inputs, **outputs)


@pytest.fixture(scope="module")
def sender_program():
    # One live lane in the final slab of both wave32 and wave64.
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model(hidden="65x0e+65x1o", max_ell=2, correlation=2))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_hip_small_linear(hip_native, sender_program, monkeypatch, precision, radial):
    from support.helpers import sample_structures
    from turbomace import load

    device = hip_native.device_info(0)
    arch = device["architecture"].split(":")[0]
    images = hip_native.build_info()["architectures"].split(",")
    supported = ((arch, device["wave_size"]) in (("gfx90a", 64), ("gfx1100", 32))
                 and (arch in images or device["architecture"] in images))
    opts = dict(device="hip:0", precision=precision, radial=radial)
    monkeypatch.setenv("TM_HIP_LINEAR_ROWS", "0")
    reference = load(sender_program, **opts)
    monkeypatch.setenv("TM_HIP_LINEAR_ROWS", "256")
    candidate = load(sender_program, **opts)
    structures = sample_structures()
    for atoms in (structures[:1], structures, structures[-1:]):
        expected = reference.compute(atoms, node_energy=True)
        actual = candidate.compute(atoms, node_energy=True)
        candidate.engine.release_workspace()
        repeat = candidate.compute(atoms, node_energy=True)
        for key in expected:
            np.testing.assert_array_equal(actual[key], repeat[key])
            tol = 1e-9 if precision == "fp64" else 2e-5
            np.testing.assert_allclose(actual[key], expected[key], rtol=tol, atol=tol)
    report = candidate.engine.memory_report()
    assert reference.engine.memory_report()["hip_linear_forward"] == 0
    assert report["hip_linear_requested"] == 256
    assert report["hip_linear_rows"] == (256 if supported else 0)
    for key in ("hip_linear_forward", "hip_linear_backward", "hip_linear_products"):
        assert (report[key] > 0) == supported


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_hip_wave_sender(hip_native, sender_program, monkeypatch, precision, radial):
    from support.helpers import assert_spline_tables_used, sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    opts = dict(device="hip:0", precision=precision, radial=radial)
    monkeypatch.setenv("TM_HIP_SENDER", "block")
    block = load(sender_program, **opts)
    monkeypatch.setenv("TM_HIP_SENDER", "wave")
    wave = load(sender_program, **opts)
    assert block.engine.memory_report()["hip_sender_width"] == 0
    assert wave.engine.memory_report()["hip_sender_width"] == hip_native.device_info(0)["wave_size"]
    g, _, _ = build_graph(sample_structures(), wave.r_max, wave.species_of)
    degrees = np.bincount(g.sender, minlength=len(g.positions))
    assert degrees.min() == 0 and degrees.max() > 64 and np.any(degrees % 2)
    for rows, lazy in ((0, 0), (7, 0), (7, 1)):
        for m in (block, wave):
            m.engine.tile_rows = rows
            m.engine.lazy_tile_lists = lazy
        expected = block.compute_graph(g, node_energy=True)
        actual = wave.compute_graph(g, node_energy=True)
        repeat = wave.compute_graph(g, node_energy=True)
        for key in expected:
            np.testing.assert_array_equal(actual[key], repeat[key])
            np.testing.assert_array_equal(actual[key], expected[key])
    if radial == "spline":
        for m in (block, wave):
            assert_spline_tables_used(m)


@pytest.mark.parametrize("precision,radial", [("fp64", "exact"), ("fp32", "spline")])
@pytest.mark.parametrize("sender", ["block", "wave"])
def test_hip_sender_chunks(hip_native, variant_cases, monkeypatch, precision, radial, sender):
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_HIP_SENDER", sender)
    program, _ = variant_cases("three_layers")[0]
    tm = load(program, device="hip:0", precision=precision, radial=radial)
    ref = load(program, device="hip:0", precision=precision, radial=radial)
    e = tm.engine
    assert e.sender_chunk_rows == 0
    with pytest.raises(ValueError, match="sender_chunk_rows"):
        e.sender_chunk_rows = -1
    tol = 1.e-11 if precision == "fp64" else 1.e-5
    for i, atoms in enumerate((sample_structures(), sample_structures(seed=1))):
        g, _, _ = build_graph(atoms, tm.r_max, tm.species_of)
        g.version = 17 + i
        n = len(g.positions)
        expected = ref.compute_graph(g, node_energy=True)
        for rows in (1, 7, n - 1, n, 0):
            e.sender_chunk_rows = rows
            out = tm.compute_graph(g, node_energy=True)
            report = e.memory_report()
            count = (n + rows - 1) // rows if 0 < rows < n else 0
            assert report["sender_chunks"] == count
            if count:
                assert report["sender_chunk_bytes"] >= 4 * len(g.sender)
            else:
                assert report["sender_chunk_bytes"] == 0
            again = tm.compute_graph(g, node_energy=True)
            assert e.memory_report()["sender_chunk_builds"] == report["sender_chunk_builds"]
            for key in out:
                np.testing.assert_array_equal(again[key], out[key])
                np.testing.assert_allclose(out[key], expected[key], rtol=tol, atol=tol)

    e.sender_chunk_rows = 7
    for atoms in (sample_structures(), list(reversed(sample_structures()))):
        g, _, _ = build_graph(atoms, tm.r_max, tm.species_of)
        assert g.version < 0
        old = e.memory_report()["sender_chunk_builds"]
        out = tm.compute_graph(g)
        assert e.memory_report()["sender_chunk_builds"] == old + 1
        for key, want in ref.compute_graph(g).items():
            np.testing.assert_allclose(out[key], want, rtol=tol, atol=tol)
    e.tile_rows = 7
    tm.compute_graph(g)
    assert not e.memory_report()["sender_chunks"]


def _record_device_graph(report, name, record):
    fields = ("hip_device_graph_builds", "hip_device_graph_verified", "hip_device_graph_rejected",
              "hip_host_graph_builds", "hip_sort_workspace_max_bytes", "hip_scan_workspace_max_bytes")
    record(f"turbomace.hip.device_graph.{name}", json.dumps({key: report[key] for key in fields}))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_device_graph_sort_and_reuse(hip_native, variant_cases, precision, radial,
                                     request, record_testsuite_property):
    """Require the native array oracle, independently of end-to-end E/F/stress parity."""
    if (os.environ.get("TM_HIP_DEVICE_GRAPH_EDGES"), os.environ.get("TM_HIP_DEVICE_GRAPH_CHECK")) != ("1", "1"):
        pytest.skip("enable HIP device graph construction and its host check in a fresh process")
    from support.model_cases import check, engine_on_oracle_graph
    from support.tolerances import FP32_CONTRACT
    from turbomace import load

    program, oracle = variant_cases("residual", reference_forces=True)[0]
    model = load(program, device="hip", radial=radial, precision=precision)
    tolerance = (FP32_CONTRACT if precision == "fp32" else
                 (1e-10, 1e-9, 1e-10) if radial == "exact" else (1e-6, 1e-5, 1e-6))
    first = engine_on_oracle_graph(model, oracle, version=11)
    check(oracle, first, *tolerance)
    again = engine_on_oracle_graph(model, oracle, version=11)
    for key in first:
        np.testing.assert_array_equal(again[key], first[key])
    assert model.engine.memory_report()["hip_device_graph_builds"] == 1
    # Change the caller's edge order without changing graph size. Equal rows
    # must stay stable in the new order even if the resulting energy agrees.
    changed = {**oracle, "edge_index": oracle["edge_index"][:, ::-1].copy(),
               "unit_shifts": oracle["unit_shifts"][::-1].copy()}
    check(oracle, engine_on_oracle_graph(model, changed, version=12), *tolerance)
    report = model.engine.memory_report()
    _record_device_graph(report, request.node.name, record_testsuite_property)
    assert report["hip_device_graph_builds"] == report["hip_device_graph_verified"] == 2
    assert report["hip_device_graph_rejected"] == report["hip_host_graph_builds"] == 0
    assert report["hip_sort_workspace_max_bytes"] > 0
    if os.environ.get("TM_SORTED_OFFSETS") == "0":
        assert report["hip_scan_workspace_max_bytes"] > 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_graph_prepared_shift_widths(hip_native, variant_cases, precision, request, record_testsuite_property):
    if (os.environ.get("TM_HIP_DEVICE_GRAPH_EDGES"), os.environ.get("TM_HIP_DEVICE_GRAPH_CHECK")) != ("1", "1"):
        pytest.skip("enable HIP device graph construction and its host check in a fresh process")
    torch = pytest.importorskip("torch")
    if not getattr(torch.version, "hip", None):
        pytest.skip("ROCm PyTorch is required for prepared graphs")
    from turbomace import load

    program, _ = variant_cases("residual")[0]
    model = load(program, device="hip", radial="exact", precision=precision)
    device = "cuda:0"
    species = torch.zeros(4, dtype=torch.int32, device=device)
    system = torch.tensor([2, 0, 0, 2], dtype=torch.int32, device=device)
    src = torch.tensor([0, 1, 3, 2], dtype=torch.int32, device=device)
    dst = torch.tensor([3, 2, 0, 1], dtype=torch.int32, device=device)
    cell = torch.eye(3, device=device, dtype=torch.float64).repeat(3, 1, 1)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for version, width in enumerate((1, 127, 128, 1), start=1):
            # Keep the physical displacement fixed as the index width changes.
            cell[:, 0, 0] = 1.0 / width
            x = torch.zeros((4, 3), dtype=torch.float64, device=device)
            images = torch.zeros((4, 3), dtype=torch.int32, device=device)
            images[:2, 0] = width
            images[2:, 0] = -width
            kw = dict(version=version, cells=cell, node_energy=True, check_geometry=True)
            ref = model.compute_torch(x, species, system, src, dst, images, 3, **kw)
            model.prepare_graph(species, system, src, dst, images, 3, version)
            images.zero_()  # preparation owns the packed, sorted shifts
            got = model.compute_torch(x, species, system, None, None, None, 3, **kw)
            for key, expected in ref.items():
                torch.testing.assert_close(got[key], expected, rtol=0, atol=0)
    stream.synchronize()
    report = model.engine.memory_report()
    _record_device_graph(report, request.node.name, record_testsuite_property)
    assert report["hip_device_graph_builds"] == report["hip_device_graph_verified"] == 8
    assert report["hip_device_graph_rejected"] == report["hip_host_graph_builds"] == 0


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_hip_reduction_shapes(hip_native, precision, radial):
    """Include a self-image row spanning several waves and the entire ZBL block."""
    from ase import Atoms
    from bench import suite
    from turbomace import load
    from turbomace.neighbors import build_graph

    program, _, _ = suite._model({"model": {"kind": "synthetic", "variant": "density_zbl", "seed": 0}})
    cpu = load(program, precision=precision, radial=radial)
    gpu = load(program, device="hip", precision=precision, radial=radial)
    isolated = Atoms("C", positions=[[0., 0., 0.]], cell=np.eye(3) * 12, pbc=True)
    dense = Atoms("C", positions=[[0., 0., 0.]], cell=np.eye(3) * 1.30, pbc=True)
    pair = Atoms("CO", positions=[[0., 0., 0.], [1.15, .1, .05]], cell=np.eye(3) * 8, pbc=True)
    graph, _, _ = build_graph([dense], cpu.r_max, cpu.species_of)
    assert len(graph.sender) > 128
    empty = gpu.compute([], node_energy=True, stress=True)
    assert empty["energy"].shape == empty["node_energy"].shape == (0,)
    assert empty["forces"].shape == (0, 3) and empty["stress"].shape == (0, 3, 3)
    tol = 1e-9 if precision == "fp64" else 2e-5
    for frames in ([isolated], [dense], [isolated, dense, pair], [pair]):
        expected = cpu.compute(frames, node_energy=True, stress=True)
        result = gpu.compute(frames, node_energy=True, stress=True)
        repeat = gpu.compute(frames, node_energy=True, stress=True)
        assert result.keys() == expected.keys() == repeat.keys()
        for field in expected:
            np.testing.assert_allclose(result[field], expected[field], atol=tol, rtol=tol)
            np.testing.assert_array_equal(result[field], repeat[field])
        np.testing.assert_allclose(result["forces"].sum(axis=0), 0, atol=tol)
    stats = gpu.engine.memory_report()
    assert sum(stats["hip_reduction/" + k] for k in ("zbl_block", "zbl_warp", "density_zbl_fwd")) > 0
