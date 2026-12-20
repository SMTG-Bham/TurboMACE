"""Single-element exports retain the portable graph across inference backends."""

import copy

import numpy as np
import pytest
import torch

from support.devices import requires_cuda
from support.helpers import load_spline_for_accuracy, mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS, check, engine_on_oracle_graph, variant_export
from turbomace import Program, load
from turbomace.export import restrict_elements, single_element
from turbomace.export._single_element import factor_radial_basis
from turbomace.export.cli import main


@pytest.mark.parametrize("name", ["density", "agnesi_zbl", "soft_transform", "agnostic", "plain_mace"])
def test_element_table_rows_and_radial_radii(name):
    p = variant_export(name)
    before = copy.deepcopy(p)
    q = single_element(p, np.int64(6))
    assert q.meta["atomic_numbers"] == [6]
    assert p.ops == before.ops and p.meta == before.meta
    for key in p.tensors:
        np.testing.assert_array_equal(p.tensors[key], before.tensors[key])
    assert factor_radial_basis(q) is q  # narrow synthetic models retain the original convolution
    atoms = sample_structures((6, 6, 6))[0]
    ref = load(p, radial="exact").compute(atoms)
    model = load(q, radial="exact")
    out = model.compute(atoms)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="not supported"):
        model.species_of([1])


@pytest.mark.parametrize("z", [True, 6.0, 14, -1])
def test_invalid_element(z):
    with pytest.raises(ValueError, match="atomic number"):
        single_element(variant_export("density"), z)


@pytest.mark.parametrize("zs", [[], [1, 1], [True, 6], [6, 8.0], [6, 14]])
def test_invalid_subset(zs):
    with pytest.raises(ValueError, match="atomic number"):
        restrict_elements(variant_export("density"), zs)


@pytest.mark.parametrize("name", ["agnesi_zbl", "agnostic", "soft_transform"])
def test_subset_remaps_every_species_table(name):
    p = variant_export(name)
    q = restrict_elements(p, [np.int64(8), 1])
    assert q.meta["atomic_numbers"] == [1, 8]
    assert single_element(q, 8).meta == single_element(p, 8).meta
    atoms = sample_structures((1, 8))
    ref = load(p, radial="exact").compute(atoms)
    model = load(q, radial="exact")
    with pytest.raises(ValueError, match="not supported"):
        model.species_of([6])
    out = model.compute(atoms)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-11, atol=1e-11)


def test_binary_export(tmp_path):
    model = make_model(**VARIANTS["density"], hidden="128x0e+128x1o", radial_MLP=(64, 64, 64),
                       distance_transform="Agnesi", pair_repulsion=True)
    source, target = tmp_path / "density.model", tmp_path / "ho.tmace"
    torch.save(model, source)
    main([str(source), "-o", str(target), "--elements", "8", "1"])
    p = Program.load(target)
    assert p.meta["atomic_numbers"] == [1, 8]
    before = copy.deepcopy(p)
    q = factor_radial_basis(p)
    assert q.ops[1].attrs["n_out"] == p.ops[1].attrs["n_out"] - 384
    assert p.ops == before.ops and p.meta == before.meta
    for key in p.tensors:
        np.testing.assert_array_equal(p.tensors[key], before.tensors[key])
    oracle = mace_oracle(model, sample_structures((1, 8)))
    oracle["species"] = np.array([0, -1, 1])[oracle["species"]]
    for program in (p, q):
        check(oracle, engine_on_oracle_graph(load(program, radial="exact"), oracle), 1e-10, 1e-9, 1e-10)


@pytest.mark.parametrize("name", ["embedding", "bias_readout_multihead", "nonlinear", "att"])
def test_unsupported_programs(name):
    p = variant_export(name, head="a" if name == "bias_readout_multihead" else None)
    with pytest.raises(ValueError, match="single-element"):
        single_element(p, 6)


def test_single_element_radial_basis(tmp_path, monkeypatch):
    model = make_model(**VARIANTS["density"], hidden="128x0e+128x1o", radial_MLP=(64, 64, 64),
                       distance_transform="Agnesi", pair_repulsion=True)
    source, target = tmp_path / "density.model", tmp_path / "carbon.tmace"
    torch.save(model, source)
    main([str(source), "-o", str(target), "--single-element", "6"])
    p = Program.load(target)
    original = copy.deepcopy(p)
    lowered = factor_radial_basis(p)
    assert len(lowered.ops) == len(p.ops) - 1
    conv = next(o for o in lowered.ops if o.op == "conv")
    assert conv.attrs["irreps_in"] == [[64, 0, 1]]
    assert {t["w_off"] for t in conv.attrs["instructions"]} == {0}
    assert lowered.ops[1].attrs["n_out"] == p.ops[1].attrs["n_out"] - 448
    assert p.ops == original.ops and p.meta == original.meta
    for key in p.tensors:
        np.testing.assert_array_equal(p.tensors[key], original.tensors[key])
    # A shared embedding, a nonlinear last layer or overlapping columns preclude the rewrite.
    for reason in ("reader", "activation", "overlap"):
        bad = copy.deepcopy(p)
        if reason == "reader":
            bad.ops[-1].inputs.append(bad.ops[0].output)
        elif reason == "activation":
            bad.ops[1].attrs["groups"][0]["acts"][-1] = {"fn": "silu", "cst": 1.0}
        else:
            next(op for op in bad.ops if op.op == "edge_sum").attrs["col"] = 0
        assert factor_radial_basis(bad) is bad

    oracle = mace_oracle(model, sample_structures((6, 6, 6)))
    # The original oracle graph labels C as species 1. The saved file has only row 0.
    oracle["species"] = np.zeros_like(oracle["species"])
    monkeypatch.setenv("TM_LIN_FOLD", "1")
    exact = load(target, radial="exact")
    check(oracle, engine_on_oracle_graph(exact, oracle), 1e-10, 1e-9, 1e-10)
    check(oracle, engine_on_oracle_graph(load_spline_for_accuracy(p), oracle), 1e-6, 1e-5, 1e-6)
    check(oracle, engine_on_oracle_graph(load(p, precision="fp32"), oracle), 2e-5, 2e-4, 2e-5)
    assert exact.program.ops == p.ops
    assert exact.engine.value_width(exact.value_ids[conv.output]) == 64 * 16
    monkeypatch.setenv("TM_LIN_FOLD", "0")
    plain = load(p, radial="exact")
    assert plain.engine.value_width(plain.value_ids[conv.output]) == 128 * 16
    check(oracle, engine_on_oracle_graph(plain, oracle), 1e-10, 1e-9, 1e-10)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("zs", [(6,), (1, 8)])
def test_cuda_exact_radial_basis(precision, zs, monkeypatch):
    model = make_model(**VARIANTS["density"], hidden="128x0e+128x1o", radial_MLP=(64, 64, 64),
                       distance_transform="Agnesi", pair_repulsion=True)
    from turbomace.export import _single_element, export_model

    lowered = []

    def capture(program):
        result = factor_radial_basis(program)
        lowered.append(result)
        return result

    monkeypatch.setattr(_single_element, "factor_radial_basis", capture)

    p = restrict_elements(export_model(model), zs)
    conv = next(op for op in p.ops if op.op == "conv")
    monkeypatch.setenv("TM_GRAPH", "1")
    exact = load(p, device="cuda", precision=precision, radial="exact")
    assert exact.engine.value_width(exact.value_ids[conv.output]) == 64 * len(zs) * 16
    assert conv.attrs["irreps_in"] == [[128, 0, 1]]
    assert conv.attrs["instructions"][-1]["w_off"] == 384
    atoms = sample_structures(zs if len(zs) == 2 else (6, 6, 6))
    tol = (1e-10, 1e-9, 1e-10) if precision == "fp64" else (2e-5, 2e-4, 2e-5)
    for _ in range(2):
        oracle = mace_oracle(model, atoms)
        oracle["species"] = np.array([0, 0, 1])[oracle["species"]]
        check(oracle, engine_on_oracle_graph(exact, oracle), *tol)
        atoms[0].positions[0, 0] += 0.001
    for prec, radial in [(precision, "spline"), ("mixed", "exact")]:
        standard = load(p, device="cuda", precision=prec, radial=radial)
        assert standard.engine.value_width(standard.value_ids[conv.output]) == 128 * 16
    assert len(lowered) == 1
    assert lowered[0].ops[1].attrs["groups"][0]["ncol"] == 64 * len(zs)
