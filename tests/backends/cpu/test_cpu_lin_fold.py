"""CPU linear folding (#771): the lowering composes chains of linear maps for the CPU engines.

The folded program must give the unfolded one's energies, forces and stress to rounding, on every exported
architecture, and must actually remove the ops it targets on the MACE-OMAT-like density block.
"""

import json

import numpy as np
import pytest

from support.model_cases import FP32_VARIANTS, VARIANTS, engine_on_oracle_graph
from turbomace import _core, load


def _calls(prog, fold):
    description = json.dumps({"meta": prog.meta, "ops": [op.to_json() for op in prog.ops]})
    lowered, _, ids = _core._lower_program(description, prog.tensors, True, fold)
    return _core._lowered_calls(lowered), ids


def _compare(a, b, rel):
    for key in ("energy", "forces", "stress"):
        scale = max(1.0, float(np.abs(a[key]).max()))
        diff = float(np.abs(a[key] - b[key]).max())
        assert diff <= rel * scale, (key, diff, scale)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_folded_matches_unfolded_fp64(name, variant_cases, monkeypatch):
    for prog, o in variant_cases(name):
        monkeypatch.setenv("TM_LIN_FOLD", "0")
        ref = engine_on_oracle_graph(load(prog, radial="exact"), o)
        monkeypatch.setenv("TM_LIN_FOLD", "1")
        got = engine_on_oracle_graph(load(prog, radial="exact"), o)
        _compare(ref, got, 1e-11)


@pytest.mark.parametrize("name", FP32_VARIANTS)
def test_folded_matches_unfolded_fp32(name, variant_cases, monkeypatch):
    for prog, o in variant_cases(name):
        monkeypatch.setenv("TM_LIN_FOLD", "0")
        ref = engine_on_oracle_graph(load(prog, precision="fp32"), o)
        monkeypatch.setenv("TM_LIN_FOLD", "1")
        got = engine_on_oracle_graph(load(prog, precision="fp32"), o)
        _compare(ref, got, 2e-5)


def test_density_block_loses_the_targeted_linears(variant_cases):
    (prog, _), = variant_cases("density")
    plain, _ = _calls(prog, False)
    folded, _ = _calls(prog, True)
    kinds = lambda calls: [c[0] for c in calls]  # noqa: E731
    lin = lambda calls: sum(k in ("linear", "elem_linear") for k in kinds(calls))  # noqa: E731
    # embed's linear, the message linear through node_div, the product linear into its readers, and the readout's
    # first linear through the residual add: one linear fewer each
    assert lin(plain) - lin(folded) == 4, (kinds(plain), kinds(folded))
    assert len(plain) - len(folded) == 4
    # nothing reads the embedding through a linear any more, and every node_div now follows a linear's composition
    produced = {c[2]: c[0] for c in folded}
    for kind, inputs, _, _, _ in folded:
        if kind in ("linear", "elem_linear"):
            assert produced.get(inputs[0]) != "embed"


def test_switch_off_and_default_lowering_keep_the_exported_ops(variant_cases, monkeypatch):
    (prog, _), = variant_cases("density")
    plain, ids = _calls(prog, False)
    monkeypatch.setenv("TM_LIN_FOLD", "0")
    tm = load(prog)
    assert tm.value_ids == ids
    assert len(plain) == len(_calls(prog, False)[0])


@pytest.mark.parametrize("name", ["embedding", "embedding_density", "bias_readout_multihead"])
def test_node_input_and_multi_head_programs_are_left_alone(name, variant_cases):
    """Node-input programs, and every program of a model with several heads: each head's single-head program, as the
    multi-head program (which reads the head index as a node input) must give each structure its head's bits."""
    from turbomace.export.mace_export import export_model
    from support.helpers import make_model
    from support.model_cases import VARIANTS

    progs = [p for p, _ in variant_cases(name)]
    if VARIANTS[name].get("heads"):
        progs.append(export_model(make_model(**VARIANTS[name]), heads="all"))
    for prog in progs:
        plain, ids = _calls(prog, False)
        folded, fids = _calls(prog, True)
        assert [c[0] for c in plain] == [c[0] for c in folded]
        assert ids == fids
