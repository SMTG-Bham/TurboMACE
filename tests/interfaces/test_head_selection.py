"""Choosing one head of a multi-head file at load (#549)."""

import os

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.embedding import available_heads, select_head
from turbomace.export.mace_export import export_model
from turbomace.model import as_model

CASES = {
    "bias3": VARIANTS["bias_readout_multihead"],  # NonLinearBias readouts, heads a, b, c
    "zbl2": dict(distance_transform="Agnesi", pair_repulsion=True, heads=["a", "b"]),  # a shared scaled term
    "embedding2": VARIANTS["embedding_density"],  # charge/spin embedding and its per-head readout
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    kw = CASES[request.param]
    model = make_model(**kw)
    return dict(name=request.param, heads=kw["heads"], multi=export_model(model),
                single={h: export_model(model, head=h) for h in kw["heads"]})


def _structures():
    out = []
    for i, at in enumerate(sample_structures()):
        at = at.copy()
        at.info["total_charge"], at.info["total_spin"] = [(1.0, 1.0), (-2.0, 3.0), (0.0, 2.0)][i % 3]
        out.append(at)
    return out


def _same(a, b):
    for k in ("energy", "forces", "stress", "node_energy"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_default_export_holds_every_head(case):
    """Without ``head``, a multi-head model exports every head into one program; ``head`` still gives one."""
    assert case["multi"].meta["program_heads"] == case["heads"]
    assert available_heads(case["multi"]) == case["heads"]
    for h, prog in case["single"].items():
        assert "program_heads" not in prog.meta and available_heads(prog) == [h]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_selected_head_gives_the_single_head_bits(case, precision):
    structures = _structures()
    for j, h in enumerate(case["heads"]):
        single = load(case["single"][h], precision=precision).compute(structures, node_energy=True)
        for head in (h, j):  # a name or an index
            tm = load(case["multi"], precision=precision, head=head)
            assert tm.available_heads == [h] and tm.head == h
            _same(tm.compute(structures, node_energy=True), single)


def test_select_head_keeps_only_that_heads_readouts(case):
    multi = case["multi"]
    for h in case["heads"]:
        prog = select_head(multi, h)
        assert len(prog.ops) < len(multi.ops) and "program_heads" not in prog.meta and prog.meta["head"] == h
        assert not any("head_index" in o.inputs or o.output == "head_index" for o in prog.ops)
        assert len(prog.ops) == len(case["single"][h].ops)
    assert multi.meta["program_heads"] == case["heads"]  # the input is not modified


def test_one_file_is_smaller_than_one_file_per_head(case, tmp_path):
    multi = tmp_path / "multi.tmace"
    case["multi"].save(str(multi))
    singles = 0
    for h, prog in case["single"].items():
        p = tmp_path / f"{h}.tmace"
        prog.save(str(p))
        singles += os.path.getsize(p)
    assert os.path.getsize(multi) < singles


def test_unknown_head_and_single_head_files():
    model = make_model(heads=["a", "b"])
    multi, single = export_model(model), export_model(model, head="b")
    with pytest.raises(ValueError, match="not one of this program's heads"):
        load(multi, head="c")
    with pytest.raises(ValueError, match="out of range"):
        load(multi, head=2)
    assert load(single, head="b").available_heads == ["b"]
    with pytest.raises(ValueError, match="not one of this program's heads"):
        load(single, head="a")


@pytest.mark.slow
def test_trained_mh1_heads_match_single_exports_and_mace(tmp_path):
    """Evaluate every trained MH-1 head from one saved file (#549, #486) on the same three-atom cell."""
    checkpoint = os.environ.get("TM_MH1_MODEL", "")
    if not os.path.isfile(checkpoint):
        pytest.skip("set TM_MH1_MODEL to the MACE-MH-1 checkpoint")
    import torch
    from ase import Atoms
    from support.helpers import mace_oracle

    source = torch.load(checkpoint, map_location="cpu", weights_only=False).double().eval()
    heads = list(source.heads)
    selected = os.environ.get("TM_QUAL_HEAD")
    if selected and selected not in heads:
        pytest.fail(f"TM_QUAL_HEAD={selected!r} is not among the checkpoint heads {heads}")
    path = str(tmp_path / "mh1.tmace")
    export_model(source).save(path)
    assert len(heads) > 1 and available_heads(path) == heads
    atoms = Atoms("OH2", positions=[[2, 2, 2], [2.95, 2.08, 2], [1.76, 2.9, 2.12]], cell=[8, 8, 8], pbc=True)
    for head in [selected] if selected else heads:
        result = load(path, head=head, radial="exact").compute([atoms], node_energy=True)
        single = load(export_model(source, head=head), radial="exact").compute([atoms], node_energy=True)
        _same(result, single)
        oracle = mace_oracle(source, [atoms], head=head)
        for key, tol in (("energy", len(atoms) * 1e-10), ("forces", 1e-9), ("stress", 1e-10)):
            np.testing.assert_allclose(result[key], oracle[key], rtol=0, atol=tol, err_msg=f"{head} {key}")


def test_front_ends_pass_the_head(tmp_path):
    model = make_model(heads=["a", "b"])
    path = str(tmp_path / "mh.tmace")
    export_model(model).save(path)
    assert available_heads(path) == ["a", "b"]
    ref = load(export_model(model, head="b"))
    at = sample_structures()[0]
    for tm in (as_model(path, head="b"), TurboMACECalculator(path, head="b").model):
        assert tm.available_heads == ["b"]
        assert tm.compute(at)["energy"] == ref.compute(at)["energy"]
    loaded = load(path, head="b")
    assert as_model(loaded, head="b") is loaded
    with pytest.raises(ValueError, match="head='a' was passed with an already loaded model"):
        as_model(loaded, head="a")
    with pytest.raises(ValueError, match="head='a'"):
        as_model(load(path), head="a")  # every head loaded: not the same as one head


@pytest.mark.cuda
def test_gpu_loads_one_head_of_a_multi_head_file():
    from turbomace import _core

    if not getattr(_core, "has_cuda", False):
        pytest.skip("no CUDA build")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    model = make_model(**CASES["bias3"])
    multi = export_model(model)
    from turbomace import TurboMACEWarning

    structures = _structures()
    with pytest.warns(TurboMACEWarning, match="default head 'a'"):
        fallback = load(multi, device="cuda")
    assert fallback.available_heads == ["a"]
    _same(fallback.compute(structures, node_energy=True),
          load(export_model(model, head="a"), device="cuda").compute(structures, node_energy=True))
    for h in CASES["bias3"]["heads"]:
        for precision in ("fp64", "fp32"):
            single = load(export_model(model, head=h), device="cuda", precision=precision)
            _same(load(multi, device="cuda", precision=precision, head=h).compute(structures, node_energy=True),
                  single.compute(structures, node_energy=True))
