"""The native .tmace reader (the LAMMPS library's loader) against turbomace.lowering.lower: for every model
variant (and the real checkpoints when available) it must produce the same engine calls, op by op: kinds,
value ids, every integer and real parameter with its shape, and the model metadata."""

import os
from dataclasses import replace

import numpy as np
import pytest

from support.lowering_cases import Recorder as _Recorder
from support.model_cases import VARIANTS, cubic_radial_pair, rescaled_contraction_export, rescaled_radial_export
from turbomace import _core
from turbomace import _zero_projection as zp
from turbomace.lowering import lower
from turbomace.program import Program


def _compare(path, head=None, drop=""):
    """The native calls against Python's; with drop, a precision, both without the dead weights."""

    prog = Program.load(path)
    if head is not None:
        from turbomace.embedding import select_head

        prog = select_head(prog, head or prog.meta["head"])
    if drop:
        full = prog
        prog = zp.prune_zero_projection(prog, double=drop == "fp64")
        if drop == "fp64":
            prog = zp.flush_tiny_weights(prog)
            if prog is not full and zp.rescaled(full):
                prog = full
    rec, _ = lower(prog, engine_cls=_Recorder)
    meta, ops = _core._read_tmace(path, head, drop)
    for k, v in rec.head.items():
        assert meta[k] == v, k
    assert meta["atomic_numbers"] == list(prog.meta["atomic_numbers"])
    assert meta["node_inputs"] == any(o.op == "node_input" for o in prog.ops)
    assert meta["long_range"] == any(o.op in ("lr_feat", "lr_energy") for o in prog.ops)
    assert meta["sh_yzx"] == (prog.meta.get("sh_frame", "xyz") == "yzx")  # PolarMACE's harmonics frame
    assert len(ops) == len(rec.ops)
    for j, ((kind, ins, out, ints, reals), (k2, i2, o2, I2, F2)) in enumerate(zip(rec.ops, ops)):
        assert (kind, ins, out) == (k2, i2, o2), j
        assert set(ints) == set(I2) and set(reals) == set(F2), (j, kind)
        for name, a in ints.items():
            vals, shape = I2[name]
            assert list(np.shape(a)) == shape, (j, kind, name)
            assert np.array_equal(np.asarray(a, dtype=np.int64).reshape(-1), np.asarray(vals, dtype=np.int64)), \
                (j, kind, name)
        for name, a in reals.items():
            vals, shape = F2[name]
            assert list(np.shape(a)) == shape, (j, kind, name)
            assert np.array_equal(np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(vals, dtype=np.float64)), \
                (j, kind, name)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_native_reader_matches_lower(tmp_path, name, variant_cases):
    for i, (prog, _) in enumerate(variant_cases(name)):  # every head; the exports are shared with the parity tests
        path = str(tmp_path / f"{name}_{i}.tmace")
        prog.save(path)
        _compare(path)


def test_native_reader_matches_lower_polar(tmp_path):
    """Polar programs (the long-range ops' parameters) read natively as lowered in Python."""
    from support.polar_cases import CONFIGS, oracle_skip

    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    from turbomace._testing import make_polar_model
    from turbomace.export.mace_export import export_model

    for name, kw in CONFIGS.items():
        path = str(tmp_path / f"polar_{name}.tmace")
        export_model(make_polar_model(**kw)).save(path)
        _compare(path)


def test_native_reader_matches_lower_multi_head(tmp_path):
    """The full program retains its head input. The single-head LAMMPS loads match Python op for op."""
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "multi.tmace")
    model = make_model(heads=["a", "b"], pair_repulsion=True)
    export_model(model, heads="all", head="b").save(path)
    _compare(path)
    assert _core._read_tmace(path)[0]["node_inputs"]
    for head in ("a", "b", ""):  # omitted LAMMPS keyword takes b, the saved default
        _compare(path, head)
    with pytest.raises(RuntimeError, match="unknown head.*available heads: a, b"):
        _core._read_tmace(path, "missing")
    export_model(model, head="b").save(path)
    _compare(path, "b")
    with pytest.raises(RuntimeError, match="unknown head.*available heads: b"):
        _core._read_tmace(path, "a")  # a exists in the source model only


@pytest.mark.slow
def test_native_reader_matches_lower_on_checkpoints():
    paths = [p for p in (os.environ.get("TM_OMAT_TMACE", ""),
                         *[os.path.join(os.environ.get("TM_MACE_OFF_DIR", ""), f) for f in
                           ("off_small.tmace", "off_medium.tmace")]) if p and os.path.isfile(p)]
    if not paths:
        pytest.skip("set TM_OMAT_TMACE or TM_MACE_OFF_DIR (with off_small.tmace / off_medium.tmace)")
    for p in paths:
        _compare(p)


def test_native_reader_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.tmace"
    bad.write_bytes(b"\x05\x00\x00\x00\x00\x00\x00\x00{}xx")
    with pytest.raises(RuntimeError):
        _core._read_tmace(str(bad))
    with pytest.raises(RuntimeError):
        _core._read_tmace(str(tmp_path / "missing.tmace"))


@pytest.mark.parametrize("drop", ["fp32", "fp64"])
@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_dead_weights_are_left_out_as_in_python(tmp_path, monkeypatch, name, drop, variant_cases):
    """With angular weights as small as those of MACE-MP-0's last layer, the reader leaves out what
    turbomace._zero_projection leaves out; with the model's own weights, nothing."""
    path = str(tmp_path / "m.tmace")
    for prog, _ in variant_cases(name):
        prog.save(path)
        if zp.prune_zero_projection(prog, double=drop == "fp64") is prog:
            _compare(path, drop=drop)
        tensors = dict(prog.tensors)
        for op in prog.ops:
            for j, (_, out) in enumerate(op.attrs["paths"] if op.op == "linear" else []):
                if out:
                    tensors[op.params[f"w{j}"]] = np.asarray(tensors[op.params[f"w{j}"]], np.float64) * 1e-97
        dead = replace(prog, tensors=tensors)
        dead.save(path)
        for flush in ("0", "1"):
            monkeypatch.setenv("TM_FLUSH_SUBNORMAL", flush)
            _compare(path, drop=drop)
        if name == "residual":
            assert len(zp.prune_zero_projection(dead, double=drop == "fp64").tensors) > len(dead.tensors)


@pytest.mark.parametrize("powers,guarded", [
    ({"h0": 163, "up0": -163, "sc0": -163}, True),
    ({"h0": 82, "sc0": -82, "up0": 81, "msg0": -163}, True),
    ({"e0": -163, "e1": -163, "E": 163}, True),
    ({"h0": 60, "up0": -60, "sc0": -60}, False),  # no tiny weight for the cubic to restore
    ({"h0": 3, "up0": -3, "sc0": -3}, False),
])
def test_rescaled_weights_as_in_python(tmp_path, variant_cases, powers, guarded):
    """Neighbouring weights scaled by a power of two and its inverse, the same model in other units: in fp64 the
    reader keeps the tiny weights when the Python loader does (2^97 and more)."""
    prog, _ = variant_cases("residual")[0]
    tensors = dict(prog.tensors)
    for op in prog.ops:
        for key, name in op.params.items() if op.output in powers else ():
            if key == "table" or key.startswith("w"):
                tensors[name] = np.ldexp(tensors[name].astype(np.float64), powers[op.output])
    ops = [replace(op, attrs={**op.attrs, "scale": op.attrs["scale"] * 2.0**powers[op.output]})
           if op.op == "energy" and op.output in powers else op for op in prog.ops]
    scaled = replace(prog, tensors=tensors, ops=ops)
    assert zp.rescaled(scaled) == guarded
    path = str(tmp_path / "m.tmace")
    scaled.save(path)
    _compare(path, drop="fp64")


@pytest.mark.parametrize("name,power", [("corr2_lmax2", 83), ("residual", 55), ("corr4", 42)])
def test_fp64_contraction_scales(tmp_path, monkeypatch, name, power):
    """The native reader must retain weights restored by repeated factors too."""
    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "1")
    scaled = rescaled_contraction_export(name, power)
    assert zp.rescaled(scaled)
    assert zp.flush_tiny_weights(scaled) is not scaled
    path = str(tmp_path / "contraction.tmace")
    scaled.save(path)
    _compare(path, drop="fp64")


@pytest.mark.parametrize("case", ["group", "edge", "src", "tgt", "b0", "lng0", "lnb0"])
def test_fp64_radial_group_before_contractions(tmp_path, monkeypatch, case):
    """The native reader must retain the compensated polynomial coefficients too."""
    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", "1")
    _, scaled = cubic_radial_pair(case)
    assert zp.flush_tiny_weights(scaled) is not scaled
    assert zp.rescaled(scaled)
    path = str(tmp_path / "cubic.tmace")
    scaled.save(path)
    _compare(path, drop="fp64")


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("flush", ["0", "1"])
def test_fp64_radial_scales(tmp_path, monkeypatch, split, flush):
    """Keep the channels when successive activation factors can undo their scale."""
    monkeypatch.setenv("TM_ZERO_PROJECTION", "1")
    monkeypatch.setenv("TM_FLUSH_SUBNORMAL", flush)
    scaled = rescaled_radial_export(split)
    assert zp.rescaled(scaled)
    assert zp.prune_zero_projection(scaled, double=True) is not scaled
    path = str(tmp_path / "nested.tmace")
    scaled.save(path)
    _compare(path, drop="fp64")
