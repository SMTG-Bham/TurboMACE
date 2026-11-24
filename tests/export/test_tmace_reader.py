"""The native .tmace reader (#40, the LAMMPS library's loader) against turbomace.lowering.lower: for every model
variant (and the real checkpoints when available) it must produce the same engine calls, op by op: kinds,
value ids, every integer and real parameter with its shape, and the model metadata."""

import os

import numpy as np
import pytest

from support.lowering_cases import Recorder as _Recorder
from support.model_cases import VARIANTS
from turbomace import _core
from turbomace.lowering import lower
from turbomace.program import Program


def _compare(path):
    prog = Program.load(path)
    rec, _ = lower(prog, engine_cls=_Recorder)
    meta, ops = _core._read_tmace(path)
    for k, v in rec.head.items():
        assert meta[k] == v, k
    assert meta["atomic_numbers"] == list(prog.meta["atomic_numbers"])
    assert meta["node_inputs"] == any(o.op == "node_input" for o in prog.ops)
    assert meta["long_range"] == any(o.op in ("lr_feat", "lr_energy") for o in prog.ops)
    assert meta["sh_yzx"] == (prog.meta.get("sh_frame", "xyz") == "yzx")  # PolarMACE's harmonics frame (#429)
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
    """A program with several heads (#516, format version 2) reads natively as lowered in Python; it reports a
    per-structure input, which the LAMMPS pair styles refuse."""
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "multi.tmace")
    export_model(make_model(heads=["a", "b"], pair_repulsion=True), heads="all").save(path)
    _compare(path)
    assert _core._read_tmace(path)[0]["node_inputs"]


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
