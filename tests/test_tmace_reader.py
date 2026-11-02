"""The native .tmace reader (#40, the LAMMPS library's loader) against turbomace.model.lower: for every model
variant (and the real checkpoints when available) it must produce the same engine calls, op by op: kinds,
value ids, every integer and real parameter with its shape, and the model metadata."""

import os

import numpy as np
import pytest

from turbomace import _core
from turbomace.model import lower
from turbomace.program import Program


class _Recorder:
    """Stands in for an engine class: records what lower() passes."""

    def __init__(self, n_values, n_elements, sh_lmax, r_max):
        self.head = dict(n_values=n_values, n_elements=n_elements, sh_lmax=sh_lmax, r_max=r_max)
        self.ops = []

    def set_options(self, *a):
        pass

    def add_op(self, kind, ins, out, ints, reals):
        self.ops.append((kind, list(ins), out, ints, reals))


def _compare(path):
    prog = Program.load(path)
    rec, _ = lower(prog, engine_cls=_Recorder)
    meta, ops = _core._read_tmace(path)
    for k, v in rec.head.items():
        assert meta[k] == v, k
    assert meta["atomic_numbers"] == list(prog.meta["atomic_numbers"])
    assert meta["node_inputs"] == any(o.op == "node_input" for o in prog.ops)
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


@pytest.mark.parametrize("name", sorted(__import__("model_cases").VARIANTS))
def test_native_reader_matches_lower(tmp_path, name):
    from model_cases import VARIANTS
    from helpers import make_model
    from turbomace.export.mace_export import export_model

    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in kw.get("heads") or [None]:
        path = str(tmp_path / f"{name}_{head}.tmace")
        export_model(model, head=head).save(path)
        _compare(path)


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
