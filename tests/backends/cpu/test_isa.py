"""Instruction-set variants of the CPU engine (turbomace._core, _core_v3, _core_v4)."""

import numpy as np
import pytest

from support.helpers import make_model, mace_oracle, sample_structures
from support.model_cases import engine_on_oracle_graph
from turbomace import TurboMACEWarning, _isa, load
from turbomace.export.mace_export import export_model

V3_FLAGS = _isa._V3
V4_FLAGS = _isa._V4


def test_select_base_and_validation():
    name, mod = _isa.select("base")
    assert name == "base" and hasattr(mod, "Engine") and hasattr(mod, "EngineF32")
    with pytest.raises(ValueError, match="TM_ISA"):
        _isa.select("avx9000")


def test_selection_respects_cpu_flags(monkeypatch):
    monkeypatch.setattr(_isa, "_cpu_flags", lambda: set())
    assert _isa.select("auto")[0] == "base"  # an automatic choice is quiet
    with pytest.warns(TurboMACEWarning, match="does not support"):
        assert _isa.select("v4")[0] == "base"  # a forced, unsupported choice warns and falls back
    monkeypatch.setattr(_isa, "_cpu_flags", lambda: set(V3_FLAGS))
    with pytest.warns(TurboMACEWarning, match="does not support"):
        assert _isa.select("v4")[0] != "v4"
    assert _isa.select("v3")[0] in ("v3", "base")  # base if the module was not built


def test_forced_module_that_is_not_built_warns(monkeypatch):
    import importlib

    real = importlib.import_module

    def fake(name, *a, **k):
        if name.endswith("_v3"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, *a, **k)

    monkeypatch.setattr(_isa, "_cpu_flags", lambda: set(V3_FLAGS))
    monkeypatch.setattr(importlib, "import_module", fake)
    with pytest.warns(TurboMACEWarning, match="was not built"):
        assert _isa.select("v3")[0] == "base"
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        assert _isa.select("auto")[0] == "base"  # automatic: a missing variant is not worth a warning


def test_broken_module_warns_even_when_automatic(monkeypatch):
    import importlib

    real = importlib.import_module

    def fake(name, *a, **k):
        if name.endswith("_v3") or name.endswith("_v4"):
            raise ImportError("libsomething.so: cannot open shared object file")
        return real(name, *a, **k)

    monkeypatch.setattr(_isa, "_cpu_flags", lambda: set(V4_FLAGS))
    monkeypatch.setattr(importlib, "import_module", fake)
    with pytest.warns(TurboMACEWarning, match="failed to import"):
        assert _isa.select("auto")[0] == "base"


def test_env_override(monkeypatch):
    monkeypatch.setenv("TM_ISA", "base")
    assert _isa.select()[0] == "base"


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_variants_agree_with_base(monkeypatch, precision):
    flags = _isa._cpu_flags()
    model = make_model()
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    base_name, base_mod = _isa.select("base")
    monkeypatch.setattr(_isa, "cpu", base_mod)
    ref = engine_on_oracle_graph(load(prog, precision=precision), o)
    tried = 0
    for name in ("v3", "v4"):
        sel, mod = _isa.select(name)
        if sel != name:
            continue  # not built, or this CPU cannot run it
        monkeypatch.setattr(_isa, "cpu", mod)
        res = engine_on_oracle_graph(load(prog, precision=precision), o)
        tol = 1e-10 if precision == "fp64" else 2e-5
        for k in ("energy", "forces", "stress"):
            scale = max(1.0, np.abs(ref[k]).max())
            assert np.abs(res[k] - ref[k]).max() < tol * scale, (name, k)
        tried += 1
    if not tried:
        pytest.skip("no ISA variant module built or supported on this CPU")
