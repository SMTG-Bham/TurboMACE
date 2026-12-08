"""HIP loading and host routing, without substituting a CPU inference engine."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def loader():
    # Exercise the standard-library-only loader without importing the package or
    # replacing it in sys.modules: these tests also run before _core is built.
    source = Path(__file__).resolve().parents[3] / "python" / "turbomace" / "_hip_backend.py"
    spec = importlib.util.spec_from_file_location("hip_availability_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loader_reports_missing_extension(monkeypatch, loader):
    error = ModuleNotFoundError("No module named 'turbomace._hip'", name="turbomace._hip")
    calls = []

    def missing(name):
        calls.append(name)
        raise error

    monkeypatch.setattr(loader, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(loader, "find_spec", lambda name: object() if name == "torch" else None)
    monkeypatch.setattr(loader, "import_module", missing)
    with pytest.raises(RuntimeError, match="HIP extension is not installed") as caught:
        loader.load_backend()
    assert caught.value.__cause__ is error
    assert calls == ["turbomace._hip"]


@pytest.mark.parametrize("error", [
    ModuleNotFoundError("No module named 'hip_dependency'", name="hip_dependency"),
    OSError("HIP shared library could not be loaded"),
])
def test_loader_preserves_dependency_and_initialization_failure(monkeypatch, loader, error):
    def failed(name):
        raise error

    monkeypatch.setattr(loader, "import_module", failed)
    with pytest.raises(RuntimeError, match="could not load.*HIP extension") as caught:
        loader.load_backend()
    assert caught.value.__cause__ is error
    assert str(error) in str(caught.value)
    assert "not installed" not in str(caught.value)


def test_loader_rejects_an_old_development_extension(monkeypatch, loader):
    monkeypatch.setattr(loader, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(NotImplementedError, match="does not implement inference"):
        loader.load_backend()


def test_loader_rejects_inconsistent_inference_metadata(monkeypatch, loader):
    monkeypatch.setattr(loader, "import_module", lambda name: SimpleNamespace(has_inference=True))
    with pytest.raises(RuntimeError, match="lacks HipEngine/HipEngineF32"):
        loader.load_backend()


def test_loader_returns_the_native_backend_and_imports_available_torch_first(monkeypatch, loader):
    extension = SimpleNamespace(has_inference=True, HipEngine=object, HipEngineF32=object)
    calls = []
    monkeypatch.setattr(loader, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(loader, "find_spec", lambda name: object())
    monkeypatch.setattr(loader, "import_module", lambda name: calls.append(name) or extension)
    assert loader.load_backend() is extension
    assert calls == ["torch", "turbomace._hip"]


@pytest.fixture
def frontend(monkeypatch):
    from turbomace import Program, _hip_backend, model

    def forbidden_lowering(*args, **kwargs):
        raise AssertionError("a rejected HIP request reached native engine lowering")

    monkeypatch.setattr(model, "lower", forbidden_lowering)
    return model, Program({}, [], {}), _hip_backend


def test_explicit_hip_request_stops_at_the_scaffold(monkeypatch, frontend):
    model, program, backend = frontend
    monkeypatch.setattr(backend, "import_module", lambda name: SimpleNamespace(has_inference=False))
    with pytest.raises(NotImplementedError, match="does not implement inference"):
        model.TurboMACE(program, device="hip:2", precision="fp32", radial="exact")


def test_explicit_hip_request_reports_absent_extension(monkeypatch, frontend):
    model, program, backend = frontend

    def missing(name):
        raise ModuleNotFoundError(name=name)

    def wrong_runtime():
        pytest.fail("the missing-extension path tried to initialize a ROCm device")

    torch = SimpleNamespace(version=SimpleNamespace(hip="6.3"), cuda=SimpleNamespace(init=wrong_runtime))
    monkeypatch.setattr(backend, "sys", SimpleNamespace(modules={"torch": torch}))
    monkeypatch.setattr(backend, "find_spec", lambda name: None)
    monkeypatch.setattr(backend, "import_module", missing)
    with pytest.raises(RuntimeError, match="HIP extension is not installed"):
        model.load(program, device="hip")


@pytest.mark.parametrize("device", ["hip:-1", "hip:١", "hip0"])
def test_malformed_hip_device_is_rejected_before_loading(monkeypatch, frontend, device):
    model, program, backend = frontend

    def forbidden_import(name):
        raise AssertionError("invalid device triggered a HIP import")

    monkeypatch.setattr(backend, "import_module", forbidden_import)
    with pytest.raises(ValueError, match="device must be"):
        model.load(program, device=device)


@pytest.mark.parametrize("options,message", [
    ({"device": "hip:-1", "radial": "bad", "precision": "bad"}, "device must be"),
    ({"device": "hip", "radial": "bad", "precision": "bad"}, "radial must be"),
    ({"device": "hip", "precision": "fp16"}, "precision must be"),
])
def test_validation_precedes_hip_availability(monkeypatch, frontend, options, message):
    model, program, backend = frontend

    def forbidden_import(name):
        raise AssertionError("invalid options triggered a HIP import")

    monkeypatch.setattr(backend, "import_module", forbidden_import)
    with pytest.raises(ValueError, match=message):
        model.load(program, **options)


def test_existing_backends_do_not_import_native_or_resident_hip():
    from support.process_helpers import run_python

    run_python(r'''
import importlib.abc
import sys

class NoHipImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        # The contract is the absence of the native ROCm extension (and the Torch/ROCm glue built on it);
        # the standard-library-only loader _hip_backend is imported by model.py and loads nothing itself.
        if fullname in ("turbomace._hip", "turbomace._hip_torch"):
            raise AssertionError("existing backend imported HIP: " + fullname)

sys.meta_path.insert(0, NoHipImports())
from turbomace import Program, load, _core

program = Program({"r_max": 4.5, "sh_lmax": 0, "atomic_numbers": [1]}, [], {})
for precision in ("fp64", "fp32"):
    model = load(program, precision=precision)
    assert model.device == "cpu" and not model.is_cuda

# Test the existing unavailable-backend errors without requiring those devices.
_core.has_cuda = False
_core.has_metal = False
for device, message in (("cuda", "without CUDA support"), ("metal", "without Metal support")):
    try:
        load(program, device=device)
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("unavailable backend was accepted: " + device)
assert "turbomace._hip" not in sys.modules
assert "turbomace._hip_torch" not in sys.modules
''')
