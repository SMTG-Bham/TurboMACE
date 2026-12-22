"""turbomace._core_loader's choice of extension module, with stand-in CUDA modules and no NVIDIA libraries."""

import ctypes
import importlib.metadata
import sys

import pytest
import torch

import turbomace
from turbomace import _core_loader as loader

VERSION = importlib.metadata.version("turbomace")


@pytest.fixture
def install(monkeypatch, tmp_path):
    """``install(major, body, version)`` puts a CUDA module of that major on the path; ``_core`` counts as not loaded."""
    monkeypatch.setattr(turbomace, "_core", turbomace._core)  # restored afterwards, as is sys.modules' entry
    monkeypatch.delitem(sys.modules, "turbomace._core")
    monkeypatch.setattr(loader, "cuda_unavailable_reason", None)
    monkeypatch.setattr(loader, "_preload", lambda major, dirs: None)
    monkeypatch.delenv("TM_CUDA_MODULE", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(turbomace, "__path__", [*turbomace.__path__, str(tmp_path)])

    def put(major, body="", version=VERSION):
        if major == "13":
            (tmp_path / "_core_cuda13.py").write_text(body)
        else:
            package = tmp_path / "turbomace_cuda12"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "_core_cuda12.py").write_text(body)
            info = tmp_path / f"turbomace_cuda12-{version}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: turbomace-cuda12\nVersion: {version}\n")

    yield put
    for name in ("turbomace._core_cuda13", "turbomace_cuda12._core_cuda12", "turbomace_cuda12"):
        sys.modules.pop(name, None)


def loaded():
    return getattr(sys.modules.get("turbomace._core"), "__name__", None)


@pytest.mark.parametrize("cuda,name", [("13.0", "turbomace._core_cuda13"), ("12.8", "turbomace_cuda12._core_cuda12"),
                                       (None, "turbomace._core_cuda13")])
def test_module_follows_the_cuda_major_of_pytorch(install, monkeypatch, cuda, name):
    install("13")
    install("12")
    monkeypatch.setattr(torch.version, "cuda", cuda)
    loader.load_core()
    assert loaded() == name and turbomace._core is sys.modules[name] and loader.cuda_unavailable_reason is None


def test_nothing_to_choose(install, monkeypatch):
    loader.load_core()  # no CUDA module installed
    assert loaded() is None and loader.cuda_unavailable_reason is None
    install("13")
    monkeypatch.setenv("TM_CUDA_MODULE", "0")
    loader.load_core()
    assert loaded() is None and "TM_CUDA_MODULE=0" in loader.cuda_unavailable_reason
    monkeypatch.setitem(sys.modules, "turbomace._core", object())  # loaded already: left alone
    monkeypatch.setattr(loader, "_find", lambda name: pytest.fail("looked for a module"))
    loader.load_core()


@pytest.mark.parametrize("cuda,hint", [("12.8", True), ("11.8", False)])
def test_other_cuda_major_is_refused_with_a_hint(install, monkeypatch, cuda, hint):
    install("13")
    monkeypatch.setattr(torch.version, "cuda", cuda)
    loader.load_core()
    reason = loader.cuda_unavailable_reason
    assert loaded() is None and f"CUDA {cuda[:2]} build" in reason and ("turbomace[cuda12]" in reason) == hint


def test_failures_are_reported(install, monkeypatch):
    """An add-on of another version, a library that is missing, then the driver."""
    install("12", version="0.0.1")
    install("13", "raise ImportError('libcufft.so.12: cannot open')")
    monkeypatch.setattr(torch.version, "cuda", None)
    loader.load_core()
    reason = loader.cuda_unavailable_reason
    assert loaded() is None and "libcufft.so.12" in reason and "0.0.1 does not match" in reason
    monkeypatch.setattr(loader.importlib, "import_module",
                        lambda name: (_ for _ in ()).throw(ImportError("libcuda.so.1: cannot open")))
    loader.load_core()
    assert "NVIDIA driver" in loader.cuda_unavailable_reason
    assert loader._version("no-such-distribution") is None and not loader._find("turbomace._core.nothing")


def test_cuda_major_is_read_without_importing_torch(monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "torch"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('imported')")
    assert loader._torch_cuda_major() is None  # no version.py
    for text, major in (("cuda: Optional[str] = '13.0'\n", "13"), ("cuda = \"12.8\"\n", "12"), ("cuda = None\n", None)):
        (package / "version.py").write_text(text)
        assert loader._torch_cuda_major() == major
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda name: None)
    assert loader._torch_cuda_major() is None


def test_libraries_come_from_the_path_then_the_nvidia_packages(monkeypatch, tmp_path):
    lib = tmp_path / "nvidia" / "cu13" / "lib"
    lib.mkdir(parents=True)
    names = loader._NVIDIA_LIBS["13"]
    for name in names[1:3]:
        (lib / name).touch()
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    dirs = loader._nvidia_lib_dirs()
    assert dirs == [str(lib)]
    opened = []

    def cdll(name, mode):
        opened.append(name)
        if name in (names[1], names[2], names[3], str(lib / names[2])):  # not on the path; one file does not load
            raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    loader._preload("13", dirs)
    assert opened == [names[0], names[1], str(lib / names[1]), names[2], str(lib / names[2]), names[3], names[4]]
