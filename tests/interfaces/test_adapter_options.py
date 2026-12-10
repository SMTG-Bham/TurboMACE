"""radial / spline_tol on the adapters: applied for a path, explicit mismatches rejected for a loaded model."""

import pytest

from support.helpers import make_model
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.model import as_model


@pytest.fixture(scope="module")
def program():
    return export_model(make_model())


@pytest.fixture
def path(program, tmp_path):
    p = str(tmp_path / "m.tmace")
    program.save(p)
    return p


def test_path_applies_options(path):
    tm = as_model(path, radial="exact", spline_tol=1e-5)
    assert tm.radial == "exact" and tm.spline_tol == 1e-5
    assert TurboMACECalculator(path, radial="exact").model.radial == "exact"
    default = as_model(path)
    assert default.radial == "spline" and default.spline_tol == 1e-7


def test_loaded_model_is_kept_when_unspecified_or_matching(program):
    tm = load(program, radial="exact", spline_tol=1e-6)
    assert as_model(tm) is tm
    assert as_model(tm, radial="exact", spline_tol=1e-6) is tm
    assert TurboMACECalculator(tm).model is tm


def test_loaded_model_rejects_conflicting_options(program):
    tm = load(program)
    with pytest.raises(ValueError, match="radial='exact'.*turbomace.load"):
        as_model(tm, radial="exact")
    with pytest.raises(ValueError, match="spline_tol=1e-05.*turbomace.load"):
        TurboMACECalculator(tm, spline_tol=1e-5)


def test_torchsim_adapter_options(program, path):
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    tm = load(program)
    with pytest.raises(ValueError, match="radial='exact'"):
        TorchSimModel(tm, radial="exact")
    assert TorchSimModel(tm).tm is tm
    assert TorchSimModel(path, radial="exact").tm.radial == "exact"


def test_ase_neighbor_backend_is_checked(program):
    """A misspelt neighbour-list backend raises instead of silently selecting vesin."""
    tm = load(program)
    with pytest.raises(ValueError, match="neighbor_backend must be one of"):
        TurboMACECalculator(tm, neighbor_backend="nativ")
    assert TurboMACECalculator(tm, neighbor_backend="vesin").neighbors.backend == "vesin"


def test_every_load_option_reaches_a_model_loaded_from_a_path(path, program):
    """``as_model`` and the adapters take every option of ``load``: fp32 from a path, among others."""
    z = int(program.meta["atomic_numbers"][0])
    tm = as_model(path, precision="fp32", spline_mem_budget=2**28, num_threads=2, elements=[z])
    assert (tm.precision, tm.spline_mem_budget, tm.num_threads) == ("fp32", 2**28, 2)
    assert TurboMACECalculator(path, precision="fp32").model.precision == "fp32"
    assert as_model(path).precision == "fp64"


def test_loaded_model_rejects_every_conflicting_option(program):
    tm = load(program)
    with pytest.raises(ValueError, match="device='cuda' was passed with an already loaded model on 'cpu'"):
        TurboMACECalculator(tm, device="cuda")
    with pytest.raises(ValueError, match="precision='fp32'.*'fp64'"):
        TurboMACECalculator(tm, precision="fp32")
    with pytest.raises(ValueError, match="num_threads=3"):
        as_model(tm, num_threads=3)
    with pytest.raises(ValueError, match="spline_mem_budget=1"):
        as_model(tm, spline_mem_budget=1)
    with pytest.raises(ValueError, match="elements=.*prepares a model while loading"):
        as_model(tm, elements=[1])
    same = dict(device="cpu", precision="fp64", radial=tm.radial, spline_tol=tm.spline_tol,
                spline_mem_budget=tm.spline_mem_budget, num_threads=tm.num_threads)
    assert as_model(tm, **same) is tm and TurboMACECalculator(tm, **same).model is tm


def test_ase_calculator_rejects_unknown_keywords(program):
    """A misspelt option raises instead of landing in ``calc.parameters``; ASE's own keywords still pass."""
    tm = load(program)
    with pytest.raises(TypeError, match="'splin_tol'"):
        TurboMACECalculator(tm, splin_tol=1e-9)
    calc = TurboMACECalculator(tm, label="run")
    assert calc.label == "run" and dict(calc.parameters) == {}


def test_device_names_and_metal_precision():
    """``"cuda"`` matches any CUDA model, an index only itself, torch's ``"mps"`` the Metal device; a Metal path loads
    in fp32 unless told otherwise (the Metal backend itself is not exercised here)."""
    from turbomace.model import _same_device, default_precision

    assert _same_device("cuda", "cuda:1") and _same_device("cuda:1", "cuda:1") and not _same_device("cuda:0", "cuda:1")
    assert _same_device("mps", "metal") and _same_device("cpu", "cpu") and not _same_device("cpu", "cuda:0")
    assert default_precision("metal") == default_precision("mps") == "fp32"
    assert default_precision("cpu") == default_precision("cuda:1") == "fp64"


def test_torchsim_load_options(program, path):
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    assert TorchSimModel(path, precision="fp32").tm.precision == "fp32"
    with pytest.raises(ValueError, match="precision='fp32'"):
        TorchSimModel(load(program), precision="fp32")


def test_drivers_take_the_load_options(program, path):
    """MD, Relaxation, pimd, ipi.serve and SwapMonteCarlo load a path with every option of ``load`` and check a loaded
    model against them, by the adapters' rule."""
    from turbomace.md import MD
    from turbomace.md.swap import SwapMonteCarlo
    from turbomace.relax import Relaxation

    for cls in (MD, Relaxation):
        tm = cls(path, precision="fp32", radial="exact", num_threads=2)._resolve_model()
        assert (tm.precision, tm.radial, tm.num_threads) == ("fp32", "exact", 2), cls
        assert cls(path)._resolve_model().precision == "fp64"
        with pytest.raises(ValueError, match="precision='fp32'"):
            cls(load(program), precision="fp32")
    swap = SwapMonteCarlo(path, precision="fp32")
    assert swap.model.precision == "fp32"
    with pytest.raises(ValueError, match="radial='exact'"):
        SwapMonteCarlo(load(program), radial="exact")


def test_drivers_refuse_load_options_for_other_potentials(program):
    """A composite potential is built from loaded models: load options given with one raise instead of being
    ignored."""
    from turbomace.composition import SumModel
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    tm = load(program)
    combined = SumModel(tm, tm)
    for cls in (MD, Relaxation):
        with pytest.raises(ValueError, match="precision configure a TurboMACE model loaded from a path"):
            cls(combined, precision="fp32")
        assert cls(combined)._resolve_model() is combined


def test_pimd_and_ipi_pass_the_load_options(program, path, monkeypatch):
    """``pimd`` and ``ipi.serve`` hand their load options to ``resolve_potential`` (checked without running them)."""
    import turbomace.model as model_mod
    from turbomace import ipi
    from turbomace.pimd import driver

    seen = []

    class Stop(Exception):
        pass

    def fake(model, frontend, needs=(), **opts):
        seen.append((frontend, opts))
        raise Stop

    monkeypatch.setattr(model_mod, "resolve_potential", fake)
    monkeypatch.setattr(driver, "resolve_potential", fake, raising=False)
    from ase.build import molecule

    with pytest.raises(Stop):
        driver.pimd(molecule("H2O"), path, beads=2, steps=1, precision="fp32", radial="exact")
    with pytest.raises(Stop):
        ipi.serve(path, molecule("H2O"), port=1, precision="fp32", num_threads=3)
    assert seen[0][1]["precision"] == "fp32" and seen[0][1]["radial"] == "exact"
    assert seen[1][1]["precision"] == "fp32" and seen[1][1]["num_threads"] == 3


def test_ipi_serve_counts_the_requests_until_exit(program, monkeypatch):
    """``ipi.serve`` answers every request of ASE's socket client (stood in for here) and closes it."""
    from ase.build import molecule
    from ase.calculators import socketio

    from turbomace import ipi

    seen = []

    class Client:
        def __init__(self, **kw):
            seen.append(kw)

        def irun(self, atoms, use_stress):
            seen.append(use_stress)
            for _ in range(3):
                yield

        def close(self):
            seen.append("closed")

    monkeypatch.setattr(socketio, "SocketClient", Client)
    stats = ipi.serve(load(program), molecule("H2O"), unixsocket="tm", timeout=2.0)
    assert stats.requests == 3 and stats.seconds >= 0.0
    assert seen[0]["unixsocket"] == "tm" and seen[0]["timeout"] == 2.0 and seen[1:] == [False, "closed"]


@pytest.mark.parametrize("seconds, rate", [(1.5, "2.0"), (0.0, "0.0")])
def test_ipi_command_loads_the_model_and_serves_the_structure(tmp_path, monkeypatch, capsys, seconds, rate):
    from ase.build import molecule
    from ase.io import write

    import turbomace
    from turbomace import ipi

    xyz = tmp_path / "init.xyz"
    write(xyz, molecule("H2O"))
    loaded, served = [], []
    monkeypatch.setattr(turbomace, "load", lambda path, **kw: loaded.append((path, kw)) or "model")
    monkeypatch.setattr(ipi, "serve", lambda model, atoms, **kw: served.append((model, atoms, kw))
                        or ipi.ClientStats(requests=3, seconds=seconds))
    ipi.main(["--model", "m.tmace", "--structure", str(xyz), "--port", "31415", "--precision", "fp32"])
    assert loaded == [("m.tmace", {"device": "cpu", "precision": "fp32"})]
    (model, atoms, kw), = served
    assert model == "model" and atoms.get_chemical_formula() == "H2O"
    assert kw == {"unixsocket": None, "host": "localhost", "port": 31415, "timeout": None}
    assert f"turbomace-ipi: 3 requests in {seconds:.6f} s ({rate} per second)" in capsys.readouterr().out
