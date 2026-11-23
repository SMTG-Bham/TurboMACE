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
    """A misspelt neighbour-list backend raises instead of silently selecting vesin (#476)."""
    tm = load(program)
    with pytest.raises(ValueError, match="neighbor_backend must be one of"):
        TurboMACECalculator(tm, neighbor_backend="nativ")
    assert TurboMACECalculator(tm, neighbor_backend="vesin").neighbors.backend == "vesin"
