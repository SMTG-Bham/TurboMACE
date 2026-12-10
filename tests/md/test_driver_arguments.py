"""Invalid simulation controls fail before loading a model or admitting structures."""

import pytest

from turbomace.md import MD
from turbomace.relax import Relaxation


@pytest.mark.parametrize("driver,name,value", [(MD, "max_atoms", 0), (MD, "max_systems", 1.5),
                                               (Relaxation, "max_systems", float("nan")),
                                               (Relaxation, "max_atoms", float("inf"))])
def test_invalid_batch_limits(driver, name, value):
    with pytest.raises(ValueError, match=name):
        driver._run_with_options([], None, **{name: value})


def test_invalid_serial_threshold():
    with pytest.raises(ValueError, match="serial_atoms"):
        Relaxation(None, serial_atoms=0).run([])


@pytest.mark.parametrize("name,value", [("fmax", float("nan")), ("steps", 1.5)])
def test_invalid_relaxation_controls(name, value):
    with pytest.raises(ValueError, match=name):
        Relaxation._run_with_options([], None, **{name: value})


def test_invalid_cell_pressure():
    from turbomace.relax import ExpCell

    with pytest.raises(ValueError, match="pressure"):
        ExpCell(pressure=float("inf"))


def test_metal_state_device_reasons_md():
    """Why a Metal MD run keeps the float64 host state, checked in order: components without a float32 device state,
    constraints, replica exchange, HMA, polar and MACELES models."""
    from types import SimpleNamespace

    from turbomace.md import MTK, NPT, NVE, NVT, Bussi, Langevin, NoseHooverChain, ReplicaExchange
    from turbomace.md.driver import _mps_unsupported

    plain = SimpleNamespace()
    assert _mps_unsupported(plain, NVT(Langevin()), [[]], None, None) is None
    assert _mps_unsupported(plain, NVE(), [], None, None) is None
    assert _mps_unsupported(plain, NVT(NoseHooverChain()), [[]], None, None) == "NoseHooverChain"
    assert _mps_unsupported(plain, NPT(Bussi(), MTK()), [[]], None, None) == "MTK"
    assert _mps_unsupported(plain, NVT(Langevin()), [[], [("constraint", {})]], None, None) == "constraints"
    assert _mps_unsupported(plain, NVT(Langevin()), [[]], None, ReplicaExchange(5)) == "replica exchange"
    assert _mps_unsupported(plain, NVT(Langevin()), [[]], object(), None) == "hma"
    assert _mps_unsupported(SimpleNamespace(is_polar=True), NVT(Langevin()), [[]], None, None) == "polar models"
    assert _mps_unsupported(SimpleNamespace(is_les=True), NVT(Langevin()), [[]], None, None) == "MACELES models"


def test_metal_state_device_reasons_relax():
    from types import SimpleNamespace

    from turbomace.relax import FIRE, GPMin, NoCell
    from turbomace.relax.driver import _mps_unsupported

    plain = SimpleNamespace()
    assert _mps_unsupported(plain, FIRE(), NoCell(), [[]]) is None
    assert _mps_unsupported(plain, GPMin(), NoCell(), [[]]) == "GPMin"
    assert _mps_unsupported(plain, FIRE(), NoCell(), [[("constraint", {})]]) == "constraints"
    assert _mps_unsupported(SimpleNamespace(is_polar=True), FIRE(), NoCell(), [[]]) == "polar models"
    assert _mps_unsupported(SimpleNamespace(is_les=True), FIRE(), NoCell(), [[]]) == "MACELES models"
