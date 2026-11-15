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
