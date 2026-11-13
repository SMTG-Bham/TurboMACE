"""Invalid simulation controls fail before loading a model or admitting structures."""

import pytest

from turbomace.md import MD
from turbomace.relax import Relaxation


@pytest.mark.parametrize("driver", [MD, Relaxation])
@pytest.mark.parametrize("name", ["max_atoms", "max_systems"])
@pytest.mark.parametrize("value", [0, -1, 1.5, float("nan"), float("inf")])
def test_invalid_batch_limits(driver, name, value):
    with pytest.raises(ValueError, match=name):
        driver._run_with_options([], None, **{name: value})


@pytest.mark.parametrize("value", [0, -1, 1.5, float("nan"), float("inf")])
def test_invalid_serial_threshold(value):
    with pytest.raises(ValueError, match="serial_atoms"):
        Relaxation(None, serial_atoms=value).run([])


@pytest.mark.parametrize("name,value", [
    ("fmax", float("inf")), ("fmax", float("nan")),
    ("steps", 1.5), ("steps", float("inf")), ("steps", float("nan")),
])
def test_invalid_relaxation_controls(name, value):
    with pytest.raises(ValueError, match=name):
        Relaxation._run_with_options([], None, **{name: value})


@pytest.mark.parametrize("value", [float("inf"), float("nan"), "high"])
def test_invalid_cell_pressure(value):
    from turbomace.relax import ExpCell

    with pytest.raises(ValueError, match="pressure"):
        ExpCell(pressure=value)


@pytest.mark.parametrize("name", ["steps", "log_interval", "trajectory_interval"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_md_intervals(name, value):
    with pytest.raises(ValueError, match=name):
        MD._run_with_options([], None, **{name: value})
