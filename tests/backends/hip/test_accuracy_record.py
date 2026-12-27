"""Host unit checks of the scalar diagnostics saved by the HIP tests. No device is exercised."""

import json

import numpy as np
import pytest

from support.hip_accuracy import compare_fp64


def _arrays():
    return dict(energy=np.array([4.0, 0.2]), forces=np.zeros((3, 3)), stress=np.zeros((2, 3, 3)))


def _compare(data, properties):
    compare_fp64(data, _arrays(), radial="spline", variant="test", head="b",
                 tables={"cpu": {"radial 2 cubic": 32}, "hip": {"radial 2 cubic": 64}},
                 record=lambda key, value: properties.append((key, json.loads(value))))


def test_worst_component_and_scale():
    data = _arrays()
    data["energy"][1] += 2e-9
    data["forces"][2, 1] = -1e-9
    props = []
    _compare(data, props)
    (key, row), = props
    assert key == "turbomace.hip.fp64.spline"
    assert (row["variant"], row["head"]) == ("test", "b")
    assert row["radial_bytes"]["hip"] == {"radial 2 cubic": 64}
    assert row["limit"] == 1e-9
    assert row["errors"]["energy"]["index"] == [1]
    assert row["errors"]["energy"]["scale"] == 4.0
    assert row["errors"]["energy"]["scaled"] == pytest.approx(5e-10, abs=1e-17)
    assert row["errors"]["forces"] == dict(index=[2, 1], cpu=0.0, hip=-1e-9, scale=1.0, absolute=1e-9, scaled=1e-9)
    assert row["errors"]["stress"]["scaled"] == 0.0


def test_failed_stress_comparison_is_recorded():
    data = _arrays()
    data["stress"][1, 2, 2] = 1.104e-9
    props = []
    with pytest.raises(AssertionError, match=r"stress\(1, 2, 2\) relative error .*radial modes and bytes"):
        _compare(data, props)
    assert props[0][1]["errors"]["stress"]["scaled"] == 1.104e-9


@pytest.mark.parametrize("mutation", [np.inf, np.nan, -np.inf])
def test_nonfinite_output_cannot_qualify(mutation):
    data = _arrays()
    data["forces"][0, 0] = mutation
    with pytest.raises(AssertionError, match="non-finite forces"):
        _compare(data, [])


def test_broadcasting_cannot_hide_missing_force_rows():
    data = _arrays()
    data["forces"] = data["forces"][:1]
    with pytest.raises(AssertionError, match="forces"):
        _compare(data, [])


def test_cpu_provenance_matches_the_actual_module():
    import hashlib
    from pathlib import Path

    from support.hip_accuracy import cpu_reference
    from turbomace import _isa

    image = Path(_isa.cpu.__file__)
    reference = cpu_reference()
    assert (reference["isa"], reference["file"]) == (_isa.name, image.name)
    assert reference["sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
    assert reference["compile_features"] == getattr(_isa.cpu, "cpu_compile_features", None)
