"""The shared element parsers reject source convention changes before writing data."""

import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def datagen():
    path = Path(__file__).resolve().parents[1] / "cpp/dispersion/tools/datagen_common.py"
    spec = importlib.util.spec_from_file_location("dispersion_datagen_common", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Source:
    def __init__(self, text):
        self.contents = text

    def text(self, source, path):
        assert (source, path) == ("fixture", "elements.f90")
        return self.contents


RADII = """
integer, parameter :: max_elem = 2
real(wp), parameter :: covalent_rad_2009(max_elem) = aatoau * [0.3_wp, 0.6_wp]
real(wp), parameter :: covalent_rad_d3(max_elem) = 4.0_wp / 3.0_wp * covalent_rad_2009
rad = covalent_rad_d3(num)
"""
R4R2 = """
integer, parameter :: max_elem = 2
real(wp), parameter :: r4_over_r2(max_elem) = [2.0_wp, 4.0_wp]
real(wp), parameter :: sqrt_z_r4_over_r2(max_elem) = &
    sqrt(0.5_wp * (r4_over_r2 * [(sqrt(real(idum, wp)), idum=1, max_elem)]))
"""


def test_element_parser_values(datagen):
    constants = datagen.Constants(aatoau=2.0, autoaa=0.5, pi=3.14, codata={})
    radii = datagen.parse_covalent_radii(Source(RADII), "fixture", "elements.f90", constants)
    assert radii == [0.7999999999999999, 1.5999999999999999]
    values = datagen.parse_r4r2(Source(R4R2), "fixture", "elements.f90")
    assert values == [1.0, 1.6817928305074292]


@pytest.mark.parametrize("old,new,match", [
    ("max_elem = 2", "max_elem = 3", "length mismatch"),
    ("4.0_wp / 3.0_wp", "1.0_wp", "expression changed"),
    ("rad = covalent_rad_d3(num)", "rad = covalent_rad_2009(num)", "no longer returns"),
])
def test_covalent_parser_rejects_changed_conventions(datagen, old, new, match):
    constants = datagen.Constants(aatoau=2.0, autoaa=0.5, pi=3.14, codata={})
    with pytest.raises(datagen.GenerationError, match=match):
        datagen.parse_covalent_radii(Source(RADII.replace(old, new)), "fixture", "elements.f90", constants)


@pytest.mark.parametrize("old,new,match", [
    ("max_elem = 2", "max_elem = 3", "length mismatch"),
    ("0.5_wp", "0.25_wp", "expression changed"),
])
def test_r4r2_parser_rejects_changed_conventions(datagen, old, new, match):
    with pytest.raises(datagen.GenerationError, match=match):
        datagen.parse_r4r2(Source(R4R2.replace(old, new)), "fixture", "elements.f90")
