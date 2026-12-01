"""Parameter parsing of the CPU long-range (polar) ops, without the PolarMACE oracle.

Pins what the shared parser (polar_common.hpp, read_lr_params) must keep for the CPU engine: at most 8 GTO widths
per basis with the CPU's message, the widths checked before later parameters are read, and a missing parameter
rejected when the op is added. The ops' irreps must have the layout the exporter writes (two spin channels of
l = 0..l_max, the features one copy per width; #478): any other layout is refused when the op is added instead of
being read and written out of bounds, and so is a parameter array of another size than the exporter writes.
"""

import numpy as np
import pytest

from turbomace import _core


def _irreps(nchan, lmax, mul):
    return np.array([[mul, l, 1 if l % 2 == 0 else -1] for _ in range(nchan) for l in range(lmax + 1)],
                    dtype=np.int64).ravel()


def _params(n_dens=2, n_feat=2, kind="lr_feat", ld=1, lf=1):
    """Parameters with the sizes the exporter writes (export/polar.py) for multipoles up to ld and features up to lf."""
    ints = {
        "multipoles_l": np.array([ld], dtype=np.int64),
        "field_l": np.array([lf], dtype=np.int64),
        "mode": np.array([0], dtype=np.int64),
        "field_si": np.array([1], dtype=np.int64),
        "energy_si": np.array([0], dtype=np.int64),
        "irreps_in": _irreps(2 if kind == "lr_feat" else 1, ld, 1),
    }
    if kind == "lr_feat":
        ints["irreps_out"] = _irreps(2, lf, n_feat)
    n_f = n_feat * (lf + 1) ** 2
    reals = {
        "kspace_cutoff": np.array([1.5]),
        "field_constant": np.array([1.0]),
        "density_width": np.array([1.0]),
        "dens_sigma2": np.linspace(0.5, 2.0, n_dens),
        "dens_pref": np.ones(2 * n_dens),
        "feat_sigma2": np.linspace(0.5, 2.0, n_feat),
        "feat_pref": np.ones(2 * n_feat),
        "si_feat": np.zeros((min(ld, lf) + 1) * n_feat),
        "si_energy": np.zeros(ld + 1),
        "rs_feat_offset": np.array([0.1]),
        "rs_energy_offset": np.array([0.02]),
        "rs_l0": np.ones(n_feat),
        "rs_l1": np.ones(n_feat),
        "rs_tau": np.ones(n_feat),
        "ext_matrix": np.zeros(4 * n_f),
        "norms": np.ones(n_f),
    }
    return ints, reals


def _add(kind, ints, reals):
    engine = _core.Engine(4, 1, 1, 5.0)
    engine.add_op(kind, [0], 1, ints, reals)
    return engine


@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
def test_eight_widths_accepted(kind):
    _add(kind, *_params(n_dens=8, n_feat=8, kind=kind))


@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
@pytest.mark.parametrize("basis", ["dens", "feat"])
def test_more_than_eight_widths_rejected(kind, basis):
    ints, reals = _params(**{f"n_{basis}": 9}, kind=kind)
    with pytest.raises(RuntimeError, match="polar: more than 8 GTO widths"):
        _add(kind, ints, reals)


def test_widths_checked_before_later_parameters():
    ints, reals = _params(n_dens=9, kind="lr_energy")
    del reals["norms"]
    with pytest.raises(RuntimeError, match="polar: more than 8 GTO widths"):
        _add("lr_energy", ints, reals)


@pytest.mark.parametrize("missing", ["kspace_cutoff", "feat_pref", "rs_tau", "norms"])
def test_missing_parameter_rejected(missing):
    ints, reals = _params(kind="lr_energy")
    del reals[missing]
    with pytest.raises(Exception, match=missing):
        _add("lr_energy", ints, reals)


@pytest.mark.parametrize("ld,lf", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
def test_exported_layout_accepted(kind, ld, lf):
    _add(kind, *_params(kind=kind, ld=ld, lf=lf))


# (array, wrong length with ld = lf = 1 and two widths, the expected count in the message)
BAD_SIZES = [("si_feat", 3, "expected 4"), ("si_energy", 1, "expected 2"), ("rs_l0", 1, "expected 2"),
             ("rs_l1", 3, "expected 2"), ("rs_tau", 0, "expected 2"), ("ext_matrix", 8, "expected 32"),
             ("norms", 4, "expected 8")]


@pytest.mark.parametrize("name,size,msg", BAD_SIZES)
@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
def test_wrong_array_size_rejected(kind, name, size, msg):
    """The ops index these arrays by (l, width) and feature column without bounds checks (#478)."""
    ints, reals = _params(kind=kind)
    reals[name] = np.ones(size)
    with pytest.raises(RuntimeError, match=f"polar: {name} has {size} values; {msg}"):
        _add(kind, ints, reals)


# (kind, attribute, irreps, the part of the message): one spin channel where two are read, two where one is, the widths
# as the multiplicity of the multipoles, a wrong l, a wrong multiplicity, empty
BAD = [
    ("lr_feat", "irreps_out", [4, 0, 1, 4, 1, -1], "irreps_out is 4x0e\\+4x1o \\(2 blocks\\); expected 2x0e\\+2x1o\\+2x0e\\+2x1o"),
    ("lr_feat", "irreps_in", [1, 0, 1, 1, 1, -1], "irreps_in is 1x0e\\+1x1o \\(2 blocks\\); expected 1x0e\\+1x1o\\+1x0e\\+1x1o"),
    ("lr_feat", "irreps_in", [2, 0, 1, 2, 1, -1], "irreps_in is 2x0e\\+2x1o"),
    ("lr_feat", "irreps_in", [1, 0, 1, 1, 2, 1, 1, 0, 1, 1, 1, -1], "irreps_in is 1x0e\\+1x2e\\+1x0e\\+1x1o"),
    ("lr_feat", "irreps_out", [3, 0, 1, 3, 1, -1, 3, 0, 1, 3, 1, -1], "irreps_out is 3x0e.*; expected 2x0e.*2 copies per block"),
    ("lr_energy", "irreps_in", [1, 0, 1, 1, 1, -1, 1, 0, 1, 1, 1, -1], "expected 1x0e\\+1x1o \\(1 spin channel"),
    ("lr_energy", "irreps_in", [1, 0, 1], "irreps_in is 1x0e \\(1 block\\)"),
    ("lr_energy", "irreps_in", [], "irreps_in is empty"),
]


@pytest.mark.parametrize("kind,attr,irreps,msg", BAD)
def test_wrong_layout_rejected(kind, attr, irreps, msg):
    ints, reals = _params(kind=kind)
    ints[attr] = np.array(irreps, dtype=np.int64)
    with pytest.raises(RuntimeError, match=f"{kind}: .*{msg}"):
        _add(kind, ints, reals)


@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
def test_multipoles_beyond_l1_rejected(kind):
    ints, reals = _params(kind=kind)
    ints["multipoles_l"][0] = 2
    ints["irreps_in"] = _irreps(2 if kind == "lr_feat" else 1, 2, 1)
    with pytest.raises(RuntimeError, match="polar: multipoles and field features up to l = 1 are supported, got multipoles_l = 2"):
        _add(kind, ints, reals)
