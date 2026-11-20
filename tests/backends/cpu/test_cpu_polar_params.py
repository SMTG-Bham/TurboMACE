"""Parameter parsing of the CPU long-range (polar) ops, without the PolarMACE oracle.

Pins what the shared parser (polar_common.hpp, read_lr_params) must keep for the CPU engine: at most 8 GTO widths
per basis with the CPU's message, the widths checked before later parameters are read, and a missing parameter
rejected when the op is added.
"""

import numpy as np
import pytest

from turbomace import _core


def _params(n_dens=2, n_feat=2):
    ints = {
        "multipoles_l": np.array([1], dtype=np.int64),
        "field_l": np.array([1], dtype=np.int64),
        "mode": np.array([0], dtype=np.int64),
        "field_si": np.array([1], dtype=np.int64),
        "energy_si": np.array([0], dtype=np.int64),
        "irreps_in": np.array([2, 0, 1, 2, 1, -1], dtype=np.int64),
        "irreps_out": np.array([4, 0, 1, 4, 1, -1], dtype=np.int64),
    }
    n_f = n_feat * 4
    reals = {
        "kspace_cutoff": np.array([1.5]),
        "field_constant": np.array([1.0]),
        "density_width": np.array([1.0]),
        "dens_sigma2": np.linspace(0.5, 2.0, n_dens),
        "dens_pref": np.ones(2 * n_dens),
        "feat_sigma2": np.linspace(0.5, 2.0, n_feat),
        "feat_pref": np.ones(2 * n_feat),
        "si_feat": np.zeros(2 * n_feat),
        "si_energy": np.zeros(2),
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
    _add(kind, *_params(n_dens=8, n_feat=8))


@pytest.mark.parametrize("kind", ["lr_feat", "lr_energy"])
@pytest.mark.parametrize("basis", ["dens", "feat"])
def test_more_than_eight_widths_rejected(kind, basis):
    ints, reals = _params(**{f"n_{basis}": 9})
    with pytest.raises(RuntimeError, match="polar: more than 8 GTO widths"):
        _add(kind, ints, reals)


def test_widths_checked_before_later_parameters():
    ints, reals = _params(n_dens=9)
    del reals["norms"]
    with pytest.raises(RuntimeError, match="polar: more than 8 GTO widths"):
        _add("lr_energy", ints, reals)


@pytest.mark.parametrize("missing", ["kspace_cutoff", "feat_pref", "rs_tau", "norms"])
def test_missing_parameter_rejected(missing):
    ints, reals = _params()
    del reals[missing]
    with pytest.raises(Exception, match=missing):
        _add("lr_energy", ints, reals)
