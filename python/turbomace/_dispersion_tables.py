"""Functional parameters of the D3 zero damping and of DFT-D2 (#550).

D3 zero damping (Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010), Table of fitted values):
``s6 = 1``, ``rs8 = 1`` and, per functional, ``rs6`` (the radii scaling ``s_r,6``) and ``s8``.

DFT-D2 (Grimme, J. Comput. Chem. 27, 1787 (2006)): the global scaling ``s6`` of each functional of the paper;
``d = 20`` is fixed. The C6 and R0 of the elements are in ``cpp/dispersion/src/core/d2_data.hpp``.

The zero-damping values were typed from the paper and then checked against simple-dftd3 (the same numbers, and
energies, gradients and virials equal to rounding). The DFT-D2 values are checked against an independent NumPy
sum. Pass ``parameters=`` for any other functional or to use a table of your own.
"""

# functional -> (rs6, s8) of the zero damping
D3_ZERO = {
    "pbe": (1.217, 0.722),
    "b3lyp": (1.261, 1.703),
    "blyp": (1.094, 1.682),
    "bp86": (1.139, 1.683),
    "tpss": (1.166, 1.105),
    "pbe0": (1.287, 0.928),
    "revpbe": (0.923, 1.010),
    "b97d": (0.892, 0.909),
}

# D3M (Smith, Burns, Patkowski and Sherrill, J. Phys. Chem. Lett. 7, 2197 (2016)): the modified zero damping D3M(0)
# and the reparametrised rational damping D3M(BJ). The values were read through the public interface of simple-dftd3
# 1.7.0 (a black-box oracle, #550) and are pinned in tests/fixtures/dispersion/d3m_parameters.json; energies,
# gradients and virials agree with that implementation (tests/dispersion/test_dispersion_d3m.py).
# functional -> (s6, rs6, s8, bet) of D3M(0); ``rs8 = 1``, alpha = 14
D3M_ZERO = {
    "b2plyp": (0.64, 1.313134, 0.717543, 0.016035),
    "b3lyp": (1.0, 1.338153, 1.532981, 0.013988),
    "b97d": (1.0, 1.151808, 1.020078, 0.035964),
    "blyp": (1.0, 1.279637, 1.841686, 0.01437),
    "bp86": (1.0, 1.23346, 1.945174, 0.0),
    "lcwpbe": (1.0, 1.366361, 1.280619, 0.00316),
    "pbe": (1.0, 2.340218, 0.0, 0.129434),
    "pbe0": (1.0, 2.077949, 8.1e-05, 0.116755),
}

# functional -> (s6, s8, a1, a2) of D3M(BJ); a2 in bohr
D3M_BJ = {
    "b2plyp": (0.64, 0.67282, 0.486434, 3.656466),
    "b3lyp": (1.0, 1.466677, 0.278672, 4.606311),
    "b97d": (1.0, 1.206988, 0.240184, 3.864426),
    "blyp": (1.0, 1.875007, 0.448486, 3.610679),
    "bp86": (1.0, 3.140281, 0.82185, 2.728151),
    "lcwpbe": (1.0, 0.906564, 0.563761, 3.59368),
    "pbe": (1.0, 0.35894, 0.012092, 5.938951),
    "pbe0": (1.0, 0.528823, 0.007912, 6.162326),
}

# functional -> s6 of DFT-D2
D2_S6 = {"pbe": 0.75, "blyp": 1.2, "bp86": 1.05, "tpss": 1.0, "b3lyp": 1.05, "b97d": 1.25}

ALIASES = {"b-p86": "bp86", "bp": "bp86", "b97-d": "b97d", "b97d2": "b97d", "pbe1pbe": "pbe0", "lc-wpbe": "lcwpbe"}


def key(name: str) -> str:
    """The table key of a functional name: lower case, no hyphens, aliases resolved."""
    k = name.strip().lower()
    k = ALIASES.get(k, k)
    k = k.replace("-", "")
    return ALIASES.get(k, k)