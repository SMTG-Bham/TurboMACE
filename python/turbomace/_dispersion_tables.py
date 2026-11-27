"""Functional parameters of the D3 zero damping and of DFT-D2 (#550).

D3 zero damping (Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104 (2010), Table of fitted values):
``s6 = 1``, ``rs8 = 1`` and, per functional, ``rs6`` (the radii scaling ``s_r,6``) and ``s8``.

DFT-D2 (Grimme, J. Comput. Chem. 27, 1787 (2006)): the global scaling ``s6`` of each functional of the paper;
``d = 20`` is fixed. The C6 and R0 of the elements are in ``cpp/dispersion/src/core/d2_data.hpp``.

These values were typed from the papers and are not cross-checked against a reference implementation (none was
installed when they were added); pass ``parameters=`` for any other functional or to use a table of your own.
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

# functional -> s6 of DFT-D2
D2_S6 = {"pbe": 0.75, "blyp": 1.2, "bp86": 1.05, "tpss": 1.0, "b3lyp": 1.05, "b97d": 1.25}

ALIASES = {"b-p86": "bp86", "bp": "bp86", "b97-d": "b97d", "b97d2": "b97d", "pbe1pbe": "pbe0"}


def key(name: str) -> str:
    """The table key of a functional name: lower case, no hyphens, aliases resolved."""
    k = name.strip().lower()
    k = ALIASES.get(k, k)
    k = k.replace("-", "")
    return ALIASES.get(k, k)