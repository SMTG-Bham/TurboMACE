"""Conversion of ASE's constraints (:func:`constraints_from_ase`, through ASE's public ``todict()``)."""

from __future__ import annotations

from typing import List

import numpy as np

from .atoms import ExternalForce, FixAtoms, FixCartesian, FixCom, FixedLine, FixedPlane, Hookean
from .base import Constraint
from .bonds import FixBondLengths
from .internals import FixInternals
from .symmetry import FixSymmetry


def constraints_from_ase(atoms, index=0) -> List[Constraint]:
    """The TurboMACE equivalents of ``atoms.constraints`` (read through ASE's public ``todict()``).

    ``FixAtoms``, ``FixCom``, ``FixCartesian``, ``FixedLine``, ``FixedPlane``, ``FixBondLength(s)``, ``FixInternals``, ``Hookean``
    (to an atom or a point, with ``rt``), ``ExternalForce`` and ``FixSymmetry`` are converted; anything else raises
    ``ValueError`` (pass ``constraints=[]`` to ignore the structure's constraints, or the constraints explicitly).
    """
    out = []
    for c in getattr(atoms, "constraints", ()) or ():
        name = type(c).__name__
        try:
            kw = dict(c.todict().get("kwargs", {}))
        except Exception:  # noqa: BLE001 - an ASE constraint without todict
            kw = None
        if kw is None:
            pass
        elif name == "FixAtoms":
            out.append(FixAtoms(indices=kw["indices"]))
            continue
        elif name == "FixCom":
            out.append(FixCom())
            continue
        elif name == "FixCartesian":
            out.append(FixCartesian(kw["a"], kw.get("mask", (True, True, True))))
            continue
        elif name in ("FixedLine", "FixedPlane"):
            out.append((FixedLine if name == "FixedLine" else FixedPlane)(kw["indices"], kw["direction"]))
            continue
        elif name in ("FixBondLengths", "FixBondLength"):
            out.append(FixBondLengths([tuple(p) for p in kw["pairs"]], bondlengths=kw.get("bondlengths")))
            continue
        elif name == "Hookean" and kw.get("rt") is not None and np.size(kw.get("a2")) in (1, 3):
            a2 = kw["a2"]
            a2 = int(a2) if np.size(a2) == 1 else [float(v) for v in np.asarray(a2).reshape(-1)]
            out.append(Hookean(int(kw["a1"]), a2, kw["k"], kw["rt"]))
            continue
        elif name == "ExternalForce":
            out.append(ExternalForce(kw["a1"], kw["a2"], kw["f_ext"]))
            continue
        elif name == "FixSymmetry":
            out.append(FixSymmetry(symprec=kw.get("symprec", 0.01),
                                   adjust_positions=bool(kw.get("adjust_positions", True)),
                                   adjust_cell=bool(kw.get("adjust_cell", True))))
            continue
        elif name == "FixInternals":
            out.append(FixInternals(bonds=kw.get("bonds"), angles_deg=kw.get("angles_deg"),
                                    dihedrals_deg=kw.get("dihedrals_deg"), bondcombos=kw.get("bondcombos")))
            continue
        raise ValueError(f"structure {index}: the ASE constraint {c!r} has no unambiguous TurboMACE equivalent; pass "
                         "constraints=[] to ignore the structures' constraints or give them explicitly "
                         "(turbomace.constraints)")
    return out
