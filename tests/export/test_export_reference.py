"""Exporter + torch reference executor vs mace-torch. The reference executor is the FD-checked oracle of the
Chebyshev variant's forces and stress (mace-torch's Chebyshev basis has no autograd); exporter and engine together are
checked on every variant in tests/qualification/test_q1_parity.py."""

import numpy as np
import pytest

from support.model_cases import ENERGY_ONLY
from turbomace.program import Program
from turbomace.reference.executor import compute


def check_fd_forces(prog, o, r, h=1e-5, n_check=4):
    """Forces = -dE/dx by central finite differences (reference executor)."""
    for a in range(n_check):
        for k in range(3):
            pos = o["positions"].copy()
            e = []
            for sgn in (1, -1):
                p = pos.copy()
                p[a, k] += sgn * h
                e.append(compute(prog, p, o["species"], o["edge_index"], o["unit_shifts"],
                                 o["cell"], o["batch"], o["n_systems"])["energy"].sum())
            fd = -(e[0] - e[1]) / (2 * h)
            assert abs(fd - r["forces"][a, k]) < 1e-6 * max(1.0, abs(fd)), (a, k, fd)


@pytest.mark.parametrize("name", ["residual", "chebyshev_basis"])
def test_reference_matches_mace(name, tmp_path, variant_cases):
    for prog, o in variant_cases(name):
        path = tmp_path / f"{name}.tmace"
        prog.save(str(path))
        prog = Program.load(str(path))
        r = compute(prog, o["positions"], o["species"], o["edge_index"], o["unit_shifts"],
                    o["cell"], o["batch"], o["n_systems"], features=o["features"])
        n_atoms = np.bincount(o["batch"])
        # absolute tolerances, scaled up only for models with huge outputs
        se = max(1.0, np.abs(o["energy"] / n_atoms).max())
        sf = max(1.0, np.abs(o["forces"]).max())
        ss = max(1.0, np.abs(o["stress"][:2]).max())
        assert np.abs((o["energy"] - r["energy"]) / n_atoms).max() < 1e-10 * se
        if name in ENERGY_ONLY:
            check_fd_forces(prog, o, r)
            continue
        assert np.abs(o["forces"] - r["forces"]).max() < 1e-9 * sf
        assert np.abs(o["stress"][:2] - r["stress"][:2]).max() < 1e-10 * ss  # periodic
