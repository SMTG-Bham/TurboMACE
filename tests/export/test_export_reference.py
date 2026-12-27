"""Exporter + torch reference executor vs mace-torch. The reference executor is the FD-checked oracle of the
Chebyshev variant's forces and stress (mace-torch's Chebyshev basis has no autograd); exporter and engine together are
checked on every variant in tests/qualification/test_q1_parity.py."""

import numpy as np
import pytest

from support.model_cases import ENERGY_ONLY, variant_export
from support.process_helpers import python_env, run_python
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


FRESH = """
import sys, torch
from ase import Atoms
from turbomace.bloch import force_constants
allowed = getattr(torch.serialization, "get_safe_globals", list)
if sys.argv[2] == "True":
    torch.serialization.add_safe_globals([slice])
before = set(allowed())
force_constants(sys.argv[1], Atoms("HO", positions=[[0, 0, 0], [1, 1, 1]], cell=[3, 3, 3], pbc=True), [[0, 0, 0]])
assert set(allowed()) == before
"""


@pytest.mark.parametrize("allowed", [False, True])
def test_a_fresh_process_needs_no_override_of_weights_only_loading(allowed, tmp_path):
    """e3nn 0.4 unpickles its own constants on import, which PyTorch 2.6 refuses by default. The tests run with
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD, a user's process does not. PyTorch's allowed globals stay the caller's."""
    if allowed and not hasattr(__import__("torch").serialization, "add_safe_globals"):
        pytest.skip("PyTorch without allowed globals")
    variant_export("residual").save(tmp_path / "model.tmace")
    run_python(FRESH, tmp_path / "model.tmace", allowed, env=python_env(remove=["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]))


def _export_selector(tp):
    from types import SimpleNamespace
    from turbomace.export.mace_export import Exporter, _irreps

    prog = Program(meta={}, ops=[], tensors={})
    Exporter.emit_elem_linear(SimpleNamespace(prog=prog), "x", "h", tp, _irreps(tp.irreps_in1),
                              _irreps(tp.irreps_out), tp.irreps_in2.dim)
    return prog


@pytest.mark.parametrize("normalization", ["component", "norm"])
def test_selector_basis_matches_the_dense_probe(monkeypatch, normalization):
    """All m, a repeated output, a missing path, opposite parities and unequal multiplicities."""
    import torch
    from e3nn import o3
    from turbomace.export import mace_export as ex

    tp = o3.FullyConnectedTensorProduct("3x0e+2x1o+1x1e+2x3o", "4x0e", "2x1e+1x2e+2x1o+3x3o+1x0e+1x1o",
                                       irrep_normalization=normalization).double()
    with torch.no_grad():
        tp.weight.copy_(torch.linspace(-0.9, 0.8, tp.weight.numel(), dtype=torch.float64))
        tp.weight_view_for_instruction(0)[:, 1, :] = 0  # one path is absent on element 1
    args = (tp, ex._irreps(tp.irreps_in1), ex._irreps(tp.irreps_out), 4)
    rows = ex._selector_rows(*args)
    assert len(rows) == tp.irreps_in1.dim and set(rows) == {0, 1, 2}
    got = _export_selector(tp)
    monkeypatch.setattr(ex, "_selector_rows", lambda *args: None)
    reference = _export_selector(tp)
    assert got.ops == reference.ops
    assert got.tensors.keys() == reference.tensors.keys()
    for key, value in got.tensors.items():
        np.testing.assert_array_equal(value, reference.tensors[key])


def test_selector_uses_dense_probes_for_other_maps():
    from e3nn import o3
    from turbomace.export import mace_export as ex

    class Custom(o3.FullyConnectedTensorProduct):
        pass

    for tp in (Custom("2x1o", "2x0e", "3x1o"),
               o3.FullyConnectedTensorProduct("2x1o+1x1o", "2x0e", "3x1o"),
               o3.FullyConnectedTensorProduct("2x0e", "2x0e", "3x0e")):
        assert ex._selector_rows(tp, ex._irreps(tp.irreps_in1), ex._irreps(tp.irreps_out), 2) is None


def test_simultaneous_probe_checks_nonzero_m():
    from turbomace.export.mace_export import _dense_to_paths

    ir = [[2, 1, -1]]
    rows = np.array([0, 1, 0, 1, 0, 1])
    response = np.eye(2)[:, rows]
    _dense_to_paths(response, ir, ir, probe_rows=rows)
    response[0, 5] += 1.e-9
    with pytest.raises(RuntimeError, match="not irrep-block structured"):
        _dense_to_paths(response, ir, ir, probe_rows=rows)
