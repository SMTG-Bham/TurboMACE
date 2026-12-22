"""A100 short basis dispatch and moving-frame accuracy against FP64."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import os
import sys
import numpy as np
from ase import Atoms
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

path, checkpoint, precision = sys.argv[1:4]
m = load(os.environ[checkpoint], device="cuda", precision=precision,
         radial="exact" if precision == "fp64" else "spline")
if checkpoint == "TM_REPEATED_MPA0":
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    sizes = [(2, 3, 4), (2, 3, 5), (1, 1, 37), (3, 3, 4)]
    limit = 64
else:
    unit = Atoms("SrTiO3", cell=[3.905]*3, pbc=True,
                 scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]])
    sizes = [(2, 3, 7), (3, 3, 5), (3, 3, 6)]
    limit = 96
if len(sys.argv) > 4 and sys.argv[4] == "staged":
    sizes = ([(4, 4, 4), (5, 5, 4), (4, 4, 4)] if limit == 64
             else [(3, 4, 5), (4, 5, 8), (3, 3, 5)])
elif len(sys.argv) > 4 and sys.argv[4] == "products":
    sizes = [(2, 2, 4), (2, 3, 4), (3, 3, 3), (2, 2, 7), (4, 4, 2), (2, 3, 6), (4, 4, 3), (2, 3, 4)]
out = {}
for i, dims in enumerate(sizes):
    atoms = unit * dims
    atoms.rattle(.006, seed=1)
    n = len(atoms)
    graph, *_ = build_graph([atoms], m.r_max + .04, m.species_of)
    assert (limit - 32) * n <= len(graph.sender) < limit * n
    if i == 1 and len(sys.argv) == 4:
        # One inactive edge above the degree limit must restore the scalar path.
        k = np.arange(n * limit + 1 - len(graph.sender), dtype=np.int32)
        graph.sender = np.r_[graph.sender, (k % n + 1 + k // n) % n]
        graph.receiver = np.r_[graph.receiver, k % n]
        graph.shifts = np.vstack((graph.shifts, np.tile(3 * atoms.cell[0], (len(k), 1))))
    print("BASIS CASE", n, file=sys.stderr, flush=True)
    dg = m.device_graph(graph, repeated=False)
    for step, dx in enumerate((0., .001, -.001, 0.)):
        xyz = atoms.positions.copy()
        xyz[0, 0] += dx
        dg.positions = xyz
        result = m.compute_graph(dg, forces=True, virial=True)
        for key, scale in (("energy", n), ("forces", 1), ("dE_dstrain", atoms.get_volume())):
            assert np.isfinite(result[key]).all()
            out[f"{i}/{step}/{key}"] = result[key] / scale
    assert not np.array_equal(out[f"{i}/0/forces"], out[f"{i}/1/forces"])
np.savez(path, **out)
"""


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_short_mixed_basis(tmp_path, checkpoint):
    """Cross the size and padded-edge cutoffs, then re-enter the folded path."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108:
        pytest.skip("requires a 108-SM A100")
    if not os.getenv(checkpoint):
        pytest.skip(f"requires {checkpoint}")
    controls = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_MX_", "TM_LIN_", "TM_RECV_",
                                                             "TM_FWD_", "TM_SM80_", "TM_JIT", "TM_PROFILE")))
    expected = [True, False, False, True] if checkpoint == "TM_REPEATED_MPA0" else [True, False, True]
    for name, precision, opts in (("auto", "mixed", {}), ("prior", "mixed", {"TM_MX_BASIS_MIN": "300"}),
                                  ("exact", "fp64", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", checkpoint, precision, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("BASIS CASE ")[1:]
        selected = ["conv basis: SM80 short mixed" in case for case in logs]
        assert selected == (expected if name == "auto" else [False] * len(expected)), child.stderr
        if name == "auto":
            assert "the linear after it folded in" in logs[0], logs[0]
        if name == "prior":
            assert "conv basis: in use" not in child.stderr, child.stderr
    _compare_basis(tmp_path)


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_staged_fp32_basis(tmp_path, checkpoint):
    """Cover both matrix directions and the transition to a non-staged size."""
    import torch

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv(checkpoint)):
        pytest.skip(f"requires a 108-SM A100 and {checkpoint}")
    controls = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_MX_", "TM_LIN_", "TM_RECV_", "TM_FWD_", "TM_SM80_", "TM_JIT", "TM_PROFILE",
         "TM_GEOM_", "TM_BASIS_", "TM_RO_", "TM_SYMLIN", "TM_FUSE")))
    prior = {"TM_SM80_SHORT_LINEAR": "0", "TM_GEOM_STAGE": "0", "TM_RO_FB": "0"}
    for name, precision, opts in (("auto", "fp32", {}), ("prior", "fp32", prior), ("exact", "fp64", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", checkpoint, precision, "staged", cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("BASIS CASE ")[1:]
        assert len(logs) == 3, child.stderr
        expected = [True, False, True] if name == "auto" else [False] * 3
        assert ["SM80 staged basis" in case for case in logs] == expected, child.stderr
        assert ("geom: fused spline location" in child.stderr) == (name == "auto"), child.stderr
        if name == "auto":
            columns = 64 if checkpoint == "TM_REPEATED_MPA0" else 192
            assert f"K={columns}, columns=128" in logs[0], logs[0]
            assert f"K=128, columns={columns}" in logs[0], logs[0]
            assert "both readout passes and density gradient" in logs[0], logs[0]
    _compare_basis(tmp_path)


def _compare_basis(tmp_path):
    for name in ("prior", "exact"):
        with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / f"{name}.npz") as ref:
            assert got.files == ref.files and ref.files
            for k in ref.files:
                tol = {"energy": 1e-6, "forces": 1e-5, "dE_dstrain": 1e-7}[k.split("/")[-1]]
                np.testing.assert_allclose(got[k], ref[k], atol=tol, rtol=0., err_msg=k)


def test_short_mixed_products(tmp_path):
    """The reverse message can switch before the forward product on a full A100."""
    import torch

    checkpoint = "TM_REPEATED_MPA0"
    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv(checkpoint)):
        pytest.skip("requires a 108-SM A100 and TM_REPEATED_MPA0")
    controls = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_MX_", "TM_LIN_", "TM_RECV_", "TM_FWD_", "TM_SM80_", "TM_JIT", "TM_PROFILE")))
    prior = {"TM_SM80_MIXED_PRODUCT": "0"}
    for name, precision, opts in (("auto", "mixed", {}), ("prior", "mixed", prior), ("exact", "fp64", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", checkpoint, precision, "products", cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("BASIS CASE ")[1:]
        assert len(logs) == 8, child.stderr
        for case in logs:
            n = int(case.splitlines()[0])
            for bwd, start in ((1, 192), (0, 216)):
                selected = f"SM80 short mixed message, N={n}, bwd={bwd}" in case
                assert selected == (name == "auto" and start <= n < 256), case
            selected = "SM80 short mixed basis product" in case
            assert selected == (name == "auto" and 128 <= n <= 288), case
    _compare_basis(tmp_path)
