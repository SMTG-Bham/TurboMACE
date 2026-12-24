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
mode = sys.argv[4] if len(sys.argv) > 4 else ""
if mode == "staged":
    sizes = ([(4, 4, 4), (5, 5, 4), (4, 4, 4)] if limit == 64
             else [(3, 4, 5), (4, 5, 8), (3, 3, 5)])
elif mode == "terminal":
    sizes = [(2, 2, 2), (4, 4, 4), (4, 4, 6), (5, 5, 4), (2, 3, 4)]
elif mode == "locations":
    sizes = ([(2, 3, 5), (2, 4, 4), (2, 2, 9)] if limit == 64
             else [(3, 3, 5), (3, 3, 6)] + [(3, 4, 5)] * 3)
elif mode == "products":
    sizes = [(2, 2, 4), (2, 3, 4), (3, 3, 3), (2, 2, 7), (4, 4, 2), (2, 3, 6),
             (4, 4, 3), (4, 4, 4), (3, 4, 6), (2, 3, 4)]
out = {}
for i, dims in enumerate(sizes):
    atoms = unit * dims
    if mode == "locations" and i == 3:
        # Move both sender boundaries from (180, 240) to (181, 241) and
        # back on the next graph. The elements, N and edge count stay fixed.
        atoms[0].symbol = "O"  # replace one Sr
    atoms.rattle(.006, seed=1)
    n = len(atoms)
    graph, *_ = build_graph([atoms], m.r_max + .04, m.species_of)
    assert (limit - 32) * n <= len(graph.sender) < limit * n
    padded_edges = 0
    if i == 1 and mode in ("", "locations"):
        # One inactive edge above the degree limit must restore the scalar path.
        padded_edges = n * (96 if mode == "locations" else limit) + 1
    elif mode == "locations" and i >= 2:
        # Keep inactive skin edges on every row of the cached reverse pass.
        padded_edges = n * limit
    if padded_edges:
        k = np.arange(padded_edges - len(graph.sender), dtype=np.int32)
        graph.sender = np.r_[graph.sender, (k % n + 1 + k // n) % n]
        graph.receiver = np.r_[graph.receiver, k % n]
        graph.shifts = np.vstack((graph.shifts, np.tile(3 * atoms.cell[0], (len(k), 1))))
    print("BASIS CASE", n, file=sys.stderr, flush=True)
    dg = m.device_graph(graph, repeated=False)
    switch = mode == "terminal" and n == 512
    offsets = (0., .001, -.001, 0.)
    for step, dx in enumerate(offsets + (offsets[:3] if switch else ())):
        if step == 4:
            # Reuse the graph and JIT across a precision switch, capture and replay.
            print("BASIS CASE switch", file=sys.stderr, flush=True)
            if precision != "fp64":
                m.engine.mixed = precision == "fp32"
        xyz = atoms.positions.copy()
        xyz[0, 0] += dx
        dg.positions = xyz
        if mode == "terminal" and step == 2:
            # Drop gradients, then request them again at the same positions.
            energy = m.compute_graph(dg, forces=False, virial=False, node_energy=True)
            assert np.isfinite(energy["node_energy"]).all()
            out[f"{i}/only/energy"] = energy["energy"] / n
        result = m.compute_graph(dg, forces=True, virial=True)
        for key, scale in (("energy", n), ("forces", 1), ("dE_dstrain", atoms.get_volume())):
            assert np.isfinite(result[key]).all()
            out[f"{i}/{step}/{key}"] = result[key] / scale
    if switch and precision != "fp64":
        m.engine.mixed = precision == "mixed"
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
        # The degree limit counts stored edges: keep the inactive ones in the rows (TM_SKIN_ROWS).
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **opts},
                         remove=controls)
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
        assert len(logs) == 10, child.stderr
        for case in logs:
            n = int(case.splitlines()[0])
            for bwd, start in ((1, 192), (0, 216)):
                selected = f"SM80 short mixed message, N={n}, bwd={bwd}" in case
                assert selected == (name == "auto" and start <= n < 256), case
            selected = "SM80 short mixed basis product" in case
            assert selected == (name == "auto" and 128 <= n <= 288), case
            selected = "SM80 mixed message tile" in case
            assert selected == (name == "auto" and 224 <= n <= 288), case
            for bwd in (0, 1):
                selected = f"SM80 mixed siblings, N={n}, bwd={bwd}," in case
                assert selected == (name == "auto" and 256 <= n <= 512), case
    _compare_basis(tmp_path)


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_sm80_cached_basis(tmp_path, checkpoint):
    """Check inactive edges, a fallback and new species counts at fixed graph size."""
    import torch

    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv(checkpoint)):
        pytest.skip("requires a 108-SM A100 and the requested model")
    controls = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_MX_", "TM_LIN_", "TM_RECV_", "TM_FWD_", "TM_SM80_", "TM_JIT", "TM_PROFILE",
         "TM_GEOM_", "TM_BASIS_", "TM_RO_", "TM_SYMLIN", "TM_FUSE")))
    for name, precision, opts in (("auto", "fp32", {}), ("prior", "fp32", {"TM_SM80_BASIS_LOC": "0"}),
                                  ("exact", "fp64", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **opts},
                         remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", checkpoint, precision, "locations", cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("BASIS CASE ")[1:]
        expected = [True, False, True]
        if checkpoint == "TM_OMAT_TMACE":
            expected.extend([True, True])
        if name != "auto":
            expected = [False] * len(expected)
        assert ["SM80 cached reverse" in case for case in logs] == expected, child.stderr
    _compare_basis(tmp_path)


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_terminal_tree(tmp_path, precision):
    """Check one-slot readout and density gradients across the 768-node crossover."""
    import torch

    checkpoint = "TM_REPEATED_MPA0"
    if (torch.cuda.get_device_capability() != (8, 0) or torch.cuda.get_device_properties(0).multi_processor_count != 108
            or not os.getenv(checkpoint)):
        pytest.skip("requires a 108-SM A100 and TM_REPEATED_MPA0")
    controls = tuple(k for k in os.environ if k.startswith(
        ("TM_CONV_", "TM_MX_", "TM_LIN_", "TM_RECV_", "TM_FWD_", "TM_SM80_", "TM_JIT", "TM_PROFILE",
         "TM_GEOM_", "TM_BASIS_", "TM_RO_", "TM_SYMLIN", "TM_SYMCON_", "TM_FUSE", "TM_NODE_DIV")))
    for name, prec, opts in (("auto", precision, {}), ("prior", precision, {"TM_SM80_TREE": "0"}),
                              ("exact", "fp64", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", checkpoint, prec, "terminal", cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        logs = child.stderr.split("BASIS CASE ")[1:]
        assert len(logs) == 6, child.stderr
        expected = [True, True, False, True, False, True] if name == "auto" else [False] * 6
        assert ["SM80 terminal tree" in case for case in logs] == expected, child.stderr
        if name == "auto":
            assert "SM80 terminal tree, scale=1 single=1 N=512" in logs[1], logs[1]
    _compare_basis(tmp_path)
