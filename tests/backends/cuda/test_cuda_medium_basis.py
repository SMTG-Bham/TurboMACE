"""Verify that the split reverse scan visits each live edge exactly once."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_SCRIPT = """
import os, sys
from ase import Atoms
from ase.build import bulk
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph

out = {}
sto = Atoms("SrTiO3", cell=[3.905]*3, pbc=True,
            scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]])
for z, path, unit, cases in [
    (3, 'TM_OMAT_TMACE', sto, [(3, .1), (4, .04), (5, .1), (7, .1), (5, 1.), (5, 1.8), (4, .04), (5, .1)]),
    (1, 'TM_REPEATED_MPA0', bulk("Si", "diamond", a=5.43, cubic=True), [(4, .1), (5, .1), (6, .1), (4, .1)]),
]:
    model = load(os.environ[path], device='cuda', precision=sys.argv[1], radial='spline')
    for i, (rep, skin) in enumerate(cases):
        atoms = unit * rep
        atoms.rattle(.03, seed=23)
        g, *_ = build_graph([atoms], model.r_max + skin, model.species_of)
        print("BASIS CASE", z, len(atoms), len(g.sender), file=sys.stderr, flush=True)
        dg = model.device_graph(g, repeated=False)
        for step in range(4):
            x = atoms.positions.copy()
            x[0, 2] += .004 * step
            dg.positions = x
            res = model.compute_graph(dg, forces=True, virial=True)
            for key, value in res.items():
                scale = len(atoms) if key == "energy" else atoms.get_volume() if key == "dE_dstrain" else 1
                out[f"{z}/{i}/{step}/{key}"] = np.array(value) / scale
np.savez(sys.argv[2], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_split_basis_reverse(tmp_path, precision):
    import torch

    arch = torch.cuda.get_device_capability()
    if (arch != (10, 0) and (arch != (8, 0) or precision == "fp64")) or not all(
        os.getenv(k) for k in ("TM_OMAT_TMACE", "TM_REPEATED_MPA0")
    ):
        pytest.skip("requires SM100 or SM80 float and OMAT-0 and MPA-0 exports")
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    for name, settings in (("auto", {}), ("scan", {"TM_CONV_BASIS_SEG": "0", "TM_RECV_COMPACT_GY": "0"})):
        # The limits count stored edges, so the inactive ones stay in the rows.
        opts = {"TM_DETERMINISTIC": "0", "TM_DEBUG": "1", "TM_GRAPH": "1", "TM_SKIN_ROWS": "0", **settings}
        env = python_env(opts, remove=("TM_CONV_BASIS_J", "TM_CONV_BASIS_SEG", "TM_CONV_ATOMIC",
                                       "TM_CONV_BWD_FUSE", "TM_RECV_COMPACT_GY"))
        log = run_python(_SCRIPT, precision, tmp_path / f"{name}.npz", cwd=ROOT, env=env).stderr
        sections = log.split("BASIS CASE ")[1:]
        assert len(sections) == 12
        for section in sections:
            z, n, edges = map(int, section.splitlines()[0].split())
            eligible = n >= 3 * sm if arch == (10, 0) else z == 3 and n >= 4 * sm
            short = (arch == (10, 0) and z == 3 and precision != "fp64"
                     and 2 * sm <= n < 3 * sm and 32 * n <= edges <= 96 * n)
            if short or (arch == (8, 0) and z == 3 and 4 * sm <= n and 32 * n <= edges <= 96 * n):
                assert ("compact joint gradient" in section) == (name == "auto"), section[-1500:]
            eligible |= short
            expected = name == "auto" and eligible and n < 2000 and 32 * n <= edges <= 128 * n
            assert (f"SM{10 * arch[0]} medium reverse, Z={z} " in section) == expected, section[-1500:]
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "scan.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            assert np.isfinite(got[key]).all()
            np.testing.assert_allclose(got[key], ref[key], rtol=0., atol=1e-10 if precision == "fp64" else 2e-5,
                                       err_msg=key)
