"""The first convolution's basis products past TM_CONV_BASIS_FREE_MB: taken while a rebuild fits beside them, given
back when the structure grows and with the workspace, with the results of the products taken without that rule. And the
products in the node arena (the default), which need no memory of their own."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from turbomace import load
from support.halo_helpers import _cell

out, held, own = {}, [], []
for precision in ("fp32", "fp64"):
    model = load(sys.argv[2], device="cuda", precision=precision)
    engine = model.engine
    small, large = _cell(reps=3), _cell(reps=4)
    moved = small.copy()
    moved.rattle(0.01, seed=3)

    def run(name, atoms):
        r = model.compute(atoms, skin=0.0)
        out[f"{precision}/{name}"] = np.concatenate([np.ravel(r["energy"]), r["forces"].ravel(), r["stress"].ravel()])
        held.append(engine.memory_report()["conv_basis_large"])

    run("small", small)
    run("moved", moved)
    run("large", large)
    run("again", small)
    engine.release_workspace()
    held.append(engine.memory_report()["conv_basis_large"])
    engine.reserve_external = 1 << 50  # no room: the path without the products
    run("full", small)
    engine.reserve_external = 0
    run("room", small)
    own.append(engine.memory_report()["op_workspaces"])
np.savez(sys.argv[1], held=held, own=own, **out)
"""


def test_basis_products_leave_room_for_a_rebuild(tmp_path, variant_cases):
    variant_cases("three_layers")[0][0].save(str(tmp_path / "model.tmace"))
    got = {}
    for name, opts in (("room", {"TM_CONV_BASIS_FREE_MB": "0", "TM_PLAN_WORK": "0"}), ("base", {"TM_PLAN_WORK": "0"}),
                       ("arena", {"TM_CONV_BASIS_FREE_MB": "0"}), ("off", {"TM_CONV_BASIS_MB": "0"})):
        env = python_env({"TM_DETERMINISTIC": "0", **opts},
                         remove=["TM_CONV_BASIS_FREE_MB", "TM_CONV_BASIS_MB", "TM_PLAN_WORK"])
        run_python(_RUN, tmp_path / f"{name}.npz", tmp_path / "model.tmace", cwd=ROOT, env=env)
        with np.load(tmp_path / f"{name}.npz") as f:
            got[name] = {k: f[k] for k in f.files}
    held = got["room"].pop("held").reshape(2, 7)
    assert not any(got[name].pop("held").any() for name in ("base", "arena", "off"))
    assert all(got[name].pop("own").all() for name in ("room", "base"))
    assert not any(got[name].pop("own").any() for name in ("arena", "off"))
    for small, moved, large, again, released, full, room in held:
        assert 0 < small == moved < large and again > 0
        assert released == 0 and full == 0 and room == small
    for k, v in got["room"].items():
        tol = 1e-9 if k.startswith("fp64") else 2e-4
        for ref in ("base", "arena", "off"):
            np.testing.assert_allclose(v, got[ref][k], rtol=1e-6, atol=tol, err_msg=f"{k} {ref}")
