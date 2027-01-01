"""Convolutions in blocks of receivers (TM_CONV_BLOCKS): a convolution on features with l > 0 and the linear map after it
run block by block, so that the value between them holds one block's rows. Energies keep their bits on these small graphs,
whose linear maps do not take cuBLAS. Gradients do too where the receiver pass adds them in fixed point, and change by
rounding with atomic additions."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.halo_helpers import _cell
from support.helpers import sample_structures

out = {}
precisions, blocks = sys.argv[3].split(","), [int(n) for n in sys.argv[4].split(",")]
for precision in precisions:
    model = load(sys.argv[2], device="cuda", precision=precision)
    for name, frames in (("large", [_cell(reps=3)]), ("batch", [*sample_structures(), _cell()])):
        graph = build_graph(frames, model.r_max, model.species_of)[0]
        for n in blocks:
            os.environ["TM_CONV_BLOCKS"] = str(n)
            for _ in range(2):  # (the second call reuses the plan)
                r = model.compute_graph(graph, node_energy=True)
            report = model.engine.memory_report()
            key = f"{precision}/{name}/{n}"
            for k in ("energy", "node_energy", "forces", "virial"):
                out[f"{key}/{k}"] = np.array(r[k])
            r = model.compute_graph(graph, forces=False, virial=False)
            out[f"{key}/alone"] = np.array(r["energy"])
            n_atoms = len(graph.positions)
            rows = -(-n_atoms // n) if n > 1 else 0
            out[f"{key}/info"] = [report["conv_blocks"], -(-n_atoms // rows) if rows else 0, report["node_arena_used"]]
np.savez(sys.argv[1], **out)
"""


def _run(tmp_path, name, precisions, blocks, **opts):
    path = tmp_path / f"{name}.npz"
    env = python_env(opts, remove=["TM_CONV_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC", "TM_CONV_FIXED", "TM_AUTO_CKPT"])
    run_python(_RUN, path, tmp_path / "model.tmace", precisions, ",".join(map(str, blocks)), cwd=ROOT, env=env,
               timeout=900)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


@pytest.mark.parametrize("variant, opts", [
    *((v, {}) for v in ("residual", "density", "agnesi_zbl", "three_layers", "hidden_l2", "bias_readout_multihead",
                        "nonlinear")),
    ("three_layers", {"TM_AUTO_CKPT": "1"})])  # (the middle layer runs again before its backward, without blocks)
def test_blocks_keep_the_results(tmp_path, variant_cases, variant, opts):
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    got = _run(tmp_path, "blocks", "fp32,fp64,mixed", (0, 2, 3, 7), **opts)
    for key, v in got.items():
        precision, system, n, what = key.split("/")
        ref = got[f"{precision}/{system}/0/{what}"]
        if what == "info":
            assert v[0] == v[1], key
            if n == "7":
                assert v[2] < 0.95 * ref[2], key
        elif what in ("forces", "virial"):
            tol = 1e-12 if precision == "fp64" else 2e-5
            np.testing.assert_allclose(v, ref, rtol=0, atol=tol * max(1, np.abs(ref).max()), err_msg=key)
        else:
            np.testing.assert_array_equal(v, ref, err_msg=key)


def test_blocks_keep_the_bits_in_deterministic_runs(tmp_path, variant_cases):
    variant_cases("three_layers")[0][0].save(str(tmp_path / "model.tmace"))
    fixed = _run(tmp_path, "fixed", "fp32,fp64", (0, 3), TM_DETERMINISTIC="1", TM_CONV_FIXED="1")
    for key, v in fixed.items():
        precision, system, n, what = key.split("/")
        if what == "info":
            assert v[0] == v[1], key
        else:
            np.testing.assert_array_equal(v, fixed[f"{precision}/{system}/0/{what}"], err_msg=key)
    # per-edge rows need the gradient of the whole output: no blocks
    rows = _run(tmp_path, "rows", "fp32", (0, 3), TM_DETERMINISTIC="1")
    for key, v in rows.items():
        precision, system, n, what = key.split("/")
        if what == "info":
            assert v[0] == 0, key
        else:
            np.testing.assert_array_equal(v, rows[f"{precision}/{system}/0/{what}"], err_msg=key)


_SHORT = r"""
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.helpers import sample_structures

model = load(sys.argv[2], device="cuda", precision="fp32")
engine = model.engine
graph = build_graph([sample_structures()[0] * (12, 12, 12)], model.r_max, model.species_of)[0]  # 27,648 atoms


def call(reserve):
    engine.reserve_external = int(reserve)
    r = model.compute_graph(graph)
    report = engine.memory_report()
    return report["conv_blocks"], report["tile_rows_active"], r


blocks, tiles, ref = call(0)
assert blocks == 0 and tiles == 0
low, high = 0, engine.memory_report()["device_total"]
while high - low > 1 << 20:  # the largest reserve that leaves the call whole
    middle = (low + high) // 2
    blocks, tiles, _ = call(middle)
    if blocks == 0 and tiles == 0:
        low = middle
    else:
        high = middle
blocks, tiles, r = call(high + (1 << 20))
np.savez(sys.argv[1], blocks=blocks, tiles=tiles, energy=[ref["energy"], r["energy"]], forces=[ref["forces"], r["forces"]])
"""


def test_blocks_come_before_tiles(tmp_path, variant_cases):
    """A call that does not fit whole takes more blocks of receivers before it is cut into tiles."""
    variant_cases("residual")[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_SHORT, tmp_path / "short.npz", tmp_path / "model.tmace", cwd=ROOT,
               env=python_env({}, remove=["TM_CONV_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC"]), timeout=900)
    with np.load(tmp_path / "short.npz") as f:
        assert f["blocks"] > 1 and f["tiles"] == 0
        np.testing.assert_allclose(f["energy"][0], f["energy"][1], rtol=1e-7)
        np.testing.assert_allclose(f["forces"][0], f["forces"][1], rtol=0, atol=2e-5)
