"""Tiles whose convolutions and forces add to the sending atoms directly (TM_TILE_ATOMIC), as calls without tiles do: no
dE/dH row for every edge and no lists of senders. The sums run in another order, so gradients agree to rounding with a
call without tiles and with the per-edge rows (TM_TILE_ATOMIC=0). The suite's TM_DETERMINISTIC=1 turns this off, so the
checks run in processes of their own."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import json
import os
import sys
import numpy as np
import torch
from turbomace import load
from turbomace.neighbors import build_graph
from support.halo_helpers import _cell
from support.helpers import sample_structures

WAYS = {"kept": dict(keep_tiles=1), "replayed": dict(keep_tiles=0, keep_narrow=0), "lazy": dict(lazy_tile_lists=1),
        "graph geometry": dict(tile_geometry=0), "system virials": dict(node_virial=0),
        "checkpoint": dict(checkpointing=True), "offload": dict(keep_tiles=0, host_offload=1), "rows": dict(conv_ghbuf=1)}
out, info = {}, {}


def call(model, graph, key):
    report = model.engine.memory_report
    before = report()
    atom = torch.zeros((len(graph.positions), 9), dtype=torch.float64, device="cuda")
    model.engine.set_atom_virial_output(atom.data_ptr())
    try:
        r = model.compute_graph(graph, node_energy=True)
    finally:
        model.engine.set_atom_virial_output(0)
    torch.cuda.synchronize()
    for k in ("energy", "node_energy", "forces", "dE_dstrain"):
        out[f"{key}/{k}"] = np.array(r[k])
    out[f"{key}/atom_virials"] = atom.cpu().numpy()
    after = report()
    info[key] = {k: int(after[k]) for k in ("tile_atomic", "tile_lists", "conv_gh_edge", "tile_rows_active")}
    for k in ("atomic", "rows", "other"):
        info[key][k] = int(after[f"cuda_sender_{k}"] - before[f"cuda_sender_{k}"])


for precision in sys.argv[3].split(","):
    for name, frames, sizes in (("large", [_cell(reps=7)], (1500, 2048)), ("batch", [*sample_structures(), _cell()], (7, 40))):
        whole = load(sys.argv[2], device="cuda", precision=precision)
        graph = build_graph(frames, whole.r_max + (0.5 if name == "large" else 0), whole.species_of)[0]  # (with a skin)
        call(whole, graph, f"{precision}/{name}/whole")
        for rows in sizes:
            for way in ["tiles", "switched off", *(WAYS if name == "batch" else ())]:
                os.environ["TM_TILE_ATOMIC"] = "0" if way == "switched off" else "1"  # (read in every call)
                model = load(sys.argv[2], device="cuda", precision=precision)
                model.engine.tile_rows = rows
                for k, v in WAYS.get(way, {}).items():
                    setattr(model.engine, k, v)
                call(model, graph, f"{precision}/{name}/{way} {rows}")
np.savez(sys.argv[1], info=json.dumps(info), **out)
"""


def _env(**more):
    return python_env({"TM_DETERMINISTIC": "0", **more}, remove=["TM_CONV_ATOMIC", "TM_CONV_GHBUF", "TM_TILE_ATOMIC"])


@pytest.mark.parametrize("variant", ["density", "residual", "agnesi_zbl", "three_layers", "hidden_l2"])
def test_tiles_add_to_the_senders_directly(tmp_path, variant_cases, variant):
    """2,744 atoms in tiles of 1,500 and 2,048, past the sizes from which the larger receiver kernels run, and a batch in
    small tiles with every way to hold values, lists, geometry and virials."""
    import json

    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_RUN, tmp_path / "out.npz", tmp_path / "model.tmace", "fp32,fp64,mixed", cwd=ROOT, env=_env(), timeout=1500)
    with np.load(tmp_path / "out.npz") as f:
        info, got = json.loads(str(f["info"])), {k: f[k] for k in f.files if k != "info"}
    convs = info["fp64/large/whole"]["atomic"]
    assert convs > 0
    for key, v in got.items():
        precision, system, way, what = key.split("/")
        ref, tol = got[f"{precision}/{system}/whole/{what}"], 1e-11 if precision == "fp64" else 3e-5
        np.testing.assert_allclose(v, ref, rtol=0, atol=tol * max(1, np.abs(ref).max()), err_msg=key)
    for key, i in info.items():
        way = key.split("/")[2]
        if way == "whole":
            continue
        assert i["tile_rows_active"] == int(way.split()[-1]), key
        if way.startswith(("switched off", "offload", "rows", "checkpoint")):  # (each keeps its own sums)
            assert not i["tile_atomic"] and not i["atomic"] and i["rows"] + i["other"] >= convs, (key, i)
        else:  # every pass of every tile, with neither rows nor lists
            assert i["tile_atomic"] and i["atomic"] >= 2 * convs and not i["rows"] and not i["other"], (key, i)
            assert i["conv_gh_edge"] == 0 and i["tile_lists"] == 0, (key, i)


_HALO = r"""
import sys
from turbomace.program import Program
from test_cuda_halo import _check

prog = Program.load(sys.argv[1])
for precision in ("fp64", "fp32"):
    engines = []
    _check(prog, precision, 64, reps=4, engines=engines)
    print("atomic", engines[0].memory_report()["tile_atomic"])
"""


@pytest.mark.parametrize("name", ["three_layers", "density"])
def test_domains_in_tiles(tmp_path, name, variant_cases):
    """A domain's owned rows in tiles: the gradients of its ghosts are summed directly too, then sent to their owners."""
    variant_cases(name)[0][0].save(str(tmp_path / "model.tmace"))
    for on in ("1", "0"):
        env = _env(TM_TILE_ATOMIC=on)
        env["PYTHONPATH"] = os.path.dirname(__file__) + os.pathsep + env["PYTHONPATH"]
        lines = run_python(_HALO, tmp_path / "model.tmace", cwd=ROOT, env=env).stdout.splitlines()
        assert [int(line.split()[-1]) for line in lines if line.startswith("atomic")] == [int(on)] * 2


_REGEN = r"""
import os
import sys
import numpy as np
from turbomace import load
from support.halo_helpers import _cell

atoms = _cell(reps=7)
for precision, tol in (("fp64", 1e-11), ("fp32", 3e-5)):
    ref = load(sys.argv[1], device="cuda", precision=precision).compute(atoms, forces=True, stress=True)
    for once in ("0", "1"):  # the edges made anew in every pass, or once per call
        os.environ["TM_REGEN_ONCE"] = once
        model = load(sys.argv[1], device="cuda", precision=precision)
        model.engine.regen_edges, model.engine.tile_rows, model.engine.tile_geometry = 1, 1024, 1
        for _ in range(3):  # the second call knows that the first ran in tiles and searches for counts only
            r = model.compute(atoms, forces=True, stress=True)
            report = model.engine.memory_report()
            assert report["tile_atomic"] == 1 and report["tile_lists"] == 0 and report["conv_gh_edge"] == 0
            for k in ("energy", "forces", "stress"):
                np.testing.assert_allclose(r[k], ref[k], rtol=0, atol=tol * max(1, np.abs(ref[k]).max()), err_msg=k)
"""


def test_tiles_that_make_their_edges(tmp_path, variant_cases):
    variant_cases("density")[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_REGEN, tmp_path / "model.tmace", cwd=ROOT, env=_env(TM_COUNTS_GRAPH="1"))
