"""The first layer of a call in tiles through the radial basis (TM_TILE_BASIS), as a call without tiles takes it: the edge
sums run over the few functions that span the radial weights, and the convolution's and its linear map's products are one
product per atom. The tiles then give what the whole cell gives, to rounding. The suite's environment is set for the
deterministic sums, so the checks run in processes of their own."""

import json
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

WAYS = {"kept": dict(keep_tiles=1), "replayed": dict(keep_tiles=0, keep_narrow=0),
        "graph geometry": dict(tile_geometry=0), "system virials": dict(node_virial=0),
        "offload": dict(keep_tiles=0, host_offload=1), "rows": dict(conv_ghbuf=1)}
out, info = {}, {}


def call(model, graph, key):
    atom = torch.zeros((len(graph.positions), 9), dtype=torch.float64, device="cuda")
    model.engine.set_atom_virial_output(atom.data_ptr())
    try:
        for _ in range(2):  # (the second call finds the lists, buffers and products of the first)
            r = model.compute_graph(graph, node_energy=True)
    finally:
        model.engine.set_atom_virial_output(0)
    torch.cuda.synchronize()
    for k in ("energy", "node_energy", "forces", "dE_dstrain"):
        out[f"{key}/{k}"] = np.array(r[k])
    out[f"{key}/atom_virials"] = atom.cpu().numpy()
    report = model.engine.memory_report()
    info[key] = {k: int(report[k]) for k in ("tile_basis", "tile_basis_backwards", "tile_layers_again",
                                            "tile_rows_active")}


one = _cell(reps=7)
one.numbers[:] = 6  # (one element: no groups of edges by element)
few = one.copy()
few.numbers[-3:] = 1, 8, 8  # (elements that most tiles lack)
for precision in sys.argv[3].split(","):
    for name, frames, sizes in (("large", [_cell(reps=7)], (700, 2048)), ("one element", [one], (2048,)),
                                ("few", [few], (1000,)), ("batch", [*sample_structures(), _cell()], (7, 40))):
        if name == "batch" and precision != "fp64":
            continue  # (too few atoms for the basis)
        whole = load(sys.argv[2], device="cuda", precision=precision)
        graph = build_graph(frames, whole.r_max + (0.5 if name == "large" else 0), whole.species_of)[0]  # (with a skin)
        call(whole, graph, f"{precision}/{name}/whole")
        for rows in sizes:
            for way in ["tiles", *(WAYS if name in ("large", "batch") and rows > 7 else ())]:
                model = load(sys.argv[2], device="cuda", precision=precision)
                model.engine.tile_rows = rows
                for k, v in WAYS.get(way, {}).items():
                    setattr(model.engine, k, v)
                call(model, graph, f"{precision}/{name}/{way} {rows}")
np.savez(sys.argv[1], info=json.dumps(info), **out)
"""


def _run(tmp_path, model, precisions, **env):
    run_python(_RUN, tmp_path / "out.npz", model, precisions, cwd=ROOT, timeout=1500,
               env=python_env({"TM_DETERMINISTIC": "0", **env}, remove=["TM_CONV_ATOMIC", "TM_CONV_GHBUF", "TM_TILE_BASIS"]))
    with np.load(tmp_path / "out.npz") as f:
        return json.loads(str(f["info"])), {k: f[k] for k in f.files if k != "info"}


@pytest.mark.parametrize("env", [{}, {"TM_CONV_BWD_FUSE": "0"}, {"TM_TILE_BASIS": "0"}, {"TM_DETERMINISTIC": "1"}],
                         ids=["default", "gradient rows", "off", "deterministic"])
@pytest.mark.parametrize("variant", ["density", "residual", "agnesi_zbl", "three_layers"])
def test_first_layer_of_tiles(tmp_path, variant_cases, variant, env):
    """2,744 atoms in tiles of 700 (three blocks of products in a tile or fewer) and 2,048, with one element, with
    elements that most tiles lack, and a batch in tiles of a few atoms."""
    if env and variant not in ("density", "residual"):
        pytest.skip("the other ways are the same code for every model")
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    info, got = _run(tmp_path, tmp_path / "model.tmace", "fp32,fp64,mixed", **env)
    for key, v in got.items():
        precision, system, way, what = key.split("/")
        ref, tol = got[f"{precision}/{system}/whole/{what}"], 1e-11 if precision == "fp64" else 3e-5
        np.testing.assert_allclose(v, ref, rtol=0, atol=tol * max(1, np.abs(ref).max()), err_msg=key)
    on = env.get("TM_TILE_BASIS") != "0"
    for key, i in info.items():
        way = key.split("/")[2]
        if way == "whole":
            assert not i["tile_basis"] and not i["tile_basis_backwards"] and not i["tile_layers_again"], (key, i)
            continue
        assert i["tile_rows_active"] == int(way.split()[-1]), key
        used = on and not way.startswith("offload")  # (its first layer's input lies in host memory)
        assert i["tile_basis"] == int(used), (key, i)
        itself = used and env.get("TM_CONV_BWD_FUSE") != "0" and not way.startswith("graph geometry")
        assert i["tile_basis_backwards"] == 2 * itself, (key, i)  # (the backward pass of one layer in each call)
        # by default this layer's values are not kept but computed again
        assert i["tile_layers_again"] == int(used and way.split()[0] not in ("kept", "replayed")), (key, i)


def test_tiles_then_the_whole_cell(tmp_path, variant_cases):
    """One engine: without tiles, in tiles, and without again. Each finds the other's lists and products."""
    variant_cases("density")[0][0].save(str(tmp_path / "model.tmace"))
    code = r"""
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.halo_helpers import _cell

for precision, tol in (("fp64", 1e-11), ("fp32", 3e-5), ("mixed", 3e-5)):
    model = load(sys.argv[1], device="cuda", precision=precision)
    graph = build_graph([_cell(reps=7)], model.r_max, model.species_of)[0]
    ref = None
    for rows in (0, 1024, 0, 2048, 512):
        model.engine.tile_rows = rows
        r = model.compute_graph(graph, node_energy=True)
        assert model.engine.memory_report()["tile_basis"] == (rows > 0), (precision, rows)
        r = {k: np.array(r[k]) for k in ("energy", "node_energy", "forces", "dE_dstrain")}
        ref = ref or r
        for k, v in r.items():
            np.testing.assert_allclose(v, ref[k], rtol=0, atol=tol * max(1, np.abs(ref[k]).max()), err_msg=f"{k} {rows}")
"""
    run_python(code, tmp_path / "model.tmace", cwd=ROOT,
               env=python_env({"TM_DETERMINISTIC": "0"}, remove=["TM_CONV_ATOMIC", "TM_CONV_GHBUF", "TM_TILE_BASIS"]))


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_released_model(tmp_path, precision):
    """MACE-MPA-0, whose layers take the specialised kernels: 128 channels, 64 basis functions, groups of edges by element
    and, in the last layer, four gradient columns per edge (TM_RECV_COMPACT_GY)."""
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    code = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

precision, compact = sys.argv[1], sys.argv[2]
for elements in (1, 3):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 12
    if elements == 3:
        atoms.numbers[::5], atoms.numbers[1::8] = 6, 8
    atoms.rattle(.03, seed=42)
    model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=precision)
    graph = build_graph([atoms], model.r_max + .5, model.species_of)[0]
    ref, tiles = None, 0
    for rows in (0, 5000, 2048):
        model.engine.tile_rows = rows
        r = model.compute_graph(graph, node_energy=True)
        r = {k: np.array(r[k]) for k in ("energy", "node_energy", "forces", "dE_dstrain")}
        ref = ref or r
        for k, v in r.items():
            tol = 1e-11 if precision == "fp64" else 2e-5
            np.testing.assert_allclose(v, ref[k], rtol=0, atol=tol * max(1, np.abs(ref[k]).max()), err_msg=f"{k} {rows}")
        report = model.engine.memory_report()
        assert report["tile_basis"] == (rows > 0)
        tiles += -(-len(atoms) // rows) if rows else 0
        assert report["tile_compact"] == (tiles if compact == "1" else 0), (report["tile_compact"], tiles)
"""
    import torch

    capable = torch.cuda.get_device_capability() in ((8, 0), (10, 0)) and precision != "fp64"
    for way in ("1", "0") if capable else ("0",):
        env = {"TM_DETERMINISTIC": "0"} | ({"TM_RECV_COMPACT_GY": "0"} if way == "0" else {})
        run_python(code, precision, way, cwd=ROOT, env=python_env(env, remove=["TM_CONV_ATOMIC", "TM_RECV_COMPACT_GY"]))
