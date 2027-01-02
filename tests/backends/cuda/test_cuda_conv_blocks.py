"""Convolutions in blocks of receivers (TM_CONV_BLOCKS): a convolution and the linear map after it run block by block, so
that the values between them hold one block's rows: the output of a convolution on features with l > 0, and the basis
products of the first layer. Where memory is shorter still, so do the spherical harmonics (TM_SPH_BLOCKS). Energies keep
their bits on graphs whose linear maps do not take cuBLAS. Gradients do too where the receiver pass adds them in fixed
point, and change by rounding with atomic additions."""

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
            for k in ("energy", "node_energy", "forces", "dE_dstrain"):
                out[f"{key}/{k}"] = np.array(r[k])
            r = model.compute_graph(graph, forces=False, virial=False)
            out[f"{key}/alone"] = np.array(r["energy"])
            n_atoms = len(graph.positions)
            rows = -(-n_atoms // n) if n > 1 else 0
            out[f"{key}/info"] = [report["conv_blocks"], -(-n_atoms // rows) if rows else 0]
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
        if what == "info":  # (the memory: test_large_cells_take_less_memory_in_blocks)
            assert v[0] == v[1], key
        elif what in ("forces", "dE_dstrain"):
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


_LARGE = r"""
import os
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.helpers import sample_structures

out = {}
for precision in ("fp32", "fp64", "mixed"):
    model = load(sys.argv[2], device="cuda", precision=precision)
    graph = build_graph([sample_structures()[0] * (7, 7, 7)], model.r_max, model.species_of)[0]  # 5,488 atoms
    for n in (0, 2, 7, 0):  # (and back to one block: the convolution's output has its memory again)
        os.environ["TM_CONV_BLOCKS"] = str(n)
        for _ in range(2):
            r = model.compute_graph(graph, node_energy=True)
        report = model.engine.memory_report()
        for k in ("energy", "node_energy", "forces", "dE_dstrain"):
            out.setdefault(f"{precision}/{k}", []).append(np.array(r[k]))
        out.setdefault(f"{precision}/info", []).append([report["conv_blocks"], report["node_arena_used"]])
        out.setdefault(f"{precision}/alone", []).append(model.compute_graph(graph, forces=False, virial=False)["energy"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("variant, part", [("residual", 0.6), ("density", 0.6), ("three_layers", 0.75), ("hidden_l2", 0.75),
                                           ("nonlinear", 0.95)])
def test_large_cells_take_less_memory_in_blocks(tmp_path, variant_cases, variant, part):
    """Above 4,096 atoms the first layer's basis products and the linear map that reads them run in blocks too. `part`: the
    largest part of the node arrays' memory that 7 blocks may take."""
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_LARGE, tmp_path / "large.npz", tmp_path / "model.tmace", cwd=ROOT, timeout=900,
               env=python_env({}, remove=["TM_CONV_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC"]))
    with np.load(tmp_path / "large.npz") as f:
        for key in f.files:
            precision, what = key.split("/")
            v = f[key]
            if what == "info":
                np.testing.assert_array_equal(v[:, 0], [0, 2, 7, 0], err_msg=key)
                assert v[1, 1] < v[0, 1] == v[3, 1] and v[2, 1] < part * v[0, 1], key
                continue
            tol = 1e-11 if precision == "fp64" else 2e-5
            if what in ("energy", "alone"):
                tol = 1e-12 if precision == "fp64" else 1e-7
            for n in (1, 2, 3):
                np.testing.assert_allclose(v[n], v[0], rtol=0, atol=tol * max(1, np.abs(v[0]).max()), err_msg=key)


_HARMONICS = r"""
import os
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.helpers import sample_structures

out = {}
for precision in sys.argv[3].split(","):
    model = load(sys.argv[2], device="cuda", precision=precision)
    graph = build_graph([sample_structures()[0] * (7, 7, 7)], model.r_max, model.species_of)[0]  # 5,488 atoms
    os.environ["TM_CONV_BLOCKS"] = "7"
    for sph in (0, 1, 0, 1):  # (and back to the whole graph's)
        os.environ["TM_SPH_BLOCKS"] = str(sph)
        for _ in range(3):  # (the later calls replay a captured graph)
            r = model.compute_graph(graph, node_energy=True)
        report = model.engine.memory_report()
        for k in ("energy", "node_energy", "forces", "dE_dstrain"):
            out.setdefault(f"{precision}/{k}", []).append(np.array(r[k]))
        out.setdefault(f"{precision}/info", []).append([report["sph_blocks"], report["edge_values"]])
        out.setdefault(f"{precision}/alone", []).append(model.compute_graph(graph, forces=False, virial=False)["energy"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("variant", ["residual", "density", "three_layers"])
def test_harmonics_of_one_block_keep_the_bits(tmp_path, variant_cases, variant):
    """TM_SPH_BLOCKS: the spherical harmonics made anew for each block from the edge vectors are those of the whole graph."""
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    # (mixed precision has no fixed-point sums, so its gradients change by rounding)
    for precisions, opts in (("fp32,fp64", {"TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "1"}), ("mixed", {})):
        run_python(_HARMONICS, tmp_path / "sph.npz", tmp_path / "model.tmace", precisions, cwd=ROOT, timeout=900,
                   env=python_env(opts, remove=["TM_CONV_BLOCKS", "TM_SPH_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC",
                                                "TM_CONV_FIXED"]))
        with np.load(tmp_path / "sph.npz") as f:
            for key in f.files:
                v = f[key]
                if key.endswith("/info"):
                    np.testing.assert_array_equal(v[:, 0], [0, 7, 0, 7], err_msg=key)
                    assert v[1, 1] < v[0, 1], key
                    continue
                tol = 2e-5 * max(1, np.abs(v[0]).max()) if key in ("mixed/forces", "mixed/dE_dstrain") else 0
                for n in (1, 2, 3):
                    np.testing.assert_allclose(v[n], v[0], rtol=0, atol=tol, err_msg=key)


_LAST = r"""
import os
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.halo_helpers import _cell
from support.helpers import sample_structures

out = {}
for precision in ("fp32", "fp64", "mixed"):
    model = load(sys.argv[2], device="cuda", precision=precision)
    for name, frames in (("cell", [sample_structures()[0] * (7, 7, 7)]), ("batch", [_cell(reps=8), *sample_structures()])):
        graph = build_graph(frames, model.r_max, model.species_of)[0]  # 5,488 atoms, and a batch of more than 4,096
        os.environ["TM_CONV_BLOCKS"] = "7"
        for last in (0, 1, 0, 1):
            os.environ["TM_LAST_BLOCKS"] = str(last)
            for _ in range(3):  # (the later calls replay a captured graph)
                r = model.compute_graph(graph, node_energy=True)
            report = model.engine.memory_report()
            key = f"{precision}/{name}"
            for k in ("energy", "node_energy", "forces", "dE_dstrain"):
                out.setdefault(f"{key}/{k}", []).append(np.array(r[k]))
            out.setdefault(f"{key}/info", []).append([report["last_blocks"], report["node_arena_used"]])
            out.setdefault(f"{key}/alone", []).append(model.compute_graph(graph, forces=False, virial=False)["energy"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("variant, rounding", [
    *((v, 0) for v in ("residual", "density", "agnesi_zbl", "hidden_l2", "nonlinear")),
    *((v, 1) for v in ("three_layers", "bias_readout_multihead"))])  # (cuBLAS, whose last bits vary with the rows of a call)
def test_last_layer_in_blocks_keeps_the_energies(tmp_path, variant_cases, variant, rounding):
    """TM_LAST_BLOCKS: each block of the last layer runs forward and then backward. Every atom's energy keeps its bits where
    the last readouts do not take cuBLAS, and the gradients change by the order of their atomic additions."""
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_LAST, tmp_path / "last.npz", tmp_path / "model.tmace", cwd=ROOT, timeout=900,
               env=python_env({}, remove=["TM_CONV_BLOCKS", "TM_LAST_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC"]))
    with np.load(tmp_path / "last.npz") as f:
        for key in f.files:
            v = f[key]
            if key.endswith("/info"):
                assert v[0, 0] == v[2, 0] == 0 and v[1, 0] == v[3, 0] == 7, key
                # (a little more where three small layers have their peak below the last one)
                assert v[1, 1] <= v[0, 1] * (1.01 if variant == "three_layers" else 1) and v[0, 1] == v[2, 1], key
                continue
            fp64 = key.startswith("fp64")
            tol = (1e-11 if fp64 else 2e-5) if key.endswith(("/forces", "/dE_dstrain")) else \
                rounding * (1e-13 if fp64 else 1e-6)
            tol *= max(1, np.abs(v[0]).max())
            for n in (1, 2, 3):
                np.testing.assert_allclose(v[n], v[0], rtol=0, atol=tol, err_msg=key)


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
    # 0: the call runs whole, 1: in blocks, 2: also with the harmonics of one block at a time, 3: in tiles
    engine.reserve_external = int(reserve)
    r = model.compute_graph(graph)
    report = engine.memory_report()
    if report["tile_rows_active"]:
        return 3, r
    return 2 if report["sph_blocks"] else 1 if report["conv_blocks"] else 0, r


first, ref = call(0)
ways, energy, forces = [first], [ref["energy"]], [ref["forces"]]
low = 0
for target in (1, 2):
    # Keep the call that actually ran this way. Free memory can move by tens of MiB between calls,
    # so probing again just past a measured boundary can pick the previous plan.
    high = engine.memory_report()["device_total"]
    while high - low > 1 << 20:
        middle = (low + high) // 2
        now, r = call(middle)
        if now == target:
            low = middle  # the next plan must occur at a larger reserve
            break
        if now < target:
            low = middle
        else:
            high = middle
    else:
        raise AssertionError(f"missed block plan {target} at reserves {low} to {high}")
    ways.append(now)
    energy.append(r["energy"])
    forces.append(r["forces"])
np.savez(sys.argv[1], ways=ways, energy=energy, forces=forces)
"""


def test_blocks_come_before_tiles(tmp_path, variant_cases):
    """A call that does not fit whole takes more blocks of receivers, and then the harmonics of one block at a time, before it
    is cut into tiles."""
    variant_cases("residual")[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_SHORT, tmp_path / "short.npz", tmp_path / "model.tmace", cwd=ROOT, timeout=900,
               env=python_env({}, remove=["TM_CONV_BLOCKS", "TM_SPH_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC"]))
    with np.load(tmp_path / "short.npz") as f:
        np.testing.assert_array_equal(f["ways"], [0, 1, 2])
        for k in (1, 2):
            np.testing.assert_allclose(f["energy"][k], f["energy"][0], rtol=1e-7)
            np.testing.assert_allclose(f["forces"][k], f["forces"][0], rtol=0, atol=2e-5)


_ALIKE = r"""
import sys
import numpy as np
from turbomace import load
from support.helpers import sample_structures

model = load(sys.argv[2], device="cuda", precision="fp32")
engine = model.engine
engine.regen_edges = 1  # (as from 2^20 atoms: after a call in tiles the next search only counts the edges)
atoms = sample_structures()[0] * (12, 12, 12)  # 27,648 atoms
start, rng = atoms.positions.copy(), np.random.default_rng(0)


def call():
    # every atom moves, so that the list is new and has a few edges more or fewer
    atoms.positions = start + rng.uniform(-0.003, 0.003, start.shape)
    model.compute(atoms, skin=0.0)
    report = engine.memory_report()
    return [report[k] for k in ("tile_rows_active", "conv_blocks", "sph_blocks")]


low, high = 0, engine.memory_report()["device_total"]
call()
while high - low > 1 << 20:  # the largest reserve without tiles
    engine.reserve_external = (low + high) // 2
    if call()[0]:
        high = (low + high) // 2
    else:
        low = (low + high) // 2
ways = []
for step in (-64, *range(-10, 11), 64):
    engine.reserve_external = max(0, low + step * (4 << 20))  # (forgets the last choice)
    ways.append([call() for _ in range(4)])
np.save(sys.argv[1], ways)
"""


@pytest.mark.parametrize("variant", ["residual", "agnesi_zbl"])
def test_calls_near_the_limit_choose_alike(tmp_path, variant_cases, variant):
    """Calls with new lists, 40 MiB below to 40 MiB above the memory from which a cell runs in tiles, and 256 MiB from it:
    each call chooses what the one before it did, whether that ran whole, in blocks or in tiles."""
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    run_python(_ALIKE, tmp_path / "ways.npy", tmp_path / "model.tmace", cwd=ROOT, timeout=900,
               env=python_env({}, remove=["TM_CONV_BLOCKS", "TM_SPH_BLOCKS", "TM_DETERMINISTIC", "TM_CONV_ATOMIC"]))
    ways = np.load(tmp_path / "ways.npy")
    np.testing.assert_array_equal(ways, np.broadcast_to(ways[:, :1], ways.shape))
    assert ways[0, 0, 0] == 0 and ways[-1, 0, 0] > 0
