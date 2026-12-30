"""MACE-MPA-0's density blocks with fewer passes (#746), each behind its own switch:

- TM_LIN_COMPOSE_DIV: the first layer's message linear (with its folded node_div) composed into the elem_linear that
  reads it, one per-element linear of the conv output;
- TM_CONV_BASIS_ELEM: the conv basis folds that per-element linear in (G per receiver element);
- TM_SYMCON_DIV: the symmetric contraction's tree backward does the folded node_div's backward (dE/drho, dE/dx);
- TM_ZBL_DV_WARP: the large-graph ZBL kernel's backward reads the dV/dr its forward stored;
- TM_SYMCON_DIVF: the tree kernels also do the node_div's forward, scaling the linear's unscaled output as they read
  it (the same bits; default fp32 engines only);
- TM_PLAN_DIV: the plan does not keep the scaled message for a node_div backward that the contraction does (the same
  bits in less memory);
- TM_ZBL_ES / TM_ZBL_BWD_ES: the ZBL op's forward (same bits) and backward (rounding level) in the density pair's
  k_edge_sum2 launches; TM_ZBL_F32: fp32 engines evaluate the potential in float arithmetic, TM_ZBL_FAST the double
  one with u^p by multiplications and r / a once (rounding level).

The model has MACE-MPA-0's structure (density first and residual blocks, Agnesi transform, ZBL) with 32 channels, so a
node's channels fit in one CUDA block. Each setting runs in its own process (the switches are read once): fp64 within
1e-11 of all switches off, fp32 near it, the same bits from call to call, untiled, tiled, checkpointed and energy-only,
on the default path and with the conv basis; and the debug notes show each fusion was taken."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
import torch
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
prog = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                               first_block="RealAgnosticDensityInteractionBlock", hidden="32x0e+32x1o",
                               distance_transform="Agnesi", pair_repulsion=True))
out = {}
for precision in ("fp64", "fp32"):
    tm = load(prog, device="cuda", precision=precision)
    for copies in (1, 40):  # 22 and 880 nodes (the small-row kernels, then TF32 / the large-tile kernels)
        g, _, _ = build_graph(sample_structures() * copies, tm.r_max, tm.species_of)
        for mode in ("plain", "tiled", "ckpt", "energy"):
            tm.engine.tile_rows = 40 if mode == "tiled" else 0
            tm.engine.checkpointing = mode == "ckpt"
            for rep in range(2):
                res = tm.compute_graph(g, forces=mode != "energy", virial=mode != "energy", node_energy=True)
                for k, v in res.items():
                    out[f"{precision}/{copies}/{mode}/{rep}/{k}"] = np.asarray(v, dtype=np.float64)
        tm.engine.tile_rows = 0
        tm.engine.checkpointing = False
np.savez(sys.argv[1], **out)
'''

OFF = {"TM_LIN_COMPOSE_DIV": "0", "TM_SYMCON_DIV": "0", "TM_CONV_BASIS_ELEM": "0"}
NOTES = {"TM_LIN_COMPOSE_DIV": "composed into its elem_linear", "TM_SYMCON_DIV": "node_div backward in the tree kernel",
         "TM_CONV_BASIS_ELEM": ", per element)"}


def _run(tmp_path, tag, env):
    path = tmp_path / f"{tag}.npz"
    r = run_python(SCRIPT, path, cwd=ROOT, env=python_env({"TM_DEBUG": "1", **env}), timeout=1800)
    return dict(np.load(path)), r.stderr


def _close(new, old, key, rtol):
    scale = max(np.abs(old).max(), 1e-300)
    assert np.abs(new - old).max() <= rtol * scale, (key, np.abs(new - old).max() / scale)


@pytest.mark.parametrize("basis", ["0", "1"])
def test_cuda_density_fusions_match_unfused(tmp_path, basis):
    skip_unless_cuda()
    common = {"TM_CONV_BASIS": basis, "TM_CONV_BASIS_MIN": "1"}  # (the basis on these small graphs too)
    ref, _ = _run(tmp_path, "off", {**common, **OFF})
    # (the per-element basis fold takes the composed linear: TM_CONV_BASIS_ELEM with TM_LIN_COMPOSE_DIV)
    settings = {"all": {}, "compose": {**OFF, "TM_LIN_COMPOSE_DIV": "1"}, "symcon": {**OFF, "TM_SYMCON_DIV": "1"}}
    if basis == "1":
        settings["elem"] = {**OFF, "TM_LIN_COMPOSE_DIV": "1", "TM_CONV_BASIS_ELEM": "1"}
    taken = {"all": set(NOTES), "compose": {"TM_LIN_COMPOSE_DIV"}, "symcon": {"TM_SYMCON_DIV"},
             "elem": {"TM_LIN_COMPOSE_DIV", "TM_CONV_BASIS_ELEM"}}
    for tag, env in settings.items():
        new, err = _run(tmp_path, tag, {**common, **env})
        for name, note in NOTES.items():
            if name == "TM_CONV_BASIS_ELEM" and basis == "0":
                assert note not in err, (tag, name)
            else:
                assert (note in err) == (name in taken[tag]), (tag, name, err[-3000:])
        assert new.keys() == ref.keys() and new
        for key in new:
            _close(new[key], ref[key], (tag, key), 1e-11 if key.startswith("fp64") else 3e-5)
            if "/0/" in key:  # run to run
                assert np.array_equal(new[key], new[key.replace("/0/", "/1/")]), (tag, key)


def test_cuda_zbl_dv_warp_is_bit_identical(tmp_path):
    """TM_ZBL_DV_WARP (#746): the warp-per-node ZBL kernel (forced: TM_ZBL_BLOCK=0) stores dV/dr in its forward and its
    backward reads it, the same values, so the same bits as evaluating the potential again (TM_ZBL_BWD_ES off: it needs
    the stored dV/dr, so with TM_ZBL_DV_WARP=0 the backward is not fused and its sums run in another order)."""
    skip_unless_cuda()
    res = {}
    for flag in ("1", "0"):
        env = {"TM_ZBL_BLOCK": "0", "TM_ZBL_DV_WARP": flag, "TM_ZBL_BWD_ES": "0", "TM_DETERMINISTIC": "1"}
        res[flag], _ = _run(tmp_path, f"zbl{flag}", env)
    assert res["1"].keys() == res["0"].keys() and res["1"]
    for key in res["1"]:
        assert np.array_equal(res["1"][key], res["0"][key]), key


def test_cuda_symcon_divf_is_bit_identical(tmp_path):
    """TM_SYMCON_DIVF (#746): the linear writes x unscaled and the tree kernels read x / (a rho + b) with the node_div's
    arithmetic, forward and backward: the same bits as the linear (or the in-place pass) scaling it, on the default
    path and with the conv basis, untiled (fused), tiled, checkpointed and energy-only (not fused)."""
    skip_unless_cuda()
    for basis in ("0", "1"):
        common = {"TM_CONV_BASIS": basis, "TM_CONV_BASIS_MIN": "1", "TM_DETERMINISTIC": "1"}  # (no atomics)
        off, err0 = _run(tmp_path, f"divf0-{basis}", {**common, "TM_SYMCON_DIVF": "0"})
        on, err1 = _run(tmp_path, f"divf1-{basis}", {**common, "TM_SYMCON_DIVF": "1"})  # (fp64 too)
        assert "node_div forward in the tree kernel" in err1 and "node_div forward in the tree kernel" not in err0
        assert on.keys() == off.keys() and on
        for key in on:
            assert np.array_equal(on[key], off[key]), (basis, key)


def test_cuda_plan_frees_scaled_messages(tmp_path):
    """TM_PLAN_DIV: when the contraction does the node_div's backward, the plan gives the memory of the scaled message
    to the gradient of the convolution's output. The same bits with a smaller arena untiled, and nothing changes tiled,
    checkpointed or energy-only."""
    import re

    skip_unless_cuda()
    for basis in ("0", "1"):
        common = {"TM_CONV_BASIS": basis, "TM_CONV_BASIS_MIN": "1", "TM_DETERMINISTIC": "1"}
        off, err0 = _run(tmp_path, f"plan0-{basis}", {**common, "TM_PLAN_DIV": "0"})
        on, err1 = _run(tmp_path, f"plan1-{basis}", common)
        assert on.keys() == off.keys() and on
        for key in on:
            assert np.array_equal(on[key], off[key]), (basis, key)
        peak0, peak1 = ([float(x) for x in re.findall(r"^arena: .*? peak ([0-9.]+) KB/atom", err, re.M)]
                        for err in (err0, err1))
        assert len(peak0) == len(peak1) and all(a <= b for a, b in zip(peak1, peak0))
        assert sum(a < 0.9 * b for a, b in zip(peak1, peak0)) >= 4  # (both precisions and sizes)


def test_cuda_zbl_in_edge_sum_pair(tmp_path):
    """TM_ZBL_ES (#746): the ZBL forward inside the density pair's k_edge_sum2 launch gives the same bits (the warp
    kernel forced, TM_ZBL_BLOCK=0, as on large graphs); TM_ZBL_BWD_ES adds its backward term in the pair's backward
    launch, before the conv's terms instead of after: rounding level, the same bits run to run. TM_ZBL_F32 leaves fp64
    alone and keeps fp32 near the double-arithmetic potential; TM_ZBL_FAST (rounding level) leaves fp32 (float
    arithmetic) alone."""
    skip_unless_cuda()
    det = {"TM_DETERMINISTIC": "1"}  # (no atomics)
    base = {**det, "TM_ZBL_BLOCK": "0", "TM_ZBL_F32": "0"}
    off, err0 = _run(tmp_path, "zes0", {**base, "TM_ZBL_ES": "0", "TM_ZBL_BWD_ES": "0"})
    fwd, err1 = _run(tmp_path, "zes1", {**base, "TM_ZBL_BWD_ES": "0"})
    both, _ = _run(tmp_path, "zes2", base)
    f32, _ = _run(tmp_path, "zf32", {**det, "TM_ZBL_BLOCK": "0"})
    slow, _ = _run(tmp_path, "zfast0", {**det, "TM_ZBL_BLOCK": "0", "TM_ZBL_FAST": "0"})
    note = "zbl: the forward in the edge_sum pair's launch"
    assert note in err1 and note not in err0
    assert fwd.keys() == off.keys() == both.keys() == f32.keys() and off
    for key in off:
        assert np.array_equal(fwd[key], off[key]), key
        _close(both[key], off[key], key, 1e-12 if key.startswith("fp64") else 3e-5)
        if key.startswith("fp64"):
            assert np.array_equal(f32[key], both[key]), key
        else:
            _close(f32[key], both[key], key, 3e-5)
        if key.startswith("fp64"):
            _close(slow[key], f32[key], key, 1e-12)
        else:
            assert np.array_equal(slow[key], f32[key]), key
        if "/0/" in key:
            assert np.array_equal(both[key], both[key.replace("/0/", "/1/")]), key
            assert np.array_equal(f32[key], f32[key.replace("/0/", "/1/")]), key


_MPA_DENSITY = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

budget = int(sys.argv[3]) if len(sys.argv) > 3 else None
model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2], spline_mem_budget=budget)
out = {}
for repeat in ((4, 9, 4) if os.getenv("TM_TEST_DENSITY_LARGE") else (2, 4, 2)):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.rattle(.025, seed=24)
    # Include an active repulsive pair and move it through the covalent cutoff.
    atoms.positions[1] = atoms.positions[0] + [1.1, 1.1, 1.1]
    g, *_ = build_graph([atoms], model.r_max + .45, model.species_of)
    dg = model.device_graph(g, repeated=False)
    for step in (0, 1, 0):
        xyz = g.positions.copy()
        xyz[1] += .20 * step
        dg.positions = xyz
        res = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        out.update({f"{len(out)}/{k}": np.copy(v) for k, v in res.items()})
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_cuda_density_full_block(tmp_path, precision):
    """Exercise both ends of a graph resize with a full 128-channel density block."""
    import os
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the MPA-0 model")
    marker = "symcon: SM100 density tree with one block per 128-channel row"
    for flag in ("0", "1"):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "1", "TM_SYMCON_DIV": flag},
                         remove=("TM_JIT", "TM_SYMCON_DIVF", "TM_SYMLIN"))
        child = run_python(_MPA_DENSITY, tmp_path / f"{flag}.npz", precision, cwd=ROOT, env=env)
        assert (marker in child.stderr) == (flag == "1")
    with np.load(tmp_path / "0.npz") as off, np.load(tmp_path / "1.npz") as on:
        assert off.files == on.files and len(on.files) == 36
        for key in off.files:
            _close(on[key], off[key], key, 1e-11 if precision == "fp64" else 2e-5)


def test_cuda_mixed_density_zbl_selection(tmp_path):
    """Compare automatic SM100 fusion with separate ZBL as the engine changes graph sizes."""
    import os
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    marker = "zbl: the forward in the edge_sum pair"
    for name, overrides in (("full", {"TM_ZBL_BLOCK": "1"}), ("auto", {})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **overrides},
                         remove=("TM_ZBL_BLOCK", "TM_ZBL_ES", "TM_EDGE_SUM2", "TM_ZBL_BWD_ES"))
        child = run_python(_MPA_DENSITY, tmp_path / f"{name}.npz", "mixed", cwd=ROOT, env=env)
        assert (marker in child.stderr) == (name == "auto")
    with np.load(tmp_path / "full.npz") as full, np.load(tmp_path / "auto.npz") as auto:
        assert full.files == auto.files
        for key in full.files:
            if key.endswith("/energy") or key.endswith("/node_energy"):
                np.testing.assert_array_equal(auto[key], full[key], err_msg=key)
            else:
                scale = max(1., np.abs(full[key]).max())
                assert np.abs(auto[key] - full[key]).max() <= 2e-5 * scale, key


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_cuda_mpa_table_pitch(tmp_path, precision):
    """With room for only the logical columns, omit alignment without changing a single output bit."""
    import os
    import re
    import torch

    skip_unless_cuda()
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("set TM_REPEATED_MPA0 to the exported MPA-0 model")
    if precision != "fp32" and torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("mixed and planar fp64 alignment require SM80 or SM100")
    env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_SPLINE_PLANES": "1", "TM_TABLE_DEVICE": "1",
                      "TM_DETERMINISTIC": "1"}, remove=("TM_MX_H16",))
    padded = run_python(_MPA_DENSITY, tmp_path / "padded.npz", precision, cwd=ROOT, env=env)
    marker = "padded MPA-0 row to 1800 columns"
    assert "zbl: packed density columns on SM100" not in padded.stderr
    assert marker in padded.stderr
    prefix = 14 if precision == "fp64" else 28
    assert f"{prefix} leading scalars for aligned channel loads" in padded.stderr
    if precision == "mixed":
        assert "compact fp16 spline rows" in padded.stderr
    match = re.search(r"1 pair tables x (\d+) intervals x 1794 cols", padded.stderr)
    assert match
    budget = int(match[1]) * 1794 * 4 * (8 if precision == "fp64" else 4)
    tight = run_python(_MPA_DENSITY, tmp_path / "tight.npz", precision, str(budget), cwd=ROOT, env=env)
    assert marker not in tight.stderr and match[0] in tight.stderr
    assert "leading scalars for aligned channel loads" not in tight.stderr
    with np.load(tmp_path / "padded.npz") as full, np.load(tmp_path / "tight.npz") as limited:
        assert full.files == limited.files
        for key in full.files:
            np.testing.assert_array_equal(full[key], limited[key], err_msg=key)


@pytest.mark.parametrize("precision,zbl_f32", [
    ("fp32", "1"), ("mixed", "1"), ("fp64", "1"), ("fp32", "0"), ("mixed", "0"),
])
def test_cuda_mpa_density_columns(tmp_path, precision, zbl_f32):
    """The B200 density copy obeys the budget and preserves all outputs across size changes."""
    import os
    import re
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the exported MPA-0 model")
    env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_TABLE_DEVICE": "1", "TM_DETERMINISTIC": "1",
                      "TM_TEST_DENSITY_LARGE": "1"}, remove=("TM_ZBL_ES", "TM_EDGE_SUM2", "TM_ZBL_BLOCK"))
    env.update(TM_ZBL_F32=zbl_f32, TM_ZBL_SKIP="1", TM_ZBL_FAST="1", TM_SPLINE_PLANES="1", TM_ZBL_TABLE="1")
    full = run_python(_MPA_DENSITY, tmp_path / "full.npz", precision, cwd=ROOT, env=env)
    marker = "zbl: packed density columns on SM100"
    assert marker in full.stderr
    single = "zbl: single-element density pass on SM100"
    assert single in full.stderr
    fixed = "zbl: fixed packed density columns on SM100"
    assert (fixed in full.stderr) == (precision == "fp64" or zbl_f32 == "1")
    table = "zbl: packed pair table with p=5 on SM100"
    assert (table in full.stderr) == (fixed in full.stderr)
    match = re.search(r"1 pair tables x (\d+) intervals x 1794 cols", full.stderr)
    assert match
    # Allow the padded spline but no auxiliary copy.
    budget = int(match[1]) * 1800 * 4 * (8 if precision == "fp64" else 4) + 112
    tight = run_python(_MPA_DENSITY, tmp_path / "tight.npz", precision, str(budget), cwd=ROOT, env=env)
    assert marker not in tight.stderr and "padded MPA-0 row to 1800 columns" in tight.stderr
    assert single not in tight.stderr and fixed not in tight.stderr
    with np.load(tmp_path / "full.npz") as a, np.load(tmp_path / "tight.npz") as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_single_element_density_expands(tmp_path, precision):
    """A new species invalidates the single-element launch, even after graph replay."""
    import os
    import re
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the exported MPA-0 model")
    env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_TABLE_DEVICE": "1", "TM_DETERMINISTIC": "1"},
                     remove=("TM_ZBL_ES", "TM_EDGE_SUM2", "TM_ZBL_BLOCK"))
    env.update(TM_ZBL_F32="1", TM_ZBL_SKIP="1", TM_ZBL_FAST="1", TM_SPLINE_PLANES="1", TM_ZBL_TABLE="1",
               TM_PAIR_GRID="1", TM_PAIR_SEGS="128", TM_GRID_STEPS="1")
    script = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

path = os.environ["TM_REPEATED_MPA0"]
budget = int(sys.argv[3]) if len(sys.argv) > 3 else None
model = load(path, device="cuda", precision=sys.argv[1], spline_mem_budget=budget)
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 9
atoms.rattle(.02, seed=91)
atoms.positions[1] = atoms.positions[0] + [1.1, 1.1, 1.1]


def run(m):
    graph, *_ = build_graph([atoms], m.r_max + .45, m.species_of)
    dg = m.device_graph(graph, repeated=False)
    values = []
    for step in (0, 1, 0):
        xyz = graph.positions.copy()
        xyz[1] += .2 * step
        dg.positions = xyz
        out = m.compute_graph(dg, forces=True, virial=True, node_energy=True)
        values.append({key: np.copy(value) for key, value in out.items()})
    return values


run(model)
print("expanding species", file=sys.stderr, flush=True)
atoms.numbers[1] = 8
actual = run(model)
np.savez(sys.argv[2], **{f"{i}/{k}": v for i, result in enumerate(actual) for k, v in result.items()})
expected = run(load(path, device="cuda", precision=sys.argv[1], elements=[8, 14], spline_mem_budget=budget))
for a, b in zip(actual, expected):
    assert a.keys() == b.keys()
    for key in a:
        assert np.all(np.isfinite(a[key]))
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
"""
    result = run_python(script, precision, tmp_path / "auto.npz", cwd=ROOT, env=env)
    before, after = result.stderr.split("expanding species")
    marker = "zbl: single-element density pass on SM100"
    assert marker in before and marker not in after
    fixed = "zbl: fixed packed density columns on SM100"
    assert fixed in before
    assert "zbl: packed density columns on SM100" in after
    assert fixed in after
    table = "zbl: packed pair table with p=5 on SM100"
    assert table in before and table in after
    if precision == "fp64":
        # The mean for three pair grids is rounded to the nearest row.
        # The sum is at most three times that mean plus one. Allow
        # that many padded rows and the prefix, excluding the copy.
        match = re.search(r"3 pair tables x (\d+) intervals \(mean, per-pair grids\) x 1794 cols", after)
        assert match
        budget = (3 * int(match[1]) + 1) * 1800 * 4 * 8 + 112
        control = run_python(script, precision, tmp_path / "control.npz", str(budget), cwd=ROOT, env=env)
        expanded = control.stderr.split("expanding species")[1]
        assert "padded MPA-0 row" in expanded
        assert "zbl: packed density columns" not in expanded
    else:
        # TM_ZBL_FAST controls double arithmetic. With float repulsion it
        # only disqualifies the fixed-column launch, preserving the oracle.
        env["TM_ZBL_FAST"] = "0"
        control = run_python(script, precision, tmp_path / "control.npz", cwd=ROOT, env=env)
        assert fixed not in control.stderr
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "control.npz") as other:
        assert auto.files == other.files and len(auto.files) == 12
        for key in auto.files:
            np.testing.assert_array_equal(auto[key], other[key], err_msg=key)

    # Without the pair table, evaluate the identical pair parameters per
    # edge. Packed interpolation is still eligible after the species change.
    env.update(TM_ZBL_FAST="1", TM_ZBL_TABLE="0")
    generic = run_python(script, precision, tmp_path / "generic.npz", cwd=ROOT, env=env)
    assert table not in generic.stderr
    assert fixed in generic.stderr.split("expanding species")[1]
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "generic.npz") as other:
        assert auto.files == other.files
        for key in auto.files:
            np.testing.assert_array_equal(auto[key], other[key], err_msg=key)


_MPA_SM80 = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
out = {}
for n, cutoff in ((63, 6.45), (64, 6.45), (383, 6.45), (384, 6.45), (512, 6.66), (512, 6.80),
                  (512, 8.50), (768, 6.45), (769, 6.45)):
    print("SM80 CASE", n, cutoff, file=sys.stderr, flush=True)
    repeat = (2, 2, 2) if n <= 64 else (4, 4, (n + 127) // 128)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    del atoms[n:]
    atoms.rattle(.025, seed=24)
    atoms.positions[1] = atoms.positions[0] + 1.1
    g, *_ = build_graph([atoms], cutoff, model.species_of)
    degree = np.bincount(g.sender, minlength=n)  # symmetric list
    if cutoff == 6.66:
        assert 32 <= degree.mean() <= 64 < degree.max()
    if cutoff == 6.80:
        assert 64 < degree.mean() <= 96
    if cutoff == 8.50:
        assert degree.mean() > 96
    dg = model.device_graph(g, repeated=False)
    for step in (0, 1, 0):
        xyz = g.positions.copy()
        xyz[1] += .20 * step  # move through the covalent cutoff
        dg.positions = xyz
        res = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for k, v in res.items():
            out[f"{len(out)}/{k}"] = np.copy(v)
    res = model.compute_graph(dg, forces=False, virial=False)
    out[f"{len(out)}/energy"] = np.copy(res["energy"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_cuda_sm80_two_warp_density(tmp_path, precision):
    """Test both size limits, a dense outlier and repeated graph updates with an active ZBL pair."""
    import os
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    remove = ("TM_ZBL_BLOCK", "TM_ZBL_ES", "TM_ZBL_BWD_ES", "TM_EDGE_SUM2", "TM_ZBL_DV",
              "TM_ZBL_DV_WARP", "TM_ZBL_SKIP", "TM_ZBL_FAST", "TM_ZBL_F32", "TM_ZBL_TABLE", "TM_NODE_DIV")
    runs = [("block", {"TM_ZBL_BLOCK": "1"}), ("auto", {})]
    if precision == "fp32":
        runs.append(("det", {"TM_DETERMINISTIC": "1"}))
    for tag, overrides in runs:
        # The limits count stored edges, so the inactive ones stay in the rows.
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **overrides},
                         remove=remove)
        child = run_python(_MPA_SM80, tmp_path / f"{tag}.npz", precision, cwd=ROOT, env=env)
        cases = child.stderr.split("SM80 CASE ")[1:]
        taken = ["two warps per density pair on SM80" in case for case in cases]
        small = precision != "fp64"
        expect = [False, small, small, True, True, small, False, True, False]
        assert taken == (expect if tag == "auto" else [False] * len(expect))
    with np.load(tmp_path / "block.npz") as block, np.load(tmp_path / "auto.npz") as auto:
        assert block.files == auto.files
        for key in block.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(auto[key], block[key], err_msg=key)
            else:
                scale = max(1., np.abs(block[key]).max())
                tol = 1e-11 if precision == "fp64" else 2e-5
                assert np.abs(auto[key] - block[key]).max() <= tol * scale, key


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_cuda_split_density_pair(tmp_path, precision):
    """The split export should fuse ZBL on medium cells and use adjacent density columns."""
    import os
    import torch

    skip_unless_cuda()
    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and the MPA-0 model")
    from bench.split_radial import split_program
    from turbomace.program import Program

    path = tmp_path / "split.tmace"
    split_program(Program.load(os.environ["TM_REPEATED_MPA0"])).save(str(path))
    for name, overrides in (("off", {"TM_ZBL_ES": "0"}), ("auto", {})):
        env = python_env({"TM_REPEATED_MPA0": str(path), "TM_DEBUG": "1", "TM_GRAPH": "1",
                          "TM_DETERMINISTIC": "0", "TM_TEST_DENSITY_LARGE": "1", **overrides},
                         remove=("TM_ZBL_BLOCK", "TM_EDGE_SUM2", "TM_ZBL_ES", "TM_ZBL_BWD_ES",
                                 "TM_CONV_LOC", "TM_CONV_ORDER", "TM_FUSE"))
        result = run_python(_MPA_DENSITY, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env)
        assert ("zbl: single-element density pass" in result.stderr) == (name == "auto" and precision == "fp32")
        assert "zbl: packed density columns" not in result.stderr
        assert ("zbl: two warps per density pair on SM100, N=512" in result.stderr) == (name == "auto")
    with np.load(tmp_path / "off.npz") as off, np.load(tmp_path / "auto.npz") as auto:
        assert off.files == auto.files and len(auto.files) == 36
        for key in off.files:
            _close(auto[key], off[key], key, 1e-11 if precision == "fp64" else 2e-5)
