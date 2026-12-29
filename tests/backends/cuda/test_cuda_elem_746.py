"""Elementwise and geometry kernels (#746). Each switch below changes where values come from or which kernel computes
them, not the arithmetic, so energies, forces, stress and node energies equal the switch off bit for bit:

- TM_SPH_FIXL: the per-edge harmonic kernels (k_geom, the dE/dvec kernels, the per-tile harmonics) instantiated for
  degree 3 instead of one kernel sized for degree 6 (degrees 1 and 2 keep the runtime dispatch: covered as such);
- TM_RO_SMEM: the fused readout with its composed matrix in shared memory and one wave of CTAs looping over nodes,
  above one wave of node groups;
- TM_ZERO_FLAT: the gradient zeroing launch as one wave of CTAs with 16-byte stores;
- TM_GEOM_STAGE: k_geom's harmonics rows written by the whole warp through shared memory (degree 3);
- TM_BASIS_DIV: a density block's node_div folded into the first conv's basis-path linear (fp64) scales in the
  products' kernels (outputs forward, dE/dy rows as read backward) instead of passes over y and dE/dy.

Covered: degrees 1, 2 and 3, readout hidden widths 16 and 24 (padded rows of 16 and 32), ZBL, density blocks (the
basis path takes the 8000-atom graph in fp64: checked in TM_DEBUG's output), fp64 and fp32, a skin
list (dead slots), a graph of 8000 atoms (more node groups than one wave of readout CTAs), a tiled call and replays.
Environment switches are read once per process: one subprocess per configuration. TM_DETERMINISTIC=1 in both, so
fp32's atomic dE/dH receiver does not make identical runs differ."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

SWITCHES = ("TM_SPH_FIXL", "TM_RO_SMEM", "TM_ZERO_FLAT", "TM_GEOM_STAGE", "TM_BASIS_DIV")

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
probe = sys.argv[2:] == ["probe"]
big = bulk("C", "diamond", a=3.57, cubic=True) * (10, 10, 10)  # 8000 atoms
big.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(big)))
big.rattle(0.1, seed=1)
cases = {"l3": VARIANTS["residual"], "l2": VARIANTS["corr2_lmax2"], "l1": dict(max_ell=1, hidden="8x0e+8x1o"),
         "mlp24": dict(mlp="24x0e"), "zbl": VARIANTS["agnesi_zbl"], "density": VARIANTS["density"]}
for name, kw in cases.items():
    if probe and name != "l3":
        continue
    prog = export_model(make_model(**kw))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        for gname, structs, skin in (("small", sample_structures(), 0.0), ("big", [big], 1.0)):
            if probe and gname != "small":
                continue
            g, gc, gp = build_graph(structs, tm.r_max + skin, tm.species_of)
            for rep in range(2):
                for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
                    out[f"{name}/{precision}/{gname}/r{rep}/{k}"] = np.asarray(v)
        if probe:
            continue
        tm.engine.tile_rows = 7  # per-tile geometry and harmonics
        g, gc, gp = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True, cells=gc, pbc=gp).items():
            out[f"{name}/{precision}/tiled/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
'''


def test_cuda_elem_switches_bit_identical(tmp_path):
    skip_unless_cuda()
    res = {}
    for tag, env in (("new", {}), ("old", dict.fromkeys(SWITCHES, "0"))):
        env.update(TM_DETERMINISTIC="1", TM_DEBUG="1")
        path = tmp_path / f"{tag}.npz"
        log = run_python(SCRIPT, path, cwd=ROOT, env=python_env(env, remove=SWITCHES), timeout=1800).stderr
        assert "the linear after it folded in" in log  # (the basis path)
        for way in ("forward", "backward"):
            assert (f"the folded node_div scaled in the products ({way})" in log) == (tag == "new")
        res[tag] = dict(np.load(path))
    new, old = res["new"], res["old"]
    assert new.keys() == old.keys() and new
    assert any(k.endswith("forces") for k in new)
    for key in new:
        if "/r0/" in key:
            assert np.array_equal(new[key], new[key.replace("/r0/", "/r1/")]), key
        assert np.array_equal(new[key], old[key]), key


@pytest.mark.slow
def test_cuda_elem_switches_individually(tmp_path):
    """Keep the same projection order with full degree-three gradient rows (#1264)."""
    skip_unless_cuda()
    reference = None
    differences = []
    for switch in (None, *SWITCHES):
        # Neither the fused backward nor the four-value compact row goes
        # through dvec_edge's contraction of all 16 gradient components.
        env = python_env({"TM_DETERMINISTIC": "1", "TM_CONV_BWD_FUSE": "0", "TM_RECV_COMPACT_GY": "0"},
                         remove=SWITCHES)
        if switch:
            env[switch] = "0"
        path = tmp_path / f"{switch}.npz"
        run_python(SCRIPT, path, "probe", cwd=ROOT, env=env)
        with np.load(path) as arrays:
            got = dict(arrays)
        if reference is None:
            assert "l3/fp64/small/r0/forces" in got
            assert "l3/fp32/small/r0/forces" in got
            reference = got
            continue
        assert got.keys() == reference.keys()
        for key, value in got.items():
            if not np.array_equal(value, reference[key]):
                delta = np.abs(value - reference[key])
                differences.append((switch, key, int(np.count_nonzero(delta)), float(delta.max())))
    assert not differences, f"(disabled switch, output, changed elements, max absolute error) {differences}"
