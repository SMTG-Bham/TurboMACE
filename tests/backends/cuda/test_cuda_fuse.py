"""Op fusion (TM_FUSE, #760): the last layer's tail and the readouts as one elem_linear and one fused readout op (bit 0),
an element-dependent linear of the species embedding added to a linear's output as that linear's per-element bias
(bit 1), and the convs' spline locations once per call (bit 2, the same bits). The composed weights change rounding
only: every output matches TM_FUSE=0 to 1e-11 (fp64) and 2e-5 (fp32) relative, untiled, tiled and checkpointed, on
the small-row, TF32 (fp32 above 768 nodes) and cuBLAS (fp64 above 512 nodes) linear paths, energy-only calls and the
ASE calculator's replayed graphs included, and is the same from run to run (TM_DETERMINISTIC=1: fp32's atomic layer-2
backward varies); bit 2 alone gives the same bits as no fusion. Models whose ops do not have the shapes keep their
ops. With bit 1 the first product linear and its per-element bias compose into the linears reading it (#764), inside
the same tolerances. The switch is read once per process, hence one subprocess per setting."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

NAMES = ("residual", "plain_first", "density", "three_layers", "one_layer", "agnesi_zbl", "embedding_density")

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import FEATURES, make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in sys.argv[2].split(","):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        print("MODEL", name, precision, file=sys.stderr, flush=True)
        for copies in (1, 40):  # 22 and 880 nodes: the small-row kernels, then TF32 (fp32) or cuBLAS (fp64)
            structs = sample_structures() * copies
            feats = {k: list(v) * copies for k, v in FEATURES.items()} if "embedding" in name else None
            g, _, _ = build_graph(structs, tm.r_max, tm.species_of)
            for mode in ("plain", "tiled", "ckpt", "energy"):
                tm.engine.tile_rows = 40 if mode == "tiled" else 0
                tm.engine.checkpointing = mode == "ckpt"
                for rep in range(2):
                    res = tm.compute_graph(g, forces=mode != "energy", virial=mode != "energy", node_energy=True,
                                           features=feats)
                    for k, v in res.items():
                        out[f"{name}/{precision}/{copies}/{mode}/{rep}/{k}"] = np.asarray(v)
            tm.engine.tile_rows = 0
            tm.engine.checkpointing = False
        if "embedding" not in name:  # the calculator's captured graphs replay with moved atoms
            atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
            atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
            atoms.calc = TurboMACECalculator(tm)
            rng, base = np.random.default_rng(1), atoms.positions.copy()
            for i in range(5):
                atoms.positions = base + rng.uniform(-0.05, 0.05, size=base.shape)
                out[f"{name}/{precision}/ase/{i}/forces"] = atoms.get_forces()
                out[f"{name}/{precision}/ase/{i}/stress"] = atoms.get_stress()
                out[f"{name}/{precision}/ase/{i}/energy"] = np.asarray(atoms.get_potential_energy())
np.savez(sys.argv[1], **out)
'''


def _fused(stderr):
    """Which rewrites each model took, from the TM_DEBUG lines."""
    took, cur = {}, None
    for line in stderr.splitlines():
        if line.startswith("MODEL "):
            cur = tuple(line.split()[1:3])
            took[cur] = set()
        elif line.startswith("fuse: readout tail") and cur is not None:
            took[cur].add("readout")
        elif line.startswith("fuse: embedding linear as") and cur is not None:
            took[cur].add("bias")
        elif line.startswith("linears: a linear composed into its readers (with its per-element bias)") and cur:
            took[cur].add("compose_bias")
    return took


def test_cuda_fuse_matches_unfused(tmp_path):
    skip_unless_cuda()
    res, took = {}, {}
    for flag in ("7", "4", "0"):
        path = tmp_path / f"f{flag}.npz"
        env = python_env({"TM_FUSE": flag, "TM_DEBUG": "1", "TM_DETERMINISTIC": "1"})
        r = run_python(SCRIPT, path, ",".join(NAMES), cwd=ROOT, env=env, timeout=3000)
        res[flag] = dict(np.load(path))
        took[flag] = _fused(r.stderr)
    assert not any(took["0"].values()) and not any(took["4"].values())
    for p in ("fp64", "fp32"):  # MACE's residual first layer: both rewrites; the readout tail wherever the shapes fit
        # (and the first product linear, its skip now a per-element bias, composed into its readers with that bias:
        # TM_LIN_COMPOSE, #764)
        assert took["7"][("residual", p)] == {"readout", "bias", "compose_bias"}
        assert took["7"][("plain_first", p)] >= {"readout"}
        assert took["7"][("agnesi_zbl", p)] >= {"readout"}  # (the pair repulsion: a third energy input)
    new, old = res["7"], res["0"]
    assert new.keys() == old.keys() and new
    for key in new:
        tol = 1e-11 if "/fp64/" in key else 2e-5
        scale = max(1.0, float(np.abs(old[key]).max()))
        assert np.abs(new[key] - old[key]).max() <= tol * scale, (key, np.abs(new[key] - old[key]).max())
        if "/0/" in key and "/ase/" not in key:  # run to run
            assert np.array_equal(new[key], new[key.replace("/0/", "/1/")]), key
        assert np.array_equal(res["4"][key], old[key]), key  # (bit 2 alone: the same bits)
