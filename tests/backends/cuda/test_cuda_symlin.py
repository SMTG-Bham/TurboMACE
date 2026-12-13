"""TM_SYMLIN (#746): the last layer's symmetric contraction (tree kernels) does the fused readout's passes (TM_FUSE bit 0)
in its own kernels: the forward stages each node's x in shared memory and runs the readout on it, the backward
computes the readout's backward and takes dE/dx from registers. The same operations in the same order as k_readout,
so every output has the same bits with TM_SYMLIN=2 (every size) as with TM_SYMLIN=0: fp64, fp32 and mixed precision, 22 and 880 nodes, untiled, tiled
and checkpointed (those keep the separate readout), energy-only calls, the ASE calculator's captured graphs, the
pair repulsion as a third energy input, and MACE-MPA-0's density blocks (with TM_SYMCON_DIV's node_div backward in the
same kernel). 32 channels (the kernels need a multiple of 32): four nodes per CUDA block. The switch is read once per process, hence one subprocess per
setting."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = pytest.mark.cuda

NAMES = ("residual", "agnesi_zbl", "density_zbl", "three_layers")

SCRIPT = r'''
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

VARIANTS = dict(VARIANTS, density_zbl=dict(block="RealAgnosticDensityResidualInteractionBlock",
                                           first_block="RealAgnosticDensityInteractionBlock",
                                           distance_transform="Agnesi", pair_repulsion=True))
out = {}
for name in sys.argv[2].split(","):
    prog = export_model(make_model(**dict(VARIANTS[name], hidden="32x0e+32x1o")))
    for precision in ("fp64", "fp32", "mixed"):
        tm = load(prog, device="cuda", precision=precision)
        print("MODEL", name, precision, file=sys.stderr, flush=True)
        for copies in (1, 40):
            g, _, _ = build_graph(sample_structures() * copies, tm.r_max, tm.species_of)
            for mode in ("plain", "tiled", "ckpt", "energy"):
                tm.engine.tile_rows = 40 if mode == "tiled" else 0
                tm.engine.checkpointing = mode == "ckpt"
                for rep in range(2):
                    res = tm.compute_graph(g, forces=mode != "energy", virial=mode != "energy", node_energy=True)
                    for k, v in res.items():
                        out[f"{name}/{precision}/{copies}/{mode}/{rep}/{k}"] = np.asarray(v)
            tm.engine.tile_rows = 0
            tm.engine.checkpointing = False
        atoms = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)  # (captured graphs, moved atoms)
        atoms.set_atomic_numbers(np.random.default_rng(0).choice((1, 6, 8), size=len(atoms)))
        atoms.calc = TurboMACECalculator(tm)
        rng, base = np.random.default_rng(1), atoms.positions.copy()
        for i in range(4):
            atoms.positions = base + rng.uniform(-0.05, 0.05, size=base.shape)
            out[f"{name}/{precision}/ase/{i}/forces"] = atoms.get_forces()
            out[f"{name}/{precision}/ase/{i}/stress"] = atoms.get_stress()
            out[f"{name}/{precision}/ase/{i}/energy"] = np.asarray(atoms.get_potential_energy())
np.savez(sys.argv[1], **out)
'''

NOTE = "the fused readout's passes in the tree kernels (TM_SYMLIN; forward 1, backward 1"


def _taken(stderr):
    took, cur = {}, None
    for line in stderr.splitlines():
        if line.startswith("MODEL "):
            cur = tuple(line.split()[1:3])
            took[cur] = False
        elif NOTE in line and cur is not None:
            took[cur] = True
    return took


def test_cuda_symlin_is_bit_identical(tmp_path):
    skip_unless_cuda()
    res, took = {}, {}
    for flag in ("2", "0"):  # (2: every size; the default 1 fuses graphs of up to 256 nodes)
        path = tmp_path / f"s{flag}.npz"
        env = python_env({"TM_SYMLIN": flag, "TM_DEBUG": "1", "TM_DETERMINISTIC": "1"})
        r = run_python(SCRIPT, path, ",".join(NAMES), cwd=ROOT, env=env, timeout=3000)
        res[flag] = dict(np.load(path))
        took[flag] = _taken(r.stderr)
    assert not any(took["0"].values())
    for name in NAMES[:3]:  # (three_layers: bits only; its readout tail need not take the fused shape)
        for p in ("fp64", "fp32", "mixed"):
            assert took["2"].get((name, p)), (name, p)
    new, old = res["2"], res["0"]
    assert new.keys() == old.keys() and new
    for key in new:
        assert np.array_equal(new[key], old[key]), (key, np.abs(new[key] - old[key]).max())
        if "/0/" in key and "/ase/" not in key:  # run to run
            assert np.array_equal(new[key], new[key.replace("/0/", "/1/")]), key
