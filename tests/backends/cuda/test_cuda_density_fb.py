"""Exercise the joint density-normalized contraction and terminal readout."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python


# The CUDA switches are cached per process. Each process also changes outputs
# on one engine to catch a stale unit seed or a skipped backward after replay.
_SCRIPT = r"""
import sys

import numpy as np
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
del atoms[4]  # a partial block, with more than one warp of neighbours
atoms.rattle(0.04, seed=61)
out = {}
requests = [(True, True, False)] * 4 + [(False, False, True), (False, True, False),
                                        (True, False, False), (True, True, True), (True, True, False)]
for prec in ("fp32", "mixed", "fp64"):
    tm = load(sys.argv[1], device="cuda", precision=prec)
    graph, *_ = build_graph([atoms], tm.r_max + 0.5, tm.species_of)
    g = tm.device_graph(graph)
    for i, (forces, virial, node_energy) in enumerate(requests):
        g.positions = atoms.positions + np.random.default_rng(i).uniform(-0.02, 0.02, atoms.positions.shape)
        result = tm.compute_graph(g, forces=forces, virial=virial, node_energy=node_energy)
        assert ("forces" in result) == forces
        assert ("dE_dstrain" in result) == virial
        assert ("node_energy" in result) == node_energy
        for k, v in result.items():
            assert np.all(np.isfinite(v))
            out[f"{prec}/{i}/{k}"] = np.array(v, copy=True)
np.savez(sys.argv[2], **out)
"""


@pytest.mark.cuda
@requires_cuda
def test_density_readout_switches(tmp_path):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    p = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                                first_block="RealAgnosticDensityInteractionBlock",
                                hidden="128x0e+128x1o", mlp="16x0e", zs=(14,), r_max=6.0,
                                distance_transform="Agnesi", pair_repulsion=True))
    model = tmp_path / "density.tmace"
    p.save(str(model))

    def run(name, fused=False, **settings):
        env = python_env({"TM_DEBUG": "1", "TM_CONV_ATOMIC": "0", **settings},
                         remove=("TM_JIT", "TM_FUSE", "TM_RO_FB", "TM_SYMLIN", "TM_SYMLIN_MAXN", "TM_PLAN",
                                 "TM_CONV_L0_CPT", "TM_CONV_L0_RLB", "TM_CONV_BASIS", "TM_CONV_BASIS_MIN",
                                 "TM_CONV_L0", "TM_SYMCON_DFS", "TM_SYMCON_TREE", "TM_DETERMINISTIC",
                                 "TM_SYMCON_DIV", "TM_SYMCON_DIVF", "TM_NODE_DIV"))
        path = tmp_path / f"{name}.npz"
        result = run_python(_SCRIPT, model, path, env=env, cwd=ROOT)
        active = "both readout passes and density gradient" in result.stderr
        assert active == fused, result.stderr
        with np.load(path) as data:
            return dict(data)

    ref = run("control", TM_SYMLIN_MAXN="256")
    for result in (run("joint", fused=True), run("no_readout", TM_RO_FB="0"),
                   run("no_symlin", TM_SYMLIN="0")):
        assert result.keys() == ref.keys()
        for k, v in ref.items():
            np.testing.assert_array_equal(result[k], v, err_msg=k)
