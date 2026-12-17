"""A channel with exactly zero projection weights may be omitted from the spline."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python


_SCRIPT = r"""
import sys

import numpy as np
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

out = {}
for prec in ("fp32", "mixed"):
    tm = load(sys.argv[1], device="cuda", precision=prec, elements=[14, 32])
    for i, species in enumerate(("Si", "Ge", "SiGe", "Si", "Si")):
        size = (3, 3, 2) if i == 3 else (2, 2, 2)
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * size
        if species == "Ge":
            atoms.numbers[:] = 32
        elif species == "SiGe":
            atoms.numbers[::2] = 32
        del atoms[3]
        atoms.rattle(0.03, seed=11 + i)
        graph, *_ = build_graph([atoms], tm.r_max + 0.5, tm.species_of)
        gpu = tm.device_graph(graph)
        for j, (forces, virial) in enumerate([(True, True)] * 4 + [(False, True), (True, False), (True, True)]):
            gpu.positions = atoms.positions + np.random.default_rng(j).uniform(-0.03, 0.03, atoms.positions.shape)
            result = tm.compute_graph(gpu, forces=forces, virial=virial)
            for k, v in result.items():
                divisor = len(atoms) if k == "energy" else atoms.get_volume() if k == "dE_dstrain" else 1
                out[f"{prec}/{i}/{j}/{k}"] = np.asarray(v) / divisor
np.savez(sys.argv[2], **out)
"""


@pytest.mark.cuda
@requires_cuda
def test_projected_spline_channels(tmp_path):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    p = export_model(make_model(hidden="128x0e+128x1o", mlp="16x0e", zs=(14, 32), r_max=6.0))
    linear = next(o for o in p.ops if o.op == "linear" and len(o.attrs["paths"]) == 4)
    keep = np.zeros(128, dtype=bool)
    keep[2:122:3] = True  # 40 angular channels, not contiguous
    for i in (1, 2, 3):
        p.tensors[linear.params[f"w{i}"]][:, ~keep] = 0.0
    model = tmp_path / "forty.tmace"
    p.save(str(model))

    def run(name, expected, **overrides):
        env = python_env({"TM_DEBUG": "1", **overrides},
                         remove=("TM_DETERMINISTIC", "TM_JIT", "TM_FUSE", "TM_CONV_LOC", "TM_CONV_ORDER",
                                 "TM_CONV_L0_CPT", "TM_CONV_L0_RLB", "TM_CONV_L0", "TM_CONV_ATOMIC",
                                 "TM_CONV_BASIS", "TM_CONV_BASIS_MIN", "TM_CONV_BASIS_MB", "TM_CONV_BASIS_FOLD",
                                 "TM_CONV_BASIS_ZMAX", "TM_MX_BASIS_MIN", "TM_MX_H16", "TM_CONV_BWD_FUSE",
                                 "TM_LIN_SMALL", "TM_LIN_TC", "TM_RECV_Y00", "TM_CONV_FUSE"))
        path = tmp_path / f"{name}.npz"
        result = run_python(_SCRIPT, model, path, env=env, cwd=ROOT)
        if expected:
            # Si, Ge, and Si again must each project, even with both elements prepared.
            assert result.stderr.count("conv: preprojected") >= 6, result.stderr
        else:
            assert "conv: preprojected" not in result.stderr, result.stderr
        with np.load(path) as arrays:
            return dict(arrays)

    ref = run("control", False, TM_CONV_BASIS_MB="0")
    actual = run("projected", True)
    assert actual.keys() == ref.keys()
    for k, v in ref.items():
        np.testing.assert_allclose(actual[k], v, atol=1e-5, rtol=0.0, err_msg=k)
    # Even one extra nonzero angular projection column must prevent dispatch.
    p.tensors[linear.params["w1"]][0, 0] = 1e-12
    p.save(str(model))
    run("forty_one", False)
