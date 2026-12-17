"""Exercise scalar convolution, contraction and readout together, with no downloaded model."""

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


def _scalar_model(tmp_path):
    from support.helpers import make_model
    from turbomace._zero_projection import prune_zero_projection
    from turbomace.export.mace_export import export_model

    # Construct an exactly sparse model in every precision, including fp64.
    p = export_model(make_model(hidden="128x0e+128x1o", mlp="16x0e", zs=(14,), r_max=6.0, radial_MLP=(64, 64, 64)))
    linear = next(o for o in p.ops if o.op == "linear" and len(o.attrs["paths"]) == 10)
    for i, (_, target) in enumerate(linear.attrs["paths"]):
        if target:
            p.tensors[linear.params[f"w{i}"]].fill(0)
    q = prune_zero_projection(p)
    assert q is not p
    model = tmp_path / "scalar.tmace"
    q.save(str(model))

    return model


@pytest.mark.cuda
@requires_cuda
def test_scalar_readout_switches(tmp_path):
    model = _scalar_model(tmp_path)

    def run(name, *, fused=True, deterministic="1", **settings):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": deterministic, **settings},
                         remove=("TM_JIT", "TM_FUSE", "TM_RO_FB", "TM_SYMLIN", "TM_SYMLIN_MAXN", "TM_PLAN",
                                 "TM_CONV_L0_CPT", "TM_CONV_L0_RLB", "TM_CONV_BASIS", "TM_CONV_BASIS_MIN",
                                 "TM_CONV_L0", "TM_SYMCON_DFS", "TM_SYMCON_TREE"))
        path = tmp_path / f"{name}.npz"
        result = run_python(_SCRIPT, model, path, env=env, cwd=ROOT)
        active = "scalar polynomial and readout in one forward-backward pass" in result.stderr
        assert active == fused, result.stderr
        with np.load(path) as data:
            return dict(data)

    ref = run("control", fused=False, TM_CONV_L0_CPT="2", TM_RO_FB="0", TM_SYMLIN="0")
    for result in (run("deterministic"), run("no_readout", fused=False, TM_RO_FB="0"),
                   run("no_symlin", fused=False, TM_SYMLIN="0")):
        assert result.keys() == ref.keys()
        for k, v in ref.items():
            np.testing.assert_array_equal(result[k], v, err_msg=k)

    ref = run("atomic_off", fused=False, deterministic="0", TM_RO_FB="0", TM_SYMLIN="0")
    atomic = run("atomic", deterministic="0")
    assert ref.keys() == atomic.keys()
    for k, v in ref.items():
        atol = 1e-11 if k.startswith("fp64/") else 1e-5
        np.testing.assert_allclose(atomic[k], v, atol=atol, rtol=0, err_msg=k)


@pytest.mark.cuda
@requires_cuda
def test_scalar_basis_reverse(tmp_path):
    """Exercise shared skin edges, output switches and graph replay at 511 atoms."""
    model = _scalar_model(tmp_path)
    source = _SCRIPT.replace("cubic=True) * 2", "cubic=True) * 4")
    source = source.replace('("fp32", "mixed", "fp64")', '("fp32", "mixed")')

    def evaluate(tag, **knobs):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_GRAPH": "1", **knobs},
                         remove=("TM_JIT", "TM_FUSE", "TM_CONV_BASIS_J", "TM_CONV_BASIS", "TM_CONV_BASIS_MIN",
                                 "TM_MX_BASIS_MIN", "TM_DVEC_VIR", "TM_FORCES_WARP", "TM_TAIL_FOLD", "TM_TAIL_FUSE",
                                 "TM_TAIL_SMALL", "TM_CONV_BWD_FUSE", "TM_CONV_ATOMIC", "TM_PLAN"))
        path = tmp_path / f"{tag}.npz"
        result = run_python(source, model, path, env=env, cwd=ROOT)
        assert ("derivative folded into reverse" in result.stderr) == (tag == "pair"), result.stderr
        with np.load(path) as data:
            return dict(data)

    expected = evaluate("ordinary", TM_CONV_BASIS_J="4")
    actual = evaluate("pair")
    assert actual.keys() == expected.keys()
    for name, ref in expected.items():
        # Compare the sum over the whole cell as a stress or a per-atom energy.
        scale = 5.43 ** 3 * 64 if name.endswith("/dE_dstrain") else 511 if name.endswith("/energy") else 1
        tol = 5e-8 if name.endswith("/dE_dstrain") else 1e-5
        np.testing.assert_allclose(actual[name] / scale, ref / scale, atol=tol, rtol=0, err_msg=name)


@pytest.mark.cuda
@requires_cuda
def test_short_force_rows(tmp_path):
    """The row-local gather preserves the force and virial trees on replay."""
    model = _scalar_model(tmp_path)
    # The 63-atom vacancy graph fits the 32-block virial tree. Add a
    # denser 32-atom case whose rows extend beyond two warps.
    for i, source in enumerate((_SCRIPT, _SCRIPT.replace(
            'a=5.43, cubic=True) * 2', 'a=4.55, cubic=True) * (2, 2, 1)'))):
        outputs = []
        for tag, switch in (("independent", {}), ("tickets", {"TM_TAIL_FUSE": "1"}),
                            ("separate", {"TM_TAIL_FUSE": "0"})):
            env = python_env({"TM_DETERMINISTIC": "1", "TM_GRAPH": "1", **switch},
                             remove=("TM_TAIL_FUSE", "TM_FORCES_WARP", "TM_SPH_FIXL", "TM_DVEC_VIR",
                                     "TM_TAIL_SMALL", "TM_CONV_BWD_FUSE"))
            path = tmp_path / f"rows-{i}-{tag}.npz"
            run_python(source, model, path, cwd=ROOT, env=env)
            with np.load(path) as data:
                outputs.append(dict(data))
        assert outputs[0]
        for result in outputs[1:]:
            assert result.keys() == outputs[0].keys()
            for k, v in outputs[0].items():
                np.testing.assert_array_equal(result[k], v, err_msg=k)


@pytest.mark.cuda
@requires_cuda
def test_resident_position_upload(tmp_path):
    """Static replay must follow the pinned input, active stream and output mask."""
    model = _scalar_model(tmp_path)
    source = _SCRIPT.replace("del atoms[4]", "").replace("import sys", "import sys, torch").replace(
        "    g = tm.device_graph(graph)", """    g = tm.device_graph(graph)
    other = torch.cuda.Stream()
    current = torch.cuda.current_stream()""").replace(
        "        result = tm.compute_graph(g, forces=forces, virial=virial, node_energy=node_energy)",
        """        if i == 3:
            # Keep the old storage alive while replacing only the host input.
            io = tm._cuda_io
            old = io._in_host
            io._in_host = torch.empty_like(old, pin_memory=True)
            io._in_np = io._in_host.numpy()
            io._stage_key = io._stage_views = None
        with torch.cuda.stream(other if i in (2, 3) else current):
            result = tm.compute_graph(g, forces=forces, virial=virial, node_energy=node_energy)""")
    outputs = []
    for switch in ("0", "1"):
        env = python_env({"TM_DETERMINISTIC": "1", "TM_GRAPH": "1", "TM_STATIC_IO": switch},
                         remove=("TM_CG_LEAN", "TM_PACKED_IO", "TM_SIO_EDGES", "TM_GEOM_STAGE"))
        path = tmp_path / f"pinned-{switch}.npz"
        run_python(source, model, path, cwd=ROOT, env=env)
        with np.load(path) as data:
            outputs.append(dict(data))
    assert outputs[0] and outputs[0].keys() == outputs[1].keys()
    for k, v in outputs[0].items():
        np.testing.assert_array_equal(outputs[1][k], v, err_msg=k)
