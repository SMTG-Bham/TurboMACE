"""MACEField models with ``l >= 2`` hidden features (#641 part 2b): the ``field_tp`` op on the CPU engine (fp64, fp32),
the CUDA engine (fp64, fp32) and the reference executor, against mace-field's own calculator.

No released mace-field checkpoint inspected so far has ``l >= 2`` hidden features (MACEField-MH-1 and the tutorial's
BaTiO3 and SiO2 checkpoints are ``0e+1o``; ``test_macefield_mh1.py``). The oracle is therefore synthetic:
``MACEField`` models built through mace-field's public constructor with seeded weights, then evaluated by its public
``MACECalculator`` (energy, forces, stress, polarization, Born effective charges, susceptibility). The hidden irreps
cover ``l = 2`` and ``l = 3`` and both parities (the antisymmetric ``1o -> 1e`` and the ``2e -> 2o`` couplings).
mace-field's model does not run with different multiplicities across its hidden blocks, so an op-level case with
random couplings between blocks of different input and output multiplicities checks the engines against the
reference executor and finite differences instead.

The oracle runs in a subprocess (``tests/support/macefield_lmax_oracle.py``) with mace-field's package first on the
path; set ``TM_MACEFIELD_OVERLAY``.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")
_SKIP = None if (_OVERLAY and Path(_OVERLAY).is_dir()) else "set TM_MACEFIELD_OVERLAY (mace-field's package directory)"
pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

HIDDEN = ["8x0e+8x1o+8x2e", "6x0e+6x1o+6x1e+6x2e+6x2o", "4x0e+4x1o+4x2e+4x3o"]
FIELD = (0.125, -0.25, 0.375)


@pytest.fixture(scope="module", params=HIDDEN)
def case(request, tmp_path_factory):
    from ase import Atoms

    from turbomace import load

    out = tmp_path_factory.mktemp("lmax")
    script = Path(__file__).resolve().parents[1] / "support" / "macefield_lmax_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])))
    r = subprocess.run([sys.executable, "-W", "ignore", str(script), str(out), request.param], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    ref = np.load(out / "oracle.npz")
    at = Atoms(numbers=ref["numbers"], positions=ref["positions"], cell=ref["cell"], pbc=True)
    path = str(out / "program.tmace")
    return dict(ref=ref, at=at, path=path, tm=load(path, radial="exact"), hidden=request.param)


def _with_field(at, field):
    a = at.copy()
    a.info["external_field"] = list(field)
    return a


def _cuda(path, precision="fp64"):
    from support.devices import cuda_available

    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    from turbomace import load

    return load(path, device="cuda", precision=precision, radial="exact")


def _check(tm, case, precision):
    from ase.stress import full_3x3_to_voigt_6_stress

    ref, at = case["ref"], case["at"]
    n, vol = len(at), abs(np.linalg.det(at.cell.array))
    for tag, field in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
        res = tm.compute(_with_field(at, field), forces=True, stress=True)
        de = abs(float(res["energy"]) - float(ref[tag + "_energy"]))
        df = np.abs(res["forces"] - ref[tag + "_forces"]).max()
        ds = np.abs(full_3x3_to_voigt_6_stress(res["stress"]) - ref[tag + "_stress"]).max()
        dp = np.abs(res["dipole"] / vol - ref[tag + "_polarization"]).max()
        pscale = max(np.abs(ref[tag + "_polarization"]).max(), 1e-3)
        if precision == "fp64":
            assert de <= 1e-10 * n and df <= 1e-9 and ds <= 1e-9 and dp <= 1e-9, (tag, de, df, ds, dp)
        else:
            assert de <= 2e-5 * n and df <= 2e-3 and ds <= 2e-4 and dp <= 2e-4 * pscale, (tag, de, df, ds, dp)


def _check_response(tm, case):
    from turbomace.response import compute_with_response

    ref, at = case["ref"], case["at"]
    n = len(at)
    res = compute_with_response(tm, [_with_field(at, FIELD)], True, step=1e-4)
    bec = ref["field_becs"].reshape(n, 3, 3)
    chi = ref["field_polarizability"].reshape(3, 3)
    assert np.abs(res["becs"] - bec).max() <= 1e-5 * max(1.0, np.abs(bec).max())
    assert np.abs(res["susceptibility"] - chi).max() <= 1e-5 * max(1.0, np.abs(chi).max())
    assert np.abs(res["becs"].sum(0)).max() <= 1e-6 * max(1.0, np.abs(bec).max())


def test_program_and_guard(case):
    """The model has the hidden irreps asked for; its field block is one ``field_tp`` op (no ``dot_uvu`` /
    ``scale_uvu``); the field changes the oracle's energy and forces, and the polarisation is not zero."""
    ref, tm = case["ref"], case["tm"]
    assert str(ref["hidden"]) == case["hidden"]
    kinds = [op.op for op in tm.program.ops]
    assert kinds.count("field_tp") == 1 and "dot_uvu" not in kinds and "scale_uvu" not in kinds
    assert abs(float(ref["field_energy"]) - float(ref["zero_energy"])) > 1e-4
    assert np.abs(ref["field_forces"] - ref["zero_forces"]).max() > 1e-4
    assert np.abs(ref["field_polarization"]).max() > 1e-5


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_against_mace_field(case, precision):
    """The CPU engine at zero and at a general field: energy, forces, stress and the polarisation from the backward
    pass."""
    from turbomace import load

    _check(case["tm"] if precision == "fp64" else load(case["path"], precision="fp32", radial="exact"), case, precision)


def test_cpu_response_against_mace_field(case):
    """Born effective charges and susceptibility (central differences in the field) against mace-field's autograd."""
    _check_response(case["tm"], case)


def test_reference_executor(case):
    """The reference executor's ``field_tp`` (torch, autograd) against mace-field: energy, forces and stress."""
    from ase.stress import full_3x3_to_voigt_6_stress

    from turbomace.reference.executor import compute_atoms

    ref, at = case["ref"], case["at"]
    res = compute_atoms(case["tm"].program, [at], external_field=[FIELD])
    assert abs(float(res["energy"][0]) - float(ref["field_energy"])) <= 1e-10 * len(at)
    assert np.abs(res["forces"] - ref["field_forces"]).max() <= 1e-9
    assert np.abs(full_3x3_to_voigt_6_stress(res["stress"][0]) - ref["field_stress"]).max() <= 1e-9


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_against_mace_field(case, precision):
    """The CUDA engine, as ``test_cpu_against_mace_field``."""
    _check(_cuda(case["path"], precision), case, precision)


@pytest.mark.cuda
def test_cuda_response_against_mace_field(case):
    """Born charges and susceptibility on CUDA (six evaluations that differ only in the field input)."""
    _check_response(_cuda(case["path"]), case)


@pytest.mark.cuda
def test_cuda_matches_the_cpu_engine(case):
    """A batch of two structures with different fields: each system's field reaches its own ``field_tp`` rows and
    its own dipole, on CUDA as on the CPU, and the batch equals the structures one at a time."""
    cpu, gpu, at = case["tm"], _cuda(case["path"]), case["at"]
    b = at.copy()
    b.rattle(0.02, seed=3)
    batch = [_with_field(at, FIELD), _with_field(b, (-0.25, 0.0, 0.125))]
    rc, rg = cpu.compute(batch), gpu.compute(batch)
    scale = max(1.0, np.abs(rc["forces"]).max())
    assert np.abs(rg["energy"] - rc["energy"]).max() <= 1e-10 * len(at)
    assert np.abs(rg["forces"] - rc["forces"]).max() <= 1e-10 * scale
    assert np.abs(rg["stress"] - rc["stress"]).max() <= 1e-10
    assert np.abs(rg["dipole"] - rc["dipole"]).max() <= 1e-9 * max(1.0, np.abs(rc["dipole"]).max())
    assert np.abs(rc["dipole"][0] - rc["dipole"][1]).max() > 1e-6
    for s, a in enumerate(batch):
        one = cpu.compute(a)
        assert abs(float(one["energy"]) - rc["energy"][s]) <= 1e-10 * len(at)


@pytest.mark.cuda
def test_cuda_receiver_tiling(case):
    """Forced receiver tiles: the layer holding the field block runs whole, the results equal the untiled call."""
    at = _with_field(case["at"], FIELD)
    whole = _cuda(case["path"])
    whole.engine.auto_tile = False
    tiled = _cuda(case["path"])
    tiled.engine.tile_rows = 4
    rw, rt = whole.compute(at), tiled.compute(at)
    assert tiled.engine.memory_report()["tile_rows_active"] == 4
    for k in ("energy", "forces", "stress", "dipole"):
        assert np.abs(np.asarray(rt[k]) - np.asarray(rw[k])).max() <= 1e-10 * max(1.0, np.abs(rw[k]).max()), k


_GRAPH_CHILD = """
import dataclasses, numpy as np
from ase.io import read
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
at = read({xyz!r})
tm = load({path!r}, device={device!r}, precision="fp64", radial="exact")
g, cells, pbcs = build_graph([at], tm.r_max, tm.species_of)
g = dataclasses.replace(g, version=next_graph_version())
out = []
for field in ([0.0, 0.0, 0.0], [0.125, -0.25, 0.375], [0.125, -0.25, 0.375], [-0.5, 0.25, 0.0]):
    for _ in range(3):  # direct call, capture, replay
        r = tm.compute_graph(g, cells=cells, pbc=pbcs, external_fields=[field])
        out.append(np.concatenate([np.ravel(r[k]) for k in ("energy", "forces", "dE_dstrain", "dipole")]))
np.save({out!r}, np.array(out))
"""


@pytest.mark.cuda
def test_cuda_graph_replay_reads_the_current_field(case, tmp_path):
    """The field_tp kernels read the field from the device, so a replayed CUDA graph at a new field gives that field's
    results: ``TM_GRAPH=1`` equals ``TM_GRAPH=0`` and the CPU engine."""
    from ase.io import write

    from support.devices import cuda_available
    from support.process_helpers import python_env, run_python

    if not cuda_available():
        pytest.skip("needs a CUDA build and device")
    xyz = str(tmp_path / "at.xyz")
    write(xyz, case["at"], format="extxyz")
    runs = {}
    for name, device, env in (("cpu", "cpu", {}), ("direct", "cuda", {"TM_GRAPH": "0"}),
                              ("graphs", "cuda", {"TM_GRAPH": "1", "TM_DEBUG": "1"})):
        out = str(tmp_path / f"{name}.npy")
        res = run_python(_GRAPH_CHILD.format(xyz=xyz, path=case["path"], device=device, out=out),
                         env=python_env(env, remove=("TM_PROFILE",)), options=("-W", "ignore"))
        runs[name] = np.load(out)
        if name == "graphs":
            assert "cuda graph: instantiated" in res.stderr, res.stderr[-3000:]
    d, g, c = runs["direct"], runs["graphs"], runs["cpu"]
    scale = max(1.0, np.abs(c).max())
    assert np.abs(g - d).max() <= 1e-12 * scale
    assert np.abs(d - c).max() <= 1e-9 * scale
    assert np.abs(d[3] - d[0]).max() > 1e-4


# ------------------------------------------------------------------------------- op level, unequal multiplicities
def _unequal_program(case):
    """The case's program with its ``field_tp`` replaced by linear -> field_tp -> linear through blocks of other
    multiplicities (inputs 5x0e+3x1o+7x2e, outputs 2x0e+9x1o+4x2e), with random channel mixings and random
    couplings ``C`` (not the Clebsch-Gordan ones: the op does not assume them)."""
    import copy

    from turbomace.program import Op

    P = copy.deepcopy(case["tm"].program)
    rng = np.random.default_rng(4)
    k = next(j for j, op in enumerate(P.ops) if op.op == "field_tp")
    ft = P.ops[k]
    h_ir = ft.attrs["irreps_in"]
    ls = [(l, p) for _, l, p in h_ir if l <= 2]
    mid_in = [[m, l, p] for m, (l, p) in zip((5, 3, 7, 4, 6), ls)]
    mid_out = [[m, l, p] for m, (l, p) in zip((2, 9, 4, 3, 5), ls)]

    def lin(x, out, ir_in, ir_out):
        attrs, params = {"irreps_in": ir_in, "irreps_out": ir_out, "paths": []}, {}
        for bi, (mi, li, pi) in enumerate(ir_in):
            for bo, (mo, lo, po) in enumerate(ir_out):
                if (li, pi) == (lo, po):
                    params[f"w{len(attrs['paths'])}"] = P.add_tensor("linear_w", rng.normal(size=(mi, mo)) / np.sqrt(mi))
                    attrs["paths"].append([bi, bo])
        return Op("linear", [x], out, attrs, params)

    h = ft.inputs[0]
    paths, params = [], {}
    for bi, (mi, li, _) in enumerate(mid_in):
        for bo, (mo, lo, _) in enumerate(mid_out):
            if abs(li - lo) <= 1 <= li + lo:
                j = len(paths)
                paths.append([bi, bo])
                params[f"w{j}"] = P.add_tensor("field_tp_w", 0.3 * rng.normal(size=(mi, mo)))
                params[f"c{j}"] = P.add_tensor("field_tp_c", rng.normal(size=(2 * li + 1, 3, 2 * lo + 1)))
    new = [lin(h, "ftx_in", h_ir, mid_in),
           Op("field_tp", ["ftx_in", ft.inputs[1]], "ftx_tp", {"irreps_in": mid_in, "irreps_out": mid_out,
                                                              "paths": paths}, params),
           lin("ftx_tp", ft.output, mid_out, h_ir)]
    P.ops[k:k + 1] = new
    return P, paths


def test_field_tp_unequal_multiplicities(case):
    """Random couplings between blocks of different multiplicities: the CPU engine (fp64) equals the reference
    executor (energy, forces), and its dipole equals the central difference of its energy in the field."""
    if case["hidden"] != HIDDEN[0]:
        pytest.skip("one model is enough")
    from turbomace import load
    from turbomace.reference.executor import compute_atoms

    P, paths = _unequal_program(case)
    assert len(paths) >= 4
    tm = load(P, radial="exact")
    at = case["at"]
    r = tm.compute(_with_field(at, FIELD), forces=True)
    ref = compute_atoms(P, [at], external_field=[FIELD])
    assert abs(float(r["energy"]) - float(ref["energy"][0])) <= 1e-10 * len(at)
    assert np.abs(r["forces"] - ref["forces"]).max() <= 1e-9 * max(1.0, np.abs(ref["forces"]).max())
    h = 1e-4
    fd = np.zeros(3)
    for mu in range(3):
        fp, fm = np.array(FIELD), np.array(FIELD)
        fp[mu] += h
        fm[mu] -= h
        ep = float(tm.compute(_with_field(at, fp), forces=False)["energy"])
        em = float(tm.compute(_with_field(at, fm), forces=False)["energy"])
        fd[mu] = -(ep - em) / (2 * h)
    assert np.abs(r["dipole"] - fd).max() <= 1e-6 * max(1.0, np.abs(fd).max())
    from support.devices import cuda_available

    if cuda_available():
        g = load(P, device="cuda", radial="exact").compute(_with_field(at, FIELD), forces=True)
        assert abs(float(g["energy"]) - float(r["energy"])) <= 1e-10 * len(at)
        assert np.abs(g["forces"] - r["forces"]).max() <= 1e-10 * max(1.0, np.abs(r["forces"]).max())
        assert np.abs(g["dipole"] - r["dipole"]).max() <= 1e-9 * max(1.0, np.abs(r["dipole"]).max())
