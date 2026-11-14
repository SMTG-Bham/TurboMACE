"""Attention blocks (RealAgnosticAttResidualInteractionBlock, #23 att): the first layer's radial MLP exported as an
element-pair radial (TM_ATT_PAIR=0 keeps the per-edge edge_mlp op) and the lean edge MLP (TM_ATT_MLP=0 keeps the
original path). Parity of the default export with mace-torch is tests/qualification/test_q1_parity.py."""

from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS, check, engine_on_oracle_graph
from turbomace import load
from turbomace.export.mace_export import export_model

ATT = ["att", "att_mixed"]


def _export(name, pair, monkeypatch):
    monkeypatch.setenv("TM_ATT_PAIR", "1" if pair else "0")
    model = make_model(**VARIANTS[name])
    return model, export_model(model)


@pytest.mark.parametrize("name", ATT)
def test_att_first_layer_is_pair_radial(name, monkeypatch):
    """The first attention layer reads only the species embedding: its weights become columns of the shared
    radial op with element-pair inputs, the second keeps edge_mlp; the exact engine matches the edge_mlp export
    and mace-torch."""
    model, prog = _export(name, True, monkeypatch)
    _, prog_old = _export(name, False, monkeypatch)
    kinds = [op.op for op in prog.ops]
    kinds_old = [op.op for op in prog_old.ops]
    assert kinds.count("edge_mlp") == 1 and kinds_old.count("edge_mlp") == 2
    assert "radial" in kinds and "radial" not in kinds_old
    o = mace_oracle(model, sample_structures())
    a = engine_on_oracle_graph(load(prog, radial="exact"), o)
    b = engine_on_oracle_graph(load(prog_old, radial="exact"), o)
    for k in ("energy", "forces", "stress"):
        assert np.abs(a[k] - b[k]).max() < 1e-10 * max(1.0, np.abs(b[k]).max()), k
    check(o, a, 1e-10, 1e-9, 1e-9)


def test_att_pair_needs_bare_embedding(monkeypatch):
    """A first attention layer behind a joint (charge/spin) embedding keeps edge_mlp: its input is not a function
    of the species alone."""
    kw = dict(VARIANTS["att"], embedding=True)
    monkeypatch.setenv("TM_ATT_PAIR", "1")
    prog = export_model(make_model(**kw))
    kinds = [op.op for op in prog.ops]
    assert kinds.count("edge_mlp") == 2


_SCRIPT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS, engine_on_oracle_graph
from turbomace import load
from turbomace.export.mace_export import export_model
model = make_model(**VARIANTS[{name!r}])
o = mace_oracle(model, sample_structures())
tm = load(export_model(model), device={device!r}, precision={precision!r}, spline_tol=1e-10,
          spline_mem_budget=1536 << 20)
r = engine_on_oracle_graph(tm, o)
np.savez({out!r}, energy=r["energy"], forces=r["forces"], stress=r["stress"])
"""


def _run(tmp_path, name, device, precision, lean, extra=None):
    tag = "_".join(f"{k}{v}" for k, v in (extra or {}).items())
    out = tmp_path / f"{name}_{device}_{precision}_{int(lean)}{tag}.npz"
    env = python_env()
    env["TM_ATT_MLP"] = "1" if lean else "0"
    env["TM_ATT_PAIR"] = "0"  # both edge_mlp layers, so both paths run twice
    env.update(extra or {})
    env.pop("TM_PROFILE", None)
    tests = str(Path(__file__).resolve().parents[1])
    src = _SCRIPT.format(tests=tests, name=name, device=device, precision=precision, out=str(out))
    run_python(src, env=env)
    return dict(np.load(out))


def _lean_matches_original(tmp_path, name, device, precision):
    a = _run(tmp_path, name, device, precision, True)
    b = _run(tmp_path, name, device, precision, False)
    # apply_cutoff=True: the same operations in the same order; mixed: the cutoff scales the last hidden layer
    # instead of the output (rounding level)
    rel = (1e-12 if name == "att" else 1e-10) if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert np.abs(a[k] - b[k]).max() <= rel * max(1.0, np.abs(b[k]).max()), (k, np.abs(a[k] - b[k]).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cpu(tmp_path, name, precision):
    _lean_matches_original(tmp_path, name, "cpu", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cuda(tmp_path, name, precision):
    import torch
    import turbomace._core as core
    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    _lean_matches_original(tmp_path, name, "cuda", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("jit", ["1", "0"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cuda(tmp_path, precision, jit):
    """The Att conv's receiver pass writes dE/dR instead of adding into a zeroed buffer (TM_ATT_OVW=0 zeroes and
    adds): bit-identical, on the NVRTC and the generic kernels."""
    import torch
    import turbomace._core as core
    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    a = _run(tmp_path, "att_mixed", "cuda", precision, True, {"TM_ATT_OVW": "1", "TM_JIT": jit, "TM_GRAPH": "0"})
    b = _run(tmp_path, "att_mixed", "cuda", precision, True, {"TM_ATT_OVW": "0", "TM_JIT": jit, "TM_GRAPH": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k


_THREAD_SCRIPT = r"""
import sys, numpy as np
from ase.build import bulk
from turbomace import Graph, load
from turbomace.neighbors import build_graph
cell = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms of H, C, O, rattled
cell.set_atomic_numbers(np.random.default_rng(5).choice((1, 6, 8), size=len(cell)))
cell.rattle(0.08, seed=5)
out = {}
for name, path in CASES:
    tm = load(path, device="cpu", precision=sys.argv[2])
    g, _, _ = build_graph([cell], tm.r_max, tm.species_of)
    keep = np.ones(len(g.sender), bool)
    keep[::7] = False  # an asymmetric list: the separate sender pass of the conv
    thin = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                 receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
    for tag, gg in (("sym", g), ("thin", thin)):
        for k, v in tm.compute_graph(gg, node_energy=True, forces=True, virial=True).items():
            out[f"{name}/{tag}/{k}"] = v
np.savez(sys.argv[1], **out)
"""


@pytest.fixture(scope="module")
def att_programs(tmp_path_factory):
    """att and att_mixed exported once (first layer as an element-pair radial, second as edge_mlp) and with
    TM_ATT_PAIR=0 (edge_mlp in both layers)."""
    import os

    directory = tmp_path_factory.mktemp("att-programs")
    cases = []
    old = os.environ.get("TM_ATT_PAIR")
    try:
        for name in ATT:
            for pair in ("1", "0"):
                os.environ["TM_ATT_PAIR"] = pair
                path = directory / f"{name}_pair{pair}.tmace"
                export_model(make_model(**VARIANTS[name])).save(str(path))
                cases.append((f"{name}_pair{pair}", str(path)))
    finally:
        if old is None:
            os.environ.pop("TM_ATT_PAIR", None)
        else:
            os.environ["TM_ATT_PAIR"] = old
    return cases


def _run_threads(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items()))
    out = tmp_path / f"threads_{precision}_{tag}.npz"
    env = python_env(env_extra, remove=("TM_PROFILE", "TM_ATT_GEMM", "TM_ATT_MLP", "TM_ISA", "TM_LIN_KERNEL",
                                        "OMP_NUM_THREADS"))
    run_python(_THREAD_SCRIPT.replace("CASES", repr(cases)), out, precision, env=env, timeout=1800)
    return dict(np.load(out))


def _same_bits(runs, ref, keys):
    for key in keys:
        assert runs[key].keys() == runs[ref].keys()
        for k in runs[ref]:
            assert runs[key][k].tobytes() == runs[ref][k].tobytes(), (key, k)


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_results_do_not_depend_on_thread_count(tmp_path, att_programs, precision, isa):
    """The edge MLP's GEMMs (TM_ATT_GEMM) give every row the same arithmetic at any thread count: the packed linear
    kernel (default in v3/v4) or OpenBLAS in calls whose rows depend on the row count only (default in base).
    Energy, forces, virial and node energies of a 216-atom cell at 1, 4 and 16 threads are the same bits (fresh
    processes; each ISA module, an unsupported one falls back to base; the lean and the original MLP path; both
    modes; the linear layers on their default path). Before, the rows were cut into one OpenBLAS chunk per thread and
    the fp64 forces and virial differed in the last bits. TM_ATT_GEMM=0 (that split) agrees to rounding."""
    runs = {}
    base_env = {"TM_ISA": isa}
    for lean in ("1", "0"):
        for t in ("1", "4", "16"):
            runs[lean, t] = _run_threads(tmp_path, att_programs, precision,
                                         dict(base_env, TM_ATT_MLP=lean, OMP_NUM_THREADS=t))
        _same_bits(runs, (lean, "1"), [(lean, "4"), (lean, "16")])
    other = "blas" if isa in ("auto", "v3") else "kernel"
    for t in ("1", "16"):
        runs[other, t] = _run_threads(tmp_path, att_programs, precision,
                                      dict(base_env, TM_ATT_GEMM=other, OMP_NUM_THREADS=t))
    _same_bits(runs, (other, "1"), [(other, "16")])
    old = _run_threads(tmp_path, att_programs, precision, dict(base_env, TM_ATT_GEMM="0", OMP_NUM_THREADS="4"))
    rel = 1e-12 if precision == "fp64" else 1e-5
    # the kernel in the baseline module has no FMA and rounds every product on its own (why it is not the default
    # there, as for TM_LIN_KERNEL): only its thread-count independence is checked above
    for new in [runs["1", "4"]] + ([runs[other, "1"]] if other == "blas" else []):
        assert old.keys() == new.keys()
        for k in new:
            scale = max(1.0, float(np.abs(new[k]).max()))
            assert np.abs(old[k] - new[k]).max() <= rel * scale, (k, float(np.abs(old[k] - new[k]).max()))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cpu(tmp_path, precision):
    """CPU: the Att conv's receiver pass stores dE/dR into an unzeroed gradient (TM_ATT_OVW=0: zero and add),
    bit-identical."""
    a = _run(tmp_path, "att_mixed", "cpu", precision, True, {"TM_ATT_OVW": "1"})
    b = _run(tmp_path, "att_mixed", "cpu", precision, True, {"TM_ATT_OVW": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_conv_weights_in_place_cpu(tmp_path, name, precision):
    """CPU: the Att conv reads the edge MLP's weights in place (#291; TM_CONV_INPLACE=0 copies each edge's row and
    zero-fills an unused d/dr row), bit-identical."""
    a = _run(tmp_path, name, "cpu", precision, True, {"TM_CONV_INPLACE": "1"})
    b = _run(tmp_path, name, "cpu", precision, True, {"TM_CONV_INPLACE": "0"})
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]), k
