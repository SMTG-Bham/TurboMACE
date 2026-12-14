"""Attention blocks (RealAgnosticAttResidualInteractionBlock att): the first layer's radial MLP exported as an
element-pair radial (TM_ATT_PAIR=0 keeps the per-edge edge_mlp op) and the lean edge MLP (TM_ATT_MLP=0 keeps the
original path). Parity of the default export with mace-torch is tests/qualification/test_q1_parity.py."""

from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from support.devices import skip_unless_cuda
from support.isa_helpers import default_module, isa_params
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

ATT = ["att", "att_mixed"]


def _export(name, pair, monkeypatch):
    monkeypatch.setenv("TM_ATT_PAIR", "1" if pair else "0")
    return export_model(make_model(**VARIANTS[name]))


def test_att_first_layer_is_pair_radial(monkeypatch):
    """The first attention layer reads only the species embedding: its weights become columns of the shared
    radial op with element-pair inputs, the second keeps edge_mlp; the exact engine matches the edge_mlp export."""
    prog = _export("att", True, monkeypatch)
    prog_old = _export("att", False, monkeypatch)
    kinds = [op.op for op in prog.ops]
    kinds_old = [op.op for op in prog_old.ops]
    assert kinds.count("edge_mlp") == 1 and kinds_old.count("edge_mlp") == 2
    assert "radial" in kinds and "radial" not in kinds_old
    a, b = load(prog, radial="exact"), load(prog_old, radial="exact")
    g, _, _ = build_graph(sample_structures(), a.r_max, a.species_of)
    a, b = a.compute_graph(g), b.compute_graph(g)
    for k in ("energy", "forces", "dE_dstrain"):
        assert np.abs(a[k] - b[k]).max() < 1e-10 * max(1.0, np.abs(b[k]).max()), k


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
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
out = {{}}
for name in {names!r}:
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device={device!r}, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        r = tm.compute_graph(g)
        for k in ("energy", "forces", "dE_dstrain"):
            out[f"{{name}}/{{precision}}/{{k}}"] = r[k]
np.savez({out!r}, **out)
"""
_RUNS = {}


def _run(tmp_path, device, env_extra):
    """Both attention variants in both precisions, one fresh process per setting (shared by the tests below)."""
    key = (device, tuple(sorted(env_extra.items())))
    if key not in _RUNS:
        tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
        out = tmp_path / f"{device}_{tag}.npz"
        env = python_env(dict(env_extra, TM_ATT_PAIR="0"),  # both edge_mlp layers, so both paths run twice
                         remove=("TM_PROFILE", "TM_ATT_MLP", "TM_ATT_OVW", "TM_CONV_INPLACE"))
        tests = str(Path(__file__).resolve().parents[1])
        run_python(_SCRIPT.format(tests=tests, names=ATT, device=device, out=str(out)), env=env)
        _RUNS[key] = dict(np.load(out))
    return _RUNS[key]


def _lean_matches_original(tmp_path, name, device, precision):
    a = _run(tmp_path, device, {})
    b = _run(tmp_path, device, {"TM_ATT_MLP": "0"})
    # apply_cutoff=True: the same operations in the same order; mixed: the cutoff scales the last hidden layer
    # instead of the output (rounding level)
    rel = (1e-12 if name == "att" else 1e-10) if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "dE_dstrain"):
        key = f"{name}/{precision}/{k}"
        assert np.abs(a[key] - b[key]).max() <= rel * max(1.0, np.abs(b[key]).max()), (k, np.abs(a[key] - b[key]).max())


def _same_bits(a, b, precision):
    for k in ("energy", "forces", "dE_dstrain"):
        key = f"att_mixed/{precision}/{k}"
        assert np.array_equal(a[key], b[key]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cpu(tmp_path, name, precision):
    _lean_matches_original(tmp_path, name, "cpu", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ATT)
def test_att_lean_mlp_matches_original_cuda(tmp_path, name, precision):
    skip_unless_cuda()
    _lean_matches_original(tmp_path, name, "cuda", precision)


@pytest.mark.cuda
@pytest.mark.parametrize("jit", ["1", "0"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cuda(tmp_path, precision, jit):
    """The Att conv's receiver pass writes dE/dR instead of adding into a zeroed buffer (TM_ATT_OVW=0 zeroes and
    adds): bit-identical, on the NVRTC and the generic kernels."""
    skip_unless_cuda()
    a = _run(tmp_path, "cuda", {"TM_JIT": jit, "TM_GRAPH": "0"})
    b = _run(tmp_path, "cuda", {"TM_ATT_OVW": "0", "TM_JIT": jit, "TM_GRAPH": "0"})
    _same_bits(a, b, precision)


_ALIAS_SCRIPT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
prog = export_model(make_model(**VARIANTS["att_mixed"]))
tm = load(prog, device="cuda", precision={precision!r})
g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
out = {{}}
for i in range(2):  # the second call reuses the buffers (and may replay a captured graph)
    r = tm.compute_graph(g)
    for k in ("energy", "forces", "dE_dstrain"):
        out[f"{{i}}/{{k}}"] = r[k]
m = tm.engine.memory_report()
out["aliased"] = np.array(m.get("edge_values_aliased", 0))
out["edge_values"] = np.array(m["edge_values"])
np.savez({out!r}, **out)
"""


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_shares_the_weights_buffer_cuda(tmp_path, precision):
    """TM_ATT_ALIAS=1 (opt-in): the Att conv's dE/dR is written over R itself (the receiver pass reads each weight
    before it writes its gradient, the per-edge dE/dH sender sums never read R), so the edge MLP's two [E, K]
    layers share one buffer each: the same bits as separate buffers (TM_ATT_ALIAS=0) and as the zeroed, added
    gradient (TM_ATT_OVW=0, which also turns the alias off), with and without graph replay; off by default."""
    skip_unless_cuda()
    tests = str(Path(__file__).resolve().parents[1])
    runs = {}
    for tag, extra in (("alias", {"TM_ATT_ALIAS": "1"}), ("noalias", {}), ("noovw", {"TM_ATT_ALIAS": "1", "TM_ATT_OVW": "0"}),
                       ("nograph", {"TM_ATT_ALIAS": "1", "TM_GRAPH": "0"})):
        out = tmp_path / f"alias_{precision}_{tag}.npz"
        env = python_env(dict(extra, TM_ATT_PAIR="0"),
                         remove=("TM_PROFILE", "TM_ATT_MLP", "TM_ATT_OVW", "TM_ATT_ALIAS", "TM_CONV_GHBUF", "TM_GRAPH"))
        run_python(_ALIAS_SCRIPT.format(tests=tests, precision=precision, out=str(out)), env=env)
        runs[tag] = dict(np.load(out))
    assert int(runs["alias"]["aliased"]) > 0 and int(runs["nograph"]["aliased"]) > 0
    assert int(runs["noalias"]["aliased"]) == 0 and int(runs["noovw"]["aliased"]) == 0
    # (buffers keep their grown capacity, so the saving is at least the aliased gradients' sizes)
    saved = int(runs["noalias"]["edge_values"]) - int(runs["alias"]["edge_values"])
    assert saved >= int(runs["alias"]["aliased"]), (saved, int(runs["alias"]["aliased"]))
    for tag in ("noalias", "noovw", "nograph"):
        for i in ("0", "1"):
            for k in ("energy", "forces", "dE_dstrain"):
                assert np.array_equal(runs["alias"][f"{i}/{k}"], runs[tag][f"{i}/{k}"]), (tag, i, k)


_THREAD_SCRIPT = r"""
import sys, numpy as np
from ase.build import bulk
from turbomace import Graph, load
from turbomace.neighbors import build_graph
cell = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)  # 216 atoms of H, C, O, rattled
cell.set_atomic_numbers(np.random.default_rng(5).choice((1, 6, 8), size=len(cell)))
cell.rattle(0.08, seed=5)
out = {}
for precision in ("fp64", "fp32"):
    for name, path in CASES:
        tm = load(path, device="cpu", precision=precision)
        g, _, _ = build_graph([cell], tm.r_max, tm.species_of)
        keep = np.ones(len(g.sender), bool)
        keep[::7] = False  # an asymmetric list: the separate sender pass of the conv
        thin = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                     receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
        for tag, gg in (("sym", g), ("thin", thin)):
            for k, v in tm.compute_graph(gg, node_energy=True, forces=True, virial=True).items():
                out[f"{precision}/{name}/{tag}/{k}"] = v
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


_THREAD_RUNS = {}


def _run_threads(tmp_path, cases, env_extra):
    """Every case at both precisions in one fresh process with ``env_extra``; made once per worker process (the
    thread-count and fused-MLP tests share their all-default runs)."""
    key = (tuple(cases), tuple(sorted(env_extra.items())))
    if key not in _THREAD_RUNS:
        out = tmp_path / f"threads_{len(_THREAD_RUNS)}.npz"
        env = python_env(env_extra, remove=("TM_PROFILE", "TM_ATT_GEMM", "TM_ATT_MLP", "TM_ATT_FUSE", "TM_ACT_SIMD",
                                            "TM_LIN_PREFETCH", "TM_ISA", "TM_LIN_KERNEL", "OMP_NUM_THREADS"))
        run_python(_THREAD_SCRIPT.replace("CASES", repr(cases)), out, env=env, timeout=1800)
        _THREAD_RUNS[key] = dict(np.load(out))
    return _THREAD_RUNS[key]


def _on(name, value):
    """A default-on switch's environment: unset for "1" (the same process as the default), else its value."""
    return {} if value == "1" else {name: value}


def _same_runs(runs, ref, keys):
    for key in keys:
        assert runs[key].keys() == runs[ref].keys()
        for k in runs[ref]:
            assert runs[key][k].tobytes() == runs[ref][k].tobytes(), (key, k)


@pytest.mark.parametrize("isa", isa_params())
def test_att_results_do_not_depend_on_thread_count(tmp_path, att_programs, isa):
    """The edge MLP's GEMMs (TM_ATT_GEMM) give every row the same arithmetic at any thread count: the packed linear
    kernel (default in v3/v4) or OpenBLAS in calls whose rows depend on the row count only (default in base).
    Energy, forces, virial and node energies of a 216-atom cell at 1, 4 and 16 threads are the same bits (fresh
    processes; each ISA module this machine loads; the lean and the original MLP path; both
    modes; the linear layers on their default path; fp64 and fp32 in one process). Before, the rows were cut into one OpenBLAS chunk per thread and
    the fp64 forces and virial differed in the last bits. TM_ATT_GEMM=0 (that split) agrees to rounding."""
    runs = {}
    base_env = {"TM_ISA": isa}
    for lean in ("1", "0"):
        for t in ("1", "4", "16"):
            runs[lean, t] = _run_threads(tmp_path, att_programs,
                                         dict(base_env, **_on("TM_ATT_MLP", lean), OMP_NUM_THREADS=t))
        _same_runs(runs, (lean, "1"), [(lean, "4"), (lean, "16")])
    other = "kernel" if isa == "base" else "blas"
    for t in ("1", "16"):
        runs[other, t] = _run_threads(tmp_path, att_programs, dict(base_env, TM_ATT_GEMM=other, OMP_NUM_THREADS=t))
    _same_runs(runs, (other, "1"), [(other, "16")])
    old = _run_threads(tmp_path, att_programs, dict(base_env, TM_ATT_GEMM="0", OMP_NUM_THREADS="4"))
    # the kernel in the baseline module has no FMA and rounds every product on its own (why it is not the default
    # there, as for TM_LIN_KERNEL): only its thread-count independence is checked above
    for new in [runs["1", "4"]] + ([runs[other, "1"]] if other == "blas" else []):
        assert old.keys() == new.keys()
        for k in new:
            # The legacy split GEMM differed by 4.16e-5 of the peak force on a Linux FP32 runner.
            rel = 1e-12
            if k.startswith("fp32/"):
                rel = 5e-5 if k.endswith("/forces") else 3e-5
            scale = max(1.0, float(np.abs(new[k]).max()))
            assert np.abs(old[k] - new[k]).max() <= rel * scale, (k, float(np.abs(old[k] - new[k]).max()))


@pytest.mark.parametrize("isa", isa_params())
def test_att_fused_mlp_same_bits_cpu(tmp_path, att_programs, isa):
    """TM_ATT_FUSE: the lean edge MLP runs its elementwise passes as epilogues of the GEMM row blocks and
    stores c act'(z) in the forward instead of evaluating the activation again in the backward. Energy, forces,
    virial and node energies are the same bits as the separate passes (TM_ATT_FUSE=0) at 1 and 16 threads, in each
    ISA module (the baseline module multiplies through OpenBLAS: epilogue as a pass after the product), for att
    (derivative stored for every hidden layer) and att_mixed (last hidden layer keeps z for the cutoff term), and,
    in the default module, with the scalar activations (TM_ACT_SIMD=0) as well. These models' layers stay below the
    packed kernel's wide blocks: test_att_wide_mlp_same_bits_cpu covers those. The fused runs are the thread-count
    test's default runs."""
    runs = {}
    for fuse in ("1", "0"):
        for t in ("1", "16"):
            runs[fuse, t] = _run_threads(tmp_path, att_programs,
                                         dict(TM_ISA=isa, **_on("TM_ATT_FUSE", fuse), OMP_NUM_THREADS=t))
    _same_runs(runs, ("0", "1"), [("1", "1"), ("1", "16"), ("0", "16")])
    if isa == default_module():
        for fuse in ("1", "0"):
            runs["scalar", fuse] = _run_threads(tmp_path, att_programs,
                                                dict(TM_ISA=isa, TM_ACT_SIMD="0", **_on("TM_ATT_FUSE", fuse),
                                                     OMP_NUM_THREADS="4"))
        _same_runs(runs, ("scalar", "0"), [("scalar", "1")])


@pytest.fixture(scope="module")
def att_wide_program(tmp_path_factory):
    """A 128-channel attention model (128x0e+128x1o, the att128 timing model's width): its edge MLP's output layer
    has 1280 columns, so its packed weights (and their transpose) exceed the 1 MiB of the packed kernel's wide
    blocks in fp64 and fp32 (96-row blocks, write prefetch); first layer on the pair radial, second on edge_mlp."""
    path = tmp_path_factory.mktemp("att-wide") / "att_wide.tmace"
    export_model(make_model(**VARIANTS["att"], hidden="128x0e+128x1o")).save(str(path))
    return [("att_wide", str(path))]


def test_att_wide_mlp_same_bits_cpu(tmp_path, att_wide_program):
    """At the width where the packed kernel takes 96-row blocks and prefetches its output lines: the fused
    edge MLP (TM_ATT_FUSE) and the write prefetch (TM_LIN_PREFETCH=0: none) give the same bits as the separate
    passes, at 1 and 16 threads, fp64 and fp32 (in one process)."""
    runs = {}
    for tag, extra in (("sep", {"TM_ATT_FUSE": "0", "TM_LIN_PREFETCH": "0"}), ("fused", {}),
                       ("nopf", {"TM_LIN_PREFETCH": "0"}), ("sep_pf", {"TM_ATT_FUSE": "0"})):
        for t in ("1", "16"):
            runs[tag, t] = _run_threads(tmp_path, att_wide_program, dict(extra, OMP_NUM_THREADS=t))
    _same_runs(runs, ("sep", "1"), [k for k in runs if k != ("sep", "1")])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weight_gradient_overwrite_cpu(tmp_path, precision):
    """CPU: the Att conv's receiver pass stores dE/dR into an unzeroed gradient (TM_ATT_OVW=0: zero and add),
    bit-identical."""
    _same_bits(_run(tmp_path, "cpu", {}), _run(tmp_path, "cpu", {"TM_ATT_OVW": "0"}), precision)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_att_conv_weights_in_place_cpu(tmp_path, precision):
    """CPU: the Att conv reads the edge MLP's weights in place (TM_CONV_INPLACE=0 copies each edge's row and
    zero-fills an unused d/dr row), bit-identical."""
    a, b = _run(tmp_path, "cpu", {}), _run(tmp_path, "cpu", {"TM_CONV_INPLACE": "0"})
    for key in a:
        if f"/{precision}/" in key:
            assert np.array_equal(a[key], b[key]), key
