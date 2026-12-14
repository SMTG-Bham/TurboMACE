"""Fused conv sender pass (residual kernels).

With a symmetric neighbour list (every edge s->n has the reverse edge n->s with the negated vector) and radial
weights that do not depend on the edge direction, the conv receiver pass also forms dE/dH through the reverse
edges and the separate sender pass is skipped (TM_CONV_FUSE=0 disables it). It changes only the summation
order: results must agree with the reference switch to rounding. On an asymmetric graph (one edge removed, a
domain halo) every edge that has a reverse edge stays fused and a residual sender pass takes the others;
with TM_CONV_FUSE_PART=0 such a graph falls back to the separate sender pass as a whole, as before.
"""


import os
import shutil
import subprocess

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.process_helpers import ROOT, python_env, run_python

from support.model_cases import VARIANTS

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load, Graph
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

device, precision = sys.argv[2], sys.argv[3]
out = {}
for name in NAMES:
    kw = dict(VARIANTS[name])
    program = export_model(make_model(**kw))
    tm = load(program, device=device, precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}/sym/{k}"] = v
    if name in DROP:  # remove one edge (fresh engine): the list is no longer symmetric
        keep = np.ones(len(g.sender), bool)
        keep[len(keep) // 3] = False
        drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                     receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
        tm = load(program, device=device, precision=precision)
        for k, v in tm.compute_graph(drop, node_energy=True).items():
            out[f"{name}/drop/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, names, device, precision, env_extra, drop=()):
    script = SCRIPT.replace("NAMES", repr(names)).replace("DROP", repr(tuple(drop)))
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{device}_{precision}_{tag}_{len(drop)}.npz"
    env = python_env()
    env.update(env_extra)
    run_python(script, path, device, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def _close(a, b, precision):
    assert a.keys() == b.keys()
    rtol = 1e-11 if precision == "fp64" else 2e-5
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


NAMES = ["residual", "plain_first", "agnostic", "three_layers", "agnesi_zbl", "density"]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_fused_sender_matches(tmp_path, precision):
    """The fused sender pass agrees with TM_CONV_FUSE=0 to rounding, on symmetric lists and with one edge removed
    (the partial fusion; its fallback with TM_CONV_FUSE_PART=0 is test_cpu_conv_partial_fusion)."""
    ref = _run(tmp_path, NAMES, "cpu", precision, {"TM_CONV_FUSE": "0"}, drop=["residual"])
    _close(_run(tmp_path, NAMES, "cpu", precision, {}, drop=["residual"]), ref, precision)


SIMD_NAMES = ["residual", "hidden_l2", "three_layers", "density"]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_simd_matches_previous_kernels(tmp_path, precision):
    """TM_CONV_SIMD (default on): explicit-SIMD sender groups of 1-8 pairs and one horizontal sum per receiver
    pair, against the previous kernels (TM_CONV_SIMD=0); the sum order differs, so results agree to rounding.
    The ISA module of the process, four threads, the fused sender pass and an asymmetric list (separate sender
    pass)."""
    env = {"OMP_NUM_THREADS": "4"}
    ref = _run(tmp_path, SIMD_NAMES, "cpu", precision, dict(env, TM_CONV_SIMD="0"), drop=["residual"])
    _close(_run(tmp_path, SIMD_NAMES, "cpu", precision, env, drop=["residual"]), ref, precision)


RECV_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
for name, program, load_kw in CASES:
    tm = load(program, device="cpu", precision=precision, **load_kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g, node_energy=True, forces=True, virial=True).items():
        out[f"{name}/sym/{k}"] = v
    if name in DROP:  # remove one edge (fresh engine): the list is no longer symmetric
        keep = np.ones(len(g.sender), bool)
        keep[len(keep) // 3] = False
        drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                     receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
        tm = load(program, device="cpu", precision=precision, **load_kw)
        for k, v in tm.compute_graph(drop, node_energy=True, forces=True, virial=True).items():
            out[f"{name}/drop/{k}"] = v
np.savez(sys.argv[1], **out)
'''

# (name, make_model arguments, load arguments). Channel counts: 16 and 8 (whole vectors in both precisions),
# 12 (fp32: one vector and a scalar tail; fp64: an odd number of vectors), 5 (fp32: scalar tail only; fp64: one
# vector and a tail). "att": materialised weights (the gradient is stored per edge); radial="exact": the radial
# network instead of the spline tables; max_ell=4: a hub with 9 partners, split in two.
RECV_CASES = [
    ("residual", {}, {}),
    ("hidden_l2", dict(hidden="8x0e+8x1o+8x2e", max_ell=2), {}),
    ("att", dict(VARIANTS["att"]), {}),
    ("c12", dict(hidden="12x0e+12x1o"), {}),
    ("c5_l2", dict(hidden="5x0e+5x1o+5x2e", max_ell=2, correlation=2), {}),
    ("lmax4", dict(hidden="8x0e+8x1o", max_ell=4, correlation=2), {}),
    ("exact", {}, dict(radial="exact")),
]
RECV_DROP = ("residual", "c12", "att")


@pytest.fixture(scope="module")
def recv_programs(tmp_path_factory):
    """Export each model once for the whole module; every run below still gets a fresh process and engine."""
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("recv-programs")
    cases = []
    for name, model_kw, load_kw in RECV_CASES:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


_RECV_RUNS = {}


def _run_recv(tmp_path, cases, precision, env_extra):
    """One fresh process per setting; the same setting is run once per module (the recv and fwd tests share their
    default runs)."""
    key = (precision, tuple(sorted(env_extra.items())))
    if key not in _RECV_RUNS:
        tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
        path = tmp_path / f"recv_{precision}_{tag}.npz"
        env = python_env()
        env.update(env_extra)
        run_python(RECV_SCRIPT.replace("CASES", repr(cases)).replace("DROP", repr(RECV_DROP)), path, precision,
                   cwd=ROOT, env=env, timeout=1800)
        _RECV_RUNS[key] = dict(np.load(path))
    return _RECV_RUNS[key]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_recv_blocks_match_group_kernels(tmp_path, recv_programs, precision):
    """TM_CONV_RECV (default on): the instruction-level receiver kernel (blocks of hubs, dE/dweights in a
    register, no zero fill per edge) against one recv_group call per output component (TM_CONV_RECV=0). The
    pairs are grouped and summed in another order, so results agree to rounding, not bit for bit. The ISA module
    of the process, one and four threads, the fused sender pass and an asymmetric list (separate sender pass);
    channel counts with and without a scalar tail, materialised weights and the exact radial path."""
    by_threads = {}
    for threads in ("1", "4"):
        env = {"OMP_NUM_THREADS": threads}
        ref = _run_recv(tmp_path, recv_programs, precision, dict(env, TM_CONV_RECV="0"))
        got = _run_recv(tmp_path, recv_programs, precision, env)
        _close(got, ref, precision)
        by_threads[threads] = got
    for k in by_threads["1"]:  # the new kernel does not depend on the thread count
        if "/sym/" in k:
            assert np.array_equal(by_threads["1"][k], by_threads["4"][k]), k


REVT_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
for name, program, load_kw in CASES:
    tm = load(program, device="cpu", precision=precision, **load_kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    keep = np.ones(len(g.sender), bool)
    keep[len(keep) // 3] = False
    drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                 receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
    moved = Graph(positions=g.positions + 0.01 * np.sin(np.arange(g.positions.size)).reshape(g.positions.shape),
                  species=g.species, system=g.system, sender=g.sender, receiver=g.receiver, shifts=g.shifts,
                  n_systems=g.n_systems)
    # one engine, three calls: symmetric list, asymmetric list (separate sender pass), symmetric with moved atoms
    for tag, gg in (("sym", g), ("drop", drop), ("moved", moved)):
        for k, v in tm.compute_graph(gg, node_energy=True, forces=True, virial=True).items():
            out[f"{name}/{tag}/{k}"] = v
np.savez(sys.argv[1], **out)
'''

# lmax4: odd and even l up to 4; three_layers: three conv ops share one reverse map; att: materialised weights
# (no fused pass); exact: the radial network
REVT_CASES = RECV_CASES + [("three_layers", dict(VARIANTS["three_layers"]), {})]


@pytest.fixture(scope="module")
def revt_programs(tmp_path_factory):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("revt-programs")
    cases = []
    for name, model_kw, load_kw in REVT_CASES:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


def _run_revt(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"revt_{precision}_{tag}.npz"
    env = python_env()
    for k in ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART"):
        env.pop(k, None)
    env.update(env_extra)
    run_python(REVT_SCRIPT.replace("CASES", repr(cases)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_reverse_t_parity_bit_identical(tmp_path, revt_programs, precision):
    """TM_CONV_REVT (default on): the fused sender pass forms the reverse edge's T from the edge's T by the
    parity of the harmonic's l (Y(-v) = (-1)^l Y(v) exactly for the engine's Y) and the conv ops share one
    reverse-edge map, verified once per call. Byte-identical outputs to the previous path (TM_CONV_REVT=0):
    the ISA module of the process, both precisions, four threads, one engine over a symmetric list (periodic
    self-images included), an asymmetric one and moved atoms."""
    env = {"OMP_NUM_THREADS": "4"}
    ref = _run_revt(tmp_path, revt_programs, precision, dict(env, TM_CONV_REVT="0"))
    got = _run_revt(tmp_path, revt_programs, precision, env)
    assert ref.keys() == got.keys()
    for k in ref:  # byte for byte (the sign of a zero too)
        assert got[k].dtype == ref[k].dtype and got[k].tobytes() == ref[k].tobytes(), \
            (k, float(np.abs(got[k] - ref[k]).max()))
    # the fused pass ran on the symmetric lists (it changes the summation order)
    unfused = _run_revt(tmp_path, revt_programs, precision, dict(env, TM_CONV_FUSE="0"))
    assert any(not np.array_equal(got[k], unfused[k]) for k in got if "/sym/forces" in k)


PART_SCRIPT = r'''
import sys
import numpy as np
from support.halo_helpers import _cell, _graphs
from turbomace import load

precision = sys.argv[2]
out = {}


def run(eng, g, pos, version, tag):
    N = g["N"]
    energy, forces, virial, node_e = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)
    eng.compute(pos, g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                version, True, True, energy, forces, virial, node_e)
    for k, v in (("energy", energy), ("forces", forces), ("virial", virial), ("node_energy", node_e)):
        out[f"{tag}/{k}"] = v


def exchange(reverse, cols, send, recv):  # every ghost is an image of an own row: a copy
    recv[:] = send


for name, program, load_kw in CASES:
    tm = load(program, device="cpu", precision=precision, **load_kw)
    eng = tm.engine
    periodic, dom = _graphs(_cell(), tm.r_max, tm.species_of)
    n = dom["n_own"]
    shake = 0.01 * np.sin(np.arange(3 * n)).reshape(n, 3)
    # one engine, six calls. A domain halo (ghost senders have no reverse edge), the same list with moved atoms
    # (the kept map is verified), the periodic list (every edge paired), that list without every seventh edge and
    # with one edge twice (unpaired edges whose senders do receive edges), and the thinned list with moved atoms.
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 0, exchange)
    run(eng, dom, dom["pos"], 1, f"{name}/halo")
    moved = dom["pos"].copy()
    moved[:n] += shake
    moved[n:] += shake[dom["owner"]]
    run(eng, dom, moved, 1, f"{name}/halo_moved")
    eng.clear_halo()
    run(eng, periodic, periodic["pos"], 2, f"{name}/sym")
    keep = np.ones(len(periodic["sender"]), bool)
    keep[::7] = False
    twice = np.concatenate([np.flatnonzero(keep), [int(np.flatnonzero(keep)[5])]])
    thin = dict(periodic, sender=periodic["sender"][twice], receiver=periodic["receiver"][twice],
                shifts=periodic["shifts"][twice])
    run(eng, thin, periodic["pos"], 3, f"{name}/thin")
    run(eng, thin, periodic["pos"] + shake, 3, f"{name}/thin_moved")
    run(eng, periodic, periodic["pos"] + shake, 4, f"{name}/sym_moved")
    # a new engine that sees only the two moved calls (its maps come from a new scan, not from a kept one)
    eng = load(program, device="cpu", precision=precision, **load_kw).engine
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 0, exchange)
    run(eng, dom, moved, 1, f"{name}/fresh_halo_moved")
    eng.clear_halo()
    run(eng, thin, periodic["pos"] + shake, 3, f"{name}/fresh_thin_moved")
np.savez(sys.argv[1], **out)
'''

# residual, hidden_l2, lmax4, three_layers (two exchanged values), exact (the radial network), agnesi_zbl: fused.
# att (materialised weights) and nonlinear (weights that depend on the direction): never fused.
PART_FUSED = ("residual", "hidden_l2", "lmax4", "three_layers", "exact", "agnesi_zbl")
PART_CASES = [c for c in RECV_CASES if c[0] in ("residual", "hidden_l2", "lmax4", "att", "exact")] + [
    (name, dict(VARIANTS[name]), {}) for name in ("three_layers", "agnesi_zbl", "nonlinear")]


@pytest.fixture(scope="module")
def part_programs(tmp_path_factory):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("part-programs")
    cases = []
    for name, model_kw, load_kw in PART_CASES:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


def _run_part(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"part_{precision}_{tag}.npz"
    env = python_env()
    for k in ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART", "TM_CONV_ONEPASS", "TM_SKIP_GHOSTS", "TM_OVERWRITE"):
        env.pop(k, None)
    env.update(env_extra)
    run_python(PART_SCRIPT.replace("CASES", repr(cases)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_partial_fusion(tmp_path, part_programs, precision, isa):
    """Partial fusion (TM_CONV_FUSE_PART, default on): on a list with edges that have no reverse edge (a
    domain halo: the edges sent by ghost rows; a thinned list; a duplicated edge) the receiver pass fuses every
    paired edge and a residual sender pass takes the others.
    - Against the two passes (TM_CONV_FUSE=0) it changes the order of the dE/dH sums, so results agree to
      rounding; they do differ, which shows that the fused pass ran.
    - With TM_CONV_FUSE_PART=0 such a list falls back to the two passes as before: byte-identical to
      TM_CONV_FUSE=0. On a symmetric list both settings run the same fused pass: byte-identical.
    - Materialised weights (attention) and radial weights that depend on the direction (the NonLinear block)
      keep the two passes: byte-identical to TM_CONV_FUSE=0.
    - Results do not depend on the thread count (1, 4 and 16), nor on the calls an engine has seen before: a
      reverse-edge map kept from the previous call gives the bytes of a new engine's scan.
    Each ISA module (an unsupported one falls back to base), both precisions, one engine over six calls."""
    env = {"TM_ISA": isa}
    two_pass = _run_part(tmp_path, part_programs, precision, dict(env, OMP_NUM_THREADS="4", TM_CONV_FUSE="0"))
    whole = _run_part(tmp_path, part_programs, precision, dict(env, OMP_NUM_THREADS="4", TM_CONV_FUSE_PART="0"))
    got = {t: _run_part(tmp_path, part_programs, precision, dict(env, OMP_NUM_THREADS=t)) for t in ("1", "4", "16")}
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    for t in ("1", "16"):
        assert got[t].keys() == got["4"].keys()
        for k in got[t]:
            # not "att": main's attention path already depends on the thread count in the last bits (c6f5b6b,
            # fp64, relative 1e-17 to 1e-16 on forces and virial), with or without this change
            assert k.startswith("att/") or same(got[t][k], got["4"][k]), (t, k)
    part = got["4"]
    _close(part, two_pass, precision)
    assert whole.keys() == part.keys()
    for k in whole:
        graph = k.split("/")[1]
        if graph in ("sym", "sym_moved"):  # every edge paired: the fused pass of before
            assert same(whole[k], part[k]), k
        else:  # the old rule: one unpaired edge sends the whole graph to the separate sender pass
            assert same(whole[k], two_pass[k]), k
    for name in PART_FUSED:  # the partial fusion ran on every asymmetric list
        for graph in ("halo", "halo_moved", "thin", "thin_moved"):
            assert not np.array_equal(part[f"{name}/{graph}/forces"], two_pass[f"{name}/{graph}/forces"]), (name, graph)
    for name in ("att", "nonlinear"):  # never fused: the two passes, bit for bit
        for k in part:
            if k.startswith(name + "/"):
                assert same(part[k], two_pass[k]), k
    for name, _, _ in part_programs:  # a map kept from the call before is the map a new engine scans
        for graph in ("halo_moved", "thin_moved"):
            for q in ("energy", "forces", "virial", "node_energy"):
                assert same(part[f"{name}/{graph}/{q}"], part[f"{name}/fresh_{graph}/{q}"]), (name, graph, q)



@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_onepass(tmp_path, part_programs, precision):
    """TM_CONV_ONEPASS (default on): each paired edge's reverse edge is done whole in its sender's task, from one
    sum per hub against its receiver's adjoint, in place of the receiver kernel and the sender term per edge.
    - Against TM_CONV_ONEPASS=0 the sums are factorised differently, so results agree to rounding; they differ on
      every fused list (symmetric, domain halo, thinned), which shows that the one pass ran.
    - Unfused models (materialised weights, direction-dependent radials) are byte-identical to TM_CONV_ONEPASS=0.
    - The bytes do not depend on the thread count (test_cpu_conv_partial_fusion runs the default at 1, 4 and 16).
    The ISA module of the process, four threads, one engine over the six calls of PART_SCRIPT."""
    env = {"OMP_NUM_THREADS": "4"}
    two = _run_part(tmp_path, part_programs, precision, dict(env, TM_CONV_ONEPASS="0"))
    one = _run_part(tmp_path, part_programs, precision, env)
    _close(one, two, precision)
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    for name in PART_FUSED:
        for graph in ("sym", "halo", "thin"):
            assert not np.array_equal(one[f"{name}/{graph}/forces"], two[f"{name}/{graph}/forces"]), (name, graph)
    for name in ("att", "nonlinear"):
        for k in one:
            if k.startswith(name + "/"):
                assert same(one[k], two[k]), k

# The exact radial network (last layer per block of edges) on the lists of PART_SCRIPT, with channel counts
# that are a compile-time constant (16) or not (12), l = 2, and max_ell = 4 (sender groups of more than 8 pairs).
XPART_CASES = [
    ("exact", {}, dict(radial="exact")),
    ("exact_c12", dict(hidden="12x0e+12x1o"), dict(radial="exact")),
    ("exact_l2", dict(hidden="8x0e+8x1o+8x2e", max_ell=2), dict(radial="exact")),
    ("exact_lmax4", dict(hidden="8x0e+8x1o", max_ell=4, correlation=2), dict(radial="exact")),
]
XPART_SWITCHES = ("TM_REX_BLOCK", "TM_REX_KERNEL", "TM_REX_ROWS", "TM_CONV_INPLACE", "TM_CONV_CC", "TM_CONV_SENDN")


@pytest.fixture(scope="module")
def xpart_programs(tmp_path_factory):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("xpart-programs")
    cases = []
    for name, model_kw, load_kw in XPART_CASES:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


def _run_xpart(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"xpart_{precision}_{tag}.npz"
    env = python_env()
    for k in ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART", "TM_SKIP_GHOSTS", "TM_OVERWRITE") + XPART_SWITCHES:
        env.pop(k, None)
    env.update(env_extra)
    run_python(PART_SCRIPT.replace("CASES", repr(cases)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_exact_radial_partial_fusion(tmp_path, xpart_programs, precision, isa):
    """The blocked exact radial weights with the partial fusion on a domain halo, a thinned list with a
    duplicated edge and a symmetric list (the calls of PART_SCRIPT), read in place, at 16 and 12 channels and
    with sender groups of more than 8 pairs.
    - Old against new through the switches: the default against TM_REX_BLOCK=0 with TM_CONV_FUSE_PART=0 (the
      materialised weights and the whole-graph fallback to two passes), and against each switch alone, to rounding.
    - TM_CONV_FUSE_PART=0 runs the two passes of TM_CONV_FUSE=0 on every list with an unpaired edge (byte-identical)
      and the fused pass of the default on symmetric lists (byte-identical); the default differs from the two passes
      on the asymmetric lists (the partial fusion ran). The residual sender pass takes its blocks from the sender's
      whole edge list, so its rows are those of the two-pass sender pass.
    - TM_CONV_INPLACE=0 (rows copied into scratch from the same blocks) is byte-identical.
    - The default gives the same bytes at 1, 4 and 16 threads, and a kept reverse-edge map the bytes of a new scan.
    Each ISA module (the last layer on the packed-weight kernel in v3 and v4, through the BLAS in base)."""
    env = {"TM_ISA": isa, "OMP_NUM_THREADS": "4"}
    run = lambda **kw: _run_xpart(tmp_path, xpart_programs, precision, dict(env, **kw))  # noqa: E731
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    got = run()
    for t in ("1", "16"):
        other = run(OMP_NUM_THREADS=t)
        assert other.keys() == got.keys()
        for k in got:
            # not exact_c12 in the base module: there main (c6f5b6b) already depends on the thread count, with the
            # spline tables too and on the periodic list (its linear layers through OpenBLAS in row chunks per
            # thread; 12 channels only, the 8- and 16-channel models do not)
            if isa == "base" and k.startswith("exact_c12/"):
                continue
            assert same(other[k], got[k]), (t, k)
    old = run(TM_REX_BLOCK="0", TM_CONV_FUSE_PART="0")
    _close(got, old, precision)
    _close(got, run(TM_REX_BLOCK="0"), precision)
    two_pass = run(TM_CONV_FUSE="0")
    _close(got, two_pass, precision)
    whole = run(TM_CONV_FUSE_PART="0")
    assert whole.keys() == got.keys()
    for k in whole:
        graph = k.split("/")[1]
        assert same(whole[k], got[k] if graph in ("sym", "sym_moved") else two_pass[k]), k
    for name, _, _ in xpart_programs:
        for graph in ("halo", "halo_moved", "thin", "thin_moved"):
            assert not np.array_equal(got[f"{name}/{graph}/forces"], two_pass[f"{name}/{graph}/forces"]), (name, graph)
        for graph in ("halo_moved", "thin_moved"):
            for q in ("energy", "forces", "virial", "node_energy"):
                assert same(got[f"{name}/{graph}/{q}"], got[f"{name}/fresh_{graph}/{q}"]), (name, graph, q)
    copied = run(TM_CONV_INPLACE="0")
    for k in got:
        assert same(copied[k], got[k]), k


ISA_FLAGS = {"base": [], "v3": ["-march=x86-64-v3", "-mprefer-vector-width=256"],
             "v4": ["-march=x86-64-v4", "-mprefer-vector-width=256"]}
ISA_CPU = {"base": set(), "v3": {"avx2", "fma", "bmi2"}, "v4": {"avx512f", "avx512bw", "avx512dq", "avx512vl"}}


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_recv_block_kernels_native(tmp_path, precision, isa):
    """Every recv_block shape (1-10 hubs, 1-8 partners, at most 10 pairs; with and without the first-writer
    store) against a long-double reference, for channel counts with whole vectors, an odd vector and a scalar
    tail: the model tests above reach only the shapes of their own instructions. Compiled with the flags of each
    ISA build; a build this CPU or compiler does not support is skipped."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    if isa != "base":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = set(next(line for line in f if line.startswith("flags")).split())
        except (OSError, StopIteration):
            pytest.skip("no x86 CPU flags to check")
        if not ISA_CPU[isa] <= cpu:
            pytest.skip(f"this CPU does not run x86-64-{isa} code")
    exe = tmp_path / "conv_recv_block_test"
    command = [compiler, "-std=c++20", "-O3", "-Wall", *ISA_FLAGS[isa],
               *(["-DTM_CPU_F32"] if precision == "fp32" else []),
               f"-I{ROOT / 'cpp/include'}", f"-I{ROOT / 'cpp/src/cpu'}",
               str(ROOT / "tests/native/conv_recv_block_test.cpp"), "-o", str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if build.returncode != 0 and isa != "base" and "-march" in build.stderr:
        pytest.skip(f"the compiler does not know -march=x86-64-{isa}")
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "25 shapes, 0 failures" in result.stdout, result.stdout


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_fwd_blocks_bit_identical(tmp_path, recv_programs, precision):
    """TM_CONV_FWD (default on): the instruction-level forward kernel (weighted inputs in registers, blocks
    of output or input components) keeps the sums of the previous loops (TM_CONV_FWD=0) term for term, so
    energies, forces and virials are bit-identical. The ISA module of the process, four threads; l = 2 hidden
    features (output components with 4 and 5 pairs), max_ell=4 (a hub with 9 pairs, split), channel counts with a
    scalar tail, materialised weights and the exact radial path."""
    env = {"OMP_NUM_THREADS": "4", "TM_CONV_TILE": "1"}  # the order-keeping kernels (the v3/v4 default is 2)
    ref = _run_recv(tmp_path, recv_programs, precision, dict(env, TM_CONV_FWD="0"))
    got = _run_recv(tmp_path, recv_programs, precision, env)
    assert ref.keys() == got.keys()
    for k in ref:
        assert np.array_equal(got[k], ref[k]), (k, float(np.abs(got[k] - ref[k]).max()))


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_fwd_block_kernels_native(tmp_path, precision, isa):
    """Every fwd_block shape (1-10 hubs, 1-8 partners, at most 10 pairs; the three modes, and two hubs on one
    accumulator row) bit for bit against the previous forward loops and to rounding against a long-double
    reference, for channel counts with whole vectors, an odd vector and a scalar tail. Compiled with the flags of
    each ISA build; a build this CPU or compiler does not support is skipped."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    if isa != "base":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = set(next(line for line in f if line.startswith("flags")).split())
        except (OSError, StopIteration):
            pytest.skip("no x86 CPU flags to check")
        if not ISA_CPU[isa] <= cpu:
            pytest.skip(f"this CPU does not run x86-64-{isa} code")
    exe = tmp_path / "conv_fwd_block_test"
    command = [compiler, "-std=c++20", "-O3", "-Wall", *ISA_FLAGS[isa],
               *(["-DTM_CPU_F32"] if precision == "fp32" else []),
               f"-I{ROOT / 'cpp/include'}", f"-I{ROOT / 'cpp/src/cpu'}",
               str(ROOT / "tests/native/conv_fwd_block_test.cpp"), "-o", str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if build.returncode != 0 and isa != "base" and "-march" in build.stderr:
        pytest.skip(f"the compiler does not know -march=x86-64-{isa}")
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "25 shapes, 0 failures" in result.stdout, result.stdout


@pytest.mark.parametrize("isa", ["base", "v3", "v4"])
def test_cpu_sph_parity_native(tmp_path, isa):
    """The engine's harmonics of the exactly negated unit vector are (-1)^l times the edge's, bit for bit, and
    a CG-weighted sum of them (pair_T) is 0 - T, in float64 and float32, compiled with the flags of each ISA build
    (v3/v4: FMA contraction). Random directions, axis-aligned ones (zero components) and tiny components."""
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("a C++ compiler is required")
    if isa != "base":
        try:
            with open("/proc/cpuinfo") as f:
                cpu = set(next(line for line in f if line.startswith("flags")).split())
        except (OSError, StopIteration):
            pytest.skip("no x86 CPU flags to check")
        if not ISA_CPU[isa] <= cpu:
            pytest.skip(f"this CPU does not run x86-64-{isa} code")
    exe = tmp_path / "sph_parity_test"
    command = [compiler, "-std=c++20", "-O3", "-Wall", *ISA_FLAGS[isa], f"-I{ROOT / 'cpp/include'}",
               str(ROOT / "tests/native/sph_parity_test.cpp"), "-o", str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if build.returncode != 0 and isa != "base" and "-march" in build.stderr:
        pytest.skip(f"the compiler does not know -march=x86-64-{isa}")
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ", 0 failures" in result.stdout, result.stdout


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_fused_sender_matches(tmp_path, precision):
    pytest.importorskip("torch")
    skip_unless_cuda()
    # TM_CONV_GHBUF=0 in both runs: the fused kernel is chosen before the device-side symmetry check, so on the
    # asymmetric list it falls back to the sender kernels, whereas TM_CONV_FUSE=0 by default sums per-edge dE/dH
    # rows (TM_CONV_GHBUF, another sum order); the bit-identical fallback is against the sender kernels.
    # TM_RECV_K=0 in fp64 too: the fused receiver keeps the previous generator, while the plain fp64 receiver takes
    # the K form where it fits (#758), another sum order
    env = {"TM_CONV_GHBUF": "0", **({"TM_RECV_K": "0"} if precision == "fp64" else {})}
    ref_all = _run(tmp_path, NAMES, "cuda", precision, dict(env, TM_CONV_FUSE="0"), drop=["residual"])
    # opt-in on CUDA (TM_CONV_FUSE=1)
    got = _run(tmp_path, NAMES, "cuda", precision, dict(env, TM_CONV_FUSE="1"), drop=["residual"])
    _close(got, ref_all, precision)
    if precision == "fp64":
        for k in ref_all:  # asymmetric list: the fused kernel skipped its extra work and the sender kernel ran
            if "/drop/" in k:
                assert np.array_equal(got[k], ref_all[k]), k
    ref = {k: v for k, v in ref_all.items() if "/sym/" in k}
    # graph replay of the fused kernels (the symmetry check runs before capture)
    _close(_run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "1", "TM_GRAPH": "1"}), ref, precision)
    # three channels per thread
    _close(_run(tmp_path, NAMES, "cuda", precision, {"TM_CONV_FUSE": "1", "TM_RECV_CPT": "3", "TM_SEND_CPT": "3"}),
           ref, precision)


SKIN_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load, Graph
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in NAMES:
    tm = load(export_model(make_model(**VARIANTS[name])), device="cpu", precision=sys.argv[2])
    at = sample_structures()[0]
    for skin in (0.0, 1.5):
        g, _, _ = build_graph([at], tm.r_max + skin, tm.species_of)
        r = np.linalg.norm(g.positions[g.receiver] - g.positions[g.sender] + g.shifts, axis=1)
        idx = np.lexsort((r < tm.r_max, g.receiver))  # per receiver: skin edges (r >= r_max) first
        G = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[idx],
                  receiver=g.receiver[idx], shifts=g.shifts[idx], n_systems=g.n_systems)
        res = tm.compute_graph(G, forces=True, virial=True)
        for k in ("energy", "forces", "dE_dstrain"):
            out[f"{name}/skin{skin}/{k}"] = res[k]
np.savez(sys.argv[1], **out)
'''


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_fused_sender_skin_pair_dependent(tmp_path, precision):
    """A pair-dependent radial (NonLinear block, ordered element-pair inputs) must never take the
    fused pass. With skin edges (r >= r_max) checked first, a sampled weight comparison saw zero weights in both
    directions and passed wrongly (forces off by up to 13 eV/A). Also checks fusion with a skin list on a
    direction-symmetric radial."""
    names = ["nonlinear", "residual"]
    res = {}
    for tag, extra in (("ref", {"TM_CONV_FUSE": "0"}), ("def", {})):
        path = tmp_path / f"skin_{precision}_{tag}.npz"
        env = python_env()
        env.pop("TM_CONV_FUSE", None)
        env.update(extra)
        run_python(SKIN_SCRIPT.replace("NAMES", repr(names)), path, precision,
                   cwd=ROOT, env=env, timeout=1800)
        res[tag] = dict(np.load(path))
    _close(res["def"], res["ref"], precision)
    tol = 1e-9 if precision == "fp64" else 2e-4
    for name in names:  # skin edges contribute nothing
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = res["def"][f"{name}/skin1.5/{k}"], res["def"][f"{name}/skin0.0/{k}"]
            assert np.abs(a - b).max() <= tol * max(1.0, float(np.abs(b).max())), (name, k)


# The edge-tiled forward kernel (TM_CONV_TILE) on the lists of PART_SCRIPT (a domain halo, a periodic list, a
# thinned one with a duplicated edge, moved atoms). residual, three_layers, agnesi_zbl (per-pair grids), hidden_l2_c16
# (l = 2 features: the run-time pattern kernels): spline rows read by the kernel; att: materialised weights in place;
# exact: blocked exact rows copied into the tile's scratch; hidden_l2 (8 channels: tiled in fp64, not a multiple of two
# fp32 vectors), c12 (never two whole vectors) and lmax4 (an l = 4 output block): the per-edge path. c32: whole chunks of
# two 64-byte vectors in fp32 too (in fp64 also hidden_l2_c16, while hidden_l2 keeps 32-byte vectors there).
TILE_CASES = [c for c in RECV_CASES if c[0] in ("residual", "hidden_l2", "att", "c12", "lmax4", "exact")] + [
    ("hidden_l2_c16", dict(hidden="16x0e+16x1o+16x2e", max_ell=2), {}),
    ("c32", dict(hidden="32x0e+32x1o"), {})] + [
    (name, dict(VARIANTS[name]), {}) for name in ("three_layers", "agnesi_zbl")]


def _module_of(isa):
    """The CPU module ``TM_ISA=isa`` runs on this CPU (an unsupported one falls back to base)."""
    try:
        with open("/proc/cpuinfo") as f:
            flags = set(next(line for line in f if line.startswith("flags")).split())
    except (OSError, StopIteration):
        return "base"
    supported = [m for m in ("v4", "v3") if ISA_CPU[m] <= flags and (m != "v4" or ISA_CPU["v3"] <= flags)]
    if isa == "auto":
        return supported[0] if supported else "base"
    return isa if isa == "base" or isa in supported else "base"


def _avx512():
    """The CPU runs the v4 module (the default "auto" module is then v4)."""
    try:
        with open("/proc/cpuinfo") as f:
            flags = set(next(line for line in f if line.startswith("flags")).split())
    except (OSError, StopIteration):
        return False
    return {"avx512f", "avx512bw", "avx512dq", "avx512vl"} <= flags


TILE_SWITCHES = ("TM_CONV_TILE", "TM_CONV_TILE_EDGES", "TM_CONV_FWD", "TM_CONV_SIMD", "TM_SPLINE_PACK", "TM_REX_BLOCK",
                 "TM_CONV_SKIP", "TM_DEBUG", "TM_CONV_TILE_ZMM")


@pytest.fixture(scope="module")
def tile_programs(tmp_path_factory):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("tile-programs")
    cases = []
    for name, model_kw, load_kw in TILE_CASES:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


def _run_tile(tmp_path, cases, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"tile_{precision}_{tag}.npz"
    env = python_env()
    for k in ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART", "TM_SKIP_GHOSTS", "TM_OVERWRITE") + TILE_SWITCHES:
        env.pop(k, None)
    env.update(env_extra)
    result = run_python(PART_SCRIPT.replace("CASES", repr(cases)), path, precision, cwd=ROOT, env=env, timeout=1800)
    log = "\n".join(line for line in result.stderr.splitlines() if line.startswith("conv tile:"))
    return dict(np.load(path)), log


@pytest.mark.parametrize("isa", ["auto", "base", "v3"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_tile_bit_identical(tmp_path, tile_programs, precision, isa):
    """TM_CONV_TILE: the edge-tiled forward kernel with the per-edge path's sums (TM_CONV_TILE=1) gives energy,
    forces, virial and per-atom energies byte for byte equal to the per-edge path (TM_CONV_TILE=0). The build's default
    is that kernel in the base module and TM_CONV_TILE=2 in the v3 and v4 modules, byte for byte.
    - Each ISA module (an unsupported one falls back to base; =1 forces the kernel in base, whose fp64 default is off),
      both precisions, 1, 4 and 16 threads, on a domain halo, a periodic list, a thinned list and moved atoms.
    - Spline rows read by the kernel (fp64 packed table, fp32 table), materialised attention weights in place, blocked
      exact radial rows copied into scratch, l = 2 features (run-time pattern kernels), three layers, per-pair grids.
    - At 4 threads also: 3 edges per tile (TM_CONV_TILE_EDGES; tiles that cross the exact radial blocks), the double
      table (TM_SPLINE_PACK=0, fp64: read by the kernel), materialised exact weights (TM_REX_BLOCK=0) and
      every edge evaluated (TM_CONV_SKIP=0), each against TM_CONV_TILE=0 under the same switch.
    - The cases that keep the per-edge path (l = 4 output blocks, channel counts that are not two whole vectors) say so
      under TM_DEBUG, and the tiled paths ran.
    - v4 module: the kernel on 64-byte vectors (TM_CONV_TILE_ZMM=1) and on 32-byte vectors give the same bytes.
    - TM_CONV_TILE=2 (one term at a time) agrees to rounding."""
    run = lambda **kw: _run_tile(tmp_path, tile_programs, precision, dict(kw, TM_ISA=isa, TM_DEBUG="1"))  # noqa: E731
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731

    def check(got, ref, what):
        assert got.keys() == ref.keys()
        for k in ref:
            assert same(got[k], ref[k]), (what, k, float(np.abs(got[k] - ref[k]).max()))

    for threads in ("1", "4", "16"):
        ref, ref_log = run(OMP_NUM_THREADS=threads, TM_CONV_TILE="0")
        got, log = run(OMP_NUM_THREADS=threads, TM_CONV_TILE="1")
        check(got, ref, f"t{threads}")
        assert "conv tile:" in ref_log and "tiled" not in ref_log
        for path in ("tiled, spline rows in the kernel", "tiled, weights in place",
                     "tiled, weights evaluated or copied into scratch", "per-edge path: a block with l > 3",
                     "per-edge path: channels not a multiple of two vectors"):
            assert path in log, (path, log)
        default, _ = run(OMP_NUM_THREADS=threads)
        if _module_of(isa) == "base":
            check(default, ref, f"default t{threads}")
        else:  # one term at a time by default
            check(default, run(OMP_NUM_THREADS=threads, TM_CONV_TILE="2")[0], f"default t{threads}")
    extras = [dict(TM_CONV_TILE_EDGES="3"), dict(TM_REX_BLOCK="0"), dict(TM_CONV_SKIP="0")]
    if precision == "fp64":
        extras.append(dict(TM_SPLINE_PACK="0"))
    for extra in extras:
        ref, _ = run(OMP_NUM_THREADS="4", TM_CONV_TILE="0", **{k: v for k, v in extra.items() if k != "TM_CONV_TILE_EDGES"})
        got, log = run(OMP_NUM_THREADS="4", TM_CONV_TILE="1", **extra)
        check(got, ref, extra)
        if "TM_CONV_TILE_EDGES" not in extra:  # every weight source through scratch or in place
            assert "tiled" in log, (extra, log)
    ref, _ = run(OMP_NUM_THREADS="4", TM_CONV_TILE="0")
    if isa == "auto":  # 64-byte vectors in the v4 module (elsewhere the switch is ignored): the same bytes
        for zmm in ("0", "1"):
            got, log = run(OMP_NUM_THREADS="4", TM_CONV_TILE="1", TM_CONV_TILE_ZMM=zmm)
            check(got, ref, f"TM_CONV_TILE_ZMM={zmm}")
            assert "tiled, spline rows in the kernel" in log, (zmm, log)
            # c32 (and in fp64 hidden_l2_c16) fill whole 64-byte chunks; a CPU without AVX-512 runs another module
            assert ("(64-byte vectors)" in log) == (zmm == "1" and _avx512()), (zmm, log)
    fused, log = run(OMP_NUM_THREADS="4", TM_CONV_TILE="2")
    assert "tiled, spline rows in the kernel" in log, log
    _close(fused, ref, precision)
    assert any(not np.array_equal(fused[k], ref[k]) for k in ref)  # the other summation order ran
