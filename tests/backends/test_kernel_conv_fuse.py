"""Fused conv sender pass (residual kernels).

With a symmetric neighbour list (every edge s->n has the reverse edge n->s with the negated vector) and radial
weights that do not depend on the edge direction, the conv receiver pass also forms dE/dH through the reverse
edges and the separate sender pass is skipped (TM_CONV_FUSE=0 disables it). It changes only the summation
order: results must agree with the reference switch to rounding. On an asymmetric graph (one edge removed, a
domain halo) every edge that has a reverse edge stays fused and a residual sender pass takes the others;
with TM_CONV_FUSE_PART=0 such a graph falls back to the separate sender pass as a whole, as before.
"""


import json
import subprocess

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.isa_helpers import build_native, compiled_features, default_module, isa_params, x86_packed_default
from support.process_helpers import ROOT, python_env, run_python

from support.model_cases import VARIANTS

# Every script below runs its cases at each precision of PRECISIONS in one process (the switches are read once per
# process, each build keeps its own), with keys "<precision>/<case>/<graph>/<output>"; the models are exported once
# in the test process.
BOTH = ("fp64", "fp32")

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

device = sys.argv[2]
out = {}
for precision in PRECISIONS:
    for name, program in NAMES:
        tm = load(program, device=device, precision=precision)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{precision}/{name}/sym/{k}"] = v
        if name in DROP:  # remove one edge (fresh engine): the list is no longer symmetric
            keep = np.ones(len(g.sender), bool)
            keep[len(keep) // 3] = False
            drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                         receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
            tm = load(program, device=device, precision=precision)
            for k, v in tm.compute_graph(drop, node_energy=True).items():
                out[f"{precision}/{name}/drop/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _run(tmp_path, names, device, env_extra, drop=(), precisions=BOTH):
    from support.ab_runner import model_file

    script = (SCRIPT.replace("NAMES", repr([(n, model_file(n)) for n in names])).replace("DROP", repr(tuple(drop)))
              .replace("PRECISIONS", repr(tuple(precisions))))
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{device}_{'_'.join(precisions)}_{tag}_{len(drop)}.npz"
    env = python_env()
    env.update(env_extra)
    run_python(script, path, device, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def _close(a, b, fp64=1e-11):
    """To rounding: 1e-11 (fp64) or 2e-5 (fp32) of the larger of 1 and the reference's largest value."""
    assert a.keys() == b.keys()
    for k in a:
        rtol = fp64 if k.startswith("fp64/") else 2e-5
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


def _only(results, names):
    """The entries of these cases."""
    return {k: v for k, v in results.items() if k.split("/")[1] in names}


NAMES = ["residual", "plain_first", "agnostic", "three_layers", "agnesi_zbl", "density"]
# residual, three_layers and agnesi_zbl (and an edge removed) are test_cpu_conv_partial_fusion's, in every ISA (#740)
CPU_NAMES = ["plain_first", "agnostic", "density"]


def test_cpu_fused_sender_matches(tmp_path):
    """The fused sender pass agrees with TM_CONV_FUSE=0 to rounding on the symmetric lists of the sample
    structures, for the models test_cpu_conv_partial_fusion does not run (a plain first block, agnostic, density),
    fp64 and fp32."""
    ref = _run(tmp_path, CPU_NAMES, "cpu", {"TM_CONV_FUSE": "0"})
    _close(_run(tmp_path, CPU_NAMES, "cpu", {}), ref)


SIMD_NAMES = ["residual", "hidden_l2", "three_layers", "density"]


def test_cpu_conv_simd_matches_previous_kernels(tmp_path):
    """TM_CONV_SIMD (default on): explicit-SIMD sender groups of 1-8 pairs and one horizontal sum per receiver
    pair, against the previous kernels (TM_CONV_SIMD=0); the sum order differs, so results agree to rounding.
    The ISA module of the process, four threads, the fused sender pass and an asymmetric list (separate sender
    pass), fp64 and fp32."""
    env = {"OMP_NUM_THREADS": "4"}
    ref = _run(tmp_path, SIMD_NAMES, "cpu", dict(env, TM_CONV_SIMD="0"), drop=["residual"])
    _close(_run(tmp_path, SIMD_NAMES, "cpu", env, drop=["residual"]), ref)


RECV_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

out = {}
for precision in ("fp64", "fp32"):
    for name, program, load_kw in CASES:
        tm = load(program, device="cpu", precision=precision, **load_kw)
        g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True, forces=True, virial=True).items():
            out[f"{precision}/{name}/sym/{k}"] = v
        if name in DROP:  # remove one edge (fresh engine): the list is no longer symmetric
            keep = np.ones(len(g.sender), bool)
            keep[len(keep) // 3] = False
            drop = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[keep],
                         receiver=g.receiver[keep], shifts=g.shifts[keep], n_systems=g.n_systems)
            tm = load(program, device="cpu", precision=precision, **load_kw)
            for k, v in tm.compute_graph(drop, node_energy=True, forces=True, virial=True).items():
                out[f"{precision}/{name}/drop/{k}"] = v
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


def _run_recv(tmp_path, cases, env_extra):
    """One fresh process per setting, both precisions; the same setting is run once per worker process."""
    key = tuple(sorted(env_extra.items()))
    if key not in _RECV_RUNS:
        tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
        path = tmp_path / f"recv_{tag}.npz"
        env = python_env()
        env.update(env_extra)
        run_python(RECV_SCRIPT.replace("CASES", repr(cases)).replace("DROP", repr(RECV_DROP)), path,
                   cwd=ROOT, env=env, timeout=1800)
        _RECV_RUNS[key] = dict(np.load(path))
    return _RECV_RUNS[key]


def test_cpu_conv_recv_blocks_match_group_kernels(tmp_path, recv_programs):
    """TM_CONV_RECV (default on): the instruction-level receiver kernel (blocks of hubs, dE/dweights in a
    register, no zero fill per edge) against one recv_group call per output component (TM_CONV_RECV=0). The
    pairs are grouped and summed in another order, so results agree to rounding, not bit for bit. The ISA module
    of the process, one and four threads, the fused sender pass and an asymmetric list (separate sender pass);
    channel counts with and without a scalar tail, materialised weights and the exact radial path."""
    by_threads = {}
    for threads in ("1", "4"):
        env = {"OMP_NUM_THREADS": threads}
        ref = _run_recv(tmp_path, recv_programs, dict(env, TM_CONV_RECV="0"))
        got = _run_recv(tmp_path, recv_programs, env)
        _close(got, ref)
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

out = {}
for precision in ("fp64", "fp32"):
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
                out[f"{precision}/{name}/{tag}/{k}"] = v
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


def _run_revt(tmp_path, cases, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"revt_{tag}.npz"
    env = python_env()
    for k in ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART"):
        env.pop(k, None)
    env.update(env_extra)
    run_python(REVT_SCRIPT.replace("CASES", repr(cases)), path, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def test_cpu_conv_reverse_t_parity_bit_identical(tmp_path, revt_programs):
    """TM_CONV_REVT (default on): the fused sender pass forms the reverse edge's T from the edge's T by the
    parity of the harmonic's l (Y(-v) = (-1)^l Y(v) exactly for the engine's Y) and the conv ops share one
    reverse-edge map, verified once per call. Byte-identical outputs to the previous path (TM_CONV_REVT=0):
    the ISA module of the process, both precisions, four threads, one engine over a symmetric list (periodic
    self-images included), an asymmetric one and moved atoms."""
    env = {"OMP_NUM_THREADS": "4"}
    ref = _run_revt(tmp_path, revt_programs, dict(env, TM_CONV_REVT="0"))
    got = _run_revt(tmp_path, revt_programs, env)
    assert ref.keys() == got.keys()
    for k in ref:  # byte for byte (the sign of a zero too)
        assert got[k].dtype == ref[k].dtype and got[k].tobytes() == ref[k].tobytes(), \
            (k, float(np.abs(got[k] - ref[k]).max()))
    # the fused pass ran on the symmetric lists (it changes the summation order)
    unfused = _run_revt(tmp_path, revt_programs, dict(env, TM_CONV_FUSE="0"))
    for precision in BOTH:
        assert any(not np.array_equal(got[k], unfused[k]) for k in got if "/sym/forces" in k and k.startswith(precision))


PART_SCRIPT = r'''
import json, os, sys
import numpy as np
from support.halo_helpers import _cell, _graphs
from turbomace import load

spec = json.loads(sys.argv[2])
out = {}


def run(eng, g, pos, version, tag):
    N = g["N"]
    energy, forces, virial, node_e = np.zeros(1), np.zeros((N, 3)), np.zeros((1, 3, 3)), np.zeros(N)
    eng.compute(pos, g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                version, True, True, energy, forces, virial, node_e)
    for k, v in (("energy", energy), ("forces", forces), ("virial", virial), ("node_energy", node_e)):
        out[f"{precision}/{tag}/{k}"] = v


def exchange(reverse, cols, send, recv):  # every ghost is an image of an own row: a copy
    recv[:] = send


for precision, name, program, load_kw in [(p, *c) for p in spec["precisions"] for c in spec["cases"]]:
    if name == spec["cases"][0][0]:  # the TM_DEBUG lines that follow are this precision's
        print("@@precision " + precision, file=sys.stderr, flush=True)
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
    if "TM_BSPLINE" in os.environ and load_kw.get("radial") != "exact":
        wanted = "bspline" if os.environ["TM_BSPLINE"] == "1" else "cubic"
        used = {k.split()[-1] for k, v in eng.memory_report().items() if k.startswith("radial ") and v}
        assert used == {wanted}, (name, precision, used, wanted)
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
# The exact radial network (last layer per block of edges) on the lists of PART_SCRIPT, with channel counts
# that are a compile-time constant (16) or not (12), l = 2, and max_ell = 4 (sender groups of more than 8 pairs).
XPART_CASES = [
    ("exact", {}, dict(radial="exact")),
    ("exact_c12", dict(hidden="12x0e+12x1o"), dict(radial="exact")),
    ("exact_l2", dict(hidden="8x0e+8x1o+8x2e", max_ell=2), dict(radial="exact")),
    ("exact_lmax4", dict(hidden="8x0e+8x1o", max_ell=4, correlation=2), dict(radial="exact")),
]
PART_NAMES = [c[0] for c in PART_CASES]
XPART_NAMES = [c[0] for c in XPART_CASES]
XPART_SWITCHES = ("TM_REX_BLOCK", "TM_REX_KERNEL", "TM_REX_ROWS", "TM_CONV_INPLACE", "TM_CONV_CC", "TM_CONV_SENDN")
TILE_SWITCHES = ("TM_CONV_TILE", "TM_CONV_TILE_EDGES", "TM_CONV_FWD", "TM_CONV_SIMD", "TM_SPLINE_PACK", "TM_REX_BLOCK",
                 "TM_CONV_SKIP", "TM_DEBUG", "TM_CONV_TILE_ZMM", "TM_SPLINE_ILV", "TM_BSPLINE")
PART_SWITCHES = ("TM_CONV_REVT", "TM_CONV_FUSE", "TM_CONV_FUSE_PART", "TM_CONV_ONEPASS", "TM_CONV_BWD_ZMM",
                 "TM_CONV_BWD_ROWS", "TM_CONV_SEND_ROWS", "TM_CONV_WAVE", "TM_CONV_PASS", "TM_SKIP_GHOSTS",
                 "TM_OVERWRITE", "TM_CONV_BASIS", "TM_CONV_FOLD", "TM_CONV_ORDER") + \
    XPART_SWITCHES + TILE_SWITCHES  # unset in every PART_SCRIPT run, then the run's own settings


def _export_cases(directory, case_list):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    cases = []
    for name, model_kw, load_kw in case_list:
        path = directory / f"{name}.tmace"
        export_model(make_model(**model_kw)).save(str(path))
        cases.append((name, str(path), load_kw))
    return cases


@pytest.fixture(scope="module")
def part_programs(tmp_path_factory):
    """The partial-fusion cases and the exact radial ones, exported once: the two tests share their default,
    TM_CONV_FUSE=0 and TM_CONV_FUSE_PART=0 runs."""
    return _export_cases(tmp_path_factory.mktemp("part-programs"), list({c[0]: c for c in PART_CASES + XPART_CASES}.values()))


_PART_RUNS = {}


def _run_part(tmp_path, cases, env_extra, names=None, precisions=BOTH):
    """PART_SCRIPT on the cases ``names`` (all when None) at ``precisions``, in one fresh process with ``env_extra``;
    made once per worker process. Returns the results and the TM_DEBUG "conv tile:" lines per precision."""
    cases = [c for c in cases if names is None or c[0] in names]
    key = (tuple(c[1] for c in cases), tuple(precisions), tuple(sorted(env_extra.items())))
    if key not in _PART_RUNS:
        path = tmp_path / f"part_{len(_PART_RUNS)}.npz"
        env = python_env(remove=PART_SWITCHES)
        env.update(env_extra)
        result = run_python(PART_SCRIPT, path, json.dumps(dict(cases=cases, precisions=list(precisions))), cwd=ROOT,
                            env=env, timeout=1800)
        logs, current = {}, None
        for line in result.stderr.splitlines():
            if line.startswith("@@precision "):
                current = line.split()[1]
                logs[current] = []
            elif line.startswith("conv tile:"):
                logs[current].append(line)
        _PART_RUNS[key] = dict(np.load(path)), {k: "\n".join(v) for k, v in logs.items()}
    return _PART_RUNS[key]


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_conv_partial_fusion(tmp_path, part_programs, isa):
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
      reverse-edge map kept from the previous call gives the bytes of a new engine's scan. The thread counts are
      checked for the exact radial cases of test_cpu_exact_radial_partial_fusion too, which these runs compute (#740).
    Each ISA module this machine loads, both precisions (in one process), one engine over six calls. Also covers the
    fused sender against the two passes for residual, three_layers and agnesi_zbl, which test_cpu_fused_sender_matches
    ran on the sample structures (#740). TM_CONV_SEND_ROWS=0: the default forms the sender term another way
    (test_cpu_conv_sender_rows)."""
    env = {"TM_ISA": isa, "TM_CONV_SEND_ROWS": "0"}
    run = lambda **kw: _only(_run_part(tmp_path, part_programs, dict(env, **kw))[0], PART_NAMES)  # noqa: E731
    packed = x86_packed_default(isa)
    two_pass = run(OMP_NUM_THREADS="4", TM_CONV_FUSE="0")
    whole = run(OMP_NUM_THREADS="4", TM_CONV_FUSE_PART="0")
    got = {t: _run_part(tmp_path, part_programs, dict(env, OMP_NUM_THREADS=t))[0] for t in ("1", "4", "16")}
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    for t in ("1", "16"):
        assert got[t].keys() == got["4"].keys()
        for k in got[t]:
            name = k.split("/")[1]
            # not "att": main's attention path already depends on the thread count in the last bits (c6f5b6b,
            # fp64, relative 1e-17 to 1e-16 on forces and virial), with or without this change
            # not exact_c12 in the portable module: there main (c6f5b6b) already depends on the thread count, with the
            # spline tables too and on the periodic list (its linear layers through OpenBLAS in row chunks per
            # thread; 12 channels only, the 8- and 16-channel models do not)
            if name == "att" or (name == "exact_c12" and not packed):
                continue
            assert same(got[t][k], got["4"][k]), (t, k)
    part = _only(got["4"], PART_NAMES)
    _close(part, two_pass)
    assert whole.keys() == part.keys()
    for k in whole:
        graph = k.split("/")[2]
        if graph in ("sym", "sym_moved"):  # every edge paired: the fused pass of before
            assert same(whole[k], part[k]), k
        else:  # the old rule: one unpaired edge sends the whole graph to the separate sender pass
            assert same(whole[k], two_pass[k]), k
    for p in BOTH:
        for name in PART_FUSED:  # the partial fusion ran on every asymmetric list
            for graph in ("halo", "halo_moved", "thin", "thin_moved"):
                key = f"{p}/{name}/{graph}/forces"
                assert not np.array_equal(part[key], two_pass[key]), (p, name, graph)
        for name in PART_NAMES:  # a map kept from the call before is the map a new engine scans
            for graph in ("halo_moved", "thin_moved"):
                for q in ("energy", "forces", "virial", "node_energy"):
                    assert same(part[f"{p}/{name}/{graph}/{q}"], part[f"{p}/{name}/fresh_{graph}/{q}"]), \
                        (p, name, graph, q)
    for k in part:  # att and nonlinear are never fused: the two passes, bit for bit
        if k.split("/")[1] in ("att", "nonlinear"):
            assert same(part[k], two_pass[k]), k


def test_cpu_conv_backward_vector_width(tmp_path):
    """Check the receiver and paired-edge kernels on complete and partial lists.

    Only dE/dT reduces across channels. Forward results and the fallback
    widths must stay byte-identical, as must results across thread counts.
    """
    cases = _export_cases(tmp_path, [
        ("wide", dict(hidden="128x0e+128x1o"), {}),
        ("exact", dict(hidden="96x0e+96x1o"), dict(radial="exact")),
        ("att", dict(VARIANTS["att"], hidden="64x0e+64x1o"), {}),
        ("tail", dict(hidden="68x0e+68x1o"), {}),
        ("small", dict(hidden="32x0e+32x1o"), {}),
    ])
    ref, _ = _run_part(tmp_path, cases, dict(OMP_NUM_THREADS="1", TM_CONV_BWD_ZMM="0"))
    got, _ = _run_part(tmp_path, cases, dict(OMP_NUM_THREADS="1"))
    threaded, _ = _run_part(tmp_path, cases, dict(OMP_NUM_THREADS="4", TM_CONV_BWD_ZMM="1"))
    _close(got, ref)
    for k in got:
        assert got[k].tobytes() == threaded[k].tobytes(), k
        if k.endswith("energy") or k.split("/")[1] in ("tail", "small"):
            assert got[k].tobytes() == ref[k].tobytes(), k
    if "avx512f" in compiled_features():
        for p in BOTH:
            for name in ("wide", "exact", "att"):
                key = f"{p}/{name}/sym/forces"
                assert not np.array_equal(got[key], ref[key]), key


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_conv_backward_on_spline_rows(tmp_path, isa):
    """TM_CONV_BWD_ROWS (default on for x86, but not in fp64 without AVX2): the backward kernels evaluate the weights
    and their derivatives from the table row in registers, in place of scratch rows and a last pass for dE/dr.
    - Against TM_CONV_BWD_ROWS=0 the sums are factorised differently, so results agree to rounding. The forces differ
      on a periodic list, a domain halo and a thinned list, which shows that the kernels ran in the paired edges' pass
      and in the receiver pass.
    - Energies come from the forward and are byte-identical. So is everything where the kernels do not apply: exact
      radials, a channel count that is not whole pairs of vectors, and calls without the cutoff's skip
      (TM_CONV_SKIP=0). In "att" they run in the first convolution only; the second has a row of weights per edge.
    - The same holds for cubic tables (TM_BSPLINE=0). Those in the plain layout (TM_SPLINE_ILV=0, TM_SPLINE_PACK=0)
      give the same bytes in fp32, where they hold the same numbers, and agree with TM_CONV_BWD_ROWS=0 in both
      precisions.
    - The bytes do not depend on the thread count.
    TM_CONV_BASIS=0: the first convolution goes edge by edge as well."""
    applies = ("residual", "wide", "l2", "lmax4", "agnesi_zbl", "att")
    cases = _export_cases(tmp_path, [
        ("residual", {}, {}),
        ("wide", dict(hidden="64x0e+64x1o"), {}),
        ("l2", dict(hidden="16x0e+16x1o+16x2e", max_ell=2), {}),
        ("lmax4", dict(hidden="16x0e+16x1o", max_ell=4, correlation=2), {}),
        ("agnesi_zbl", dict(VARIANTS["agnesi_zbl"]), {}),
        ("att", dict(VARIANTS["att"]), {}),
        ("exact", {}, dict(radial="exact")),
        ("c10", dict(hidden="10x0e+10x1o"), {}),  # not whole pairs of vectors at any width: 2 doubles on arm64
    ])
    run = lambda threads="4", names=None, **kw: _run_part(  # noqa: E731
        tmp_path, cases, dict(TM_ISA=isa, OMP_NUM_THREADS=threads, TM_XTABLE="0", TM_CONV_BASIS="0", **kw), names=names)[0]
    for bspline in "10":
        env = dict(TM_BSPLINE=bspline)
        ref, got = run(TM_CONV_BWD_ROWS="0", **env), run(TM_CONV_BWD_ROWS="1", **env)
        one = run("1", TM_CONV_BWD_ROWS="1", **env)
        _close(got, ref)
        for k in got:
            precision, name, graph, output = k.split("/")
            if name != "att" and (name != "c10" or x86_packed_default(isa)):  # as in test_cpu_conv_partial_fusion
                assert got[k].tobytes() == one[k].tobytes(), k
            if name not in applies or output in ("energy", "node_energy"):
                assert got[k].tobytes() == ref[k].tobytes(), k
            elif output == "forces":
                assert not np.array_equal(got[k], ref[k]), k
    name = ("residual",)
    plain = [run(names=name, TM_CONV_BWD_ROWS=on, TM_BSPLINE="0", TM_SPLINE_ILV="0", TM_SPLINE_PACK="0") for on in "01"]
    for bspline in "01":
        noskip = [run(names=name, TM_CONV_BWD_ROWS=on, TM_BSPLINE=bspline, TM_CONV_SKIP="0") for on in "01"]
        for k in noskip[1]:
            assert noskip[0][k].tobytes() == noskip[1][k].tobytes(), k
    _close(plain[1], plain[0])
    for k in plain[1]:
        if k.startswith("fp32"):
            assert plain[1][k].tobytes() == got[k].tobytes(), k
        if k.endswith("forces"):
            assert not np.array_equal(plain[1][k], plain[0][k]), k


def test_cpu_conv_onepass(tmp_path, part_programs):
    """TM_CONV_ONEPASS (default on): each paired edge's reverse edge is done whole in its sender's task, from one
    sum per hub against its receiver's adjoint, in place of the receiver kernel and the sender term per edge.
    - Against TM_CONV_ONEPASS=0 the sums are factorised differently, so results agree to rounding; they differ on
      every fused list (symmetric, domain halo, thinned), which shows that the one pass ran.
    - Unfused models (materialised weights, direction-dependent radials) are byte-identical to TM_CONV_ONEPASS=0.
    - The bytes do not depend on the thread count (test_cpu_conv_partial_fusion runs the default at 1, 4 and 16).
    The ISA module of the process, four threads, one engine over the calls of PART_SCRIPT, both precisions."""
    env = {"OMP_NUM_THREADS": "4", "TM_CONV_SEND_ROWS": "0"}
    two, _ = _run_part(tmp_path, part_programs, dict(env, TM_CONV_ONEPASS="0"))
    one, _ = _run_part(tmp_path, part_programs, env)
    _close(one, two)
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    for p in BOTH:
        for name in PART_FUSED:
            for graph in ("sym", "halo", "thin"):
                key = f"{p}/{name}/{graph}/forces"
                assert not np.array_equal(one[key], two[key]), (p, name, graph)
    for k in one:
        if k.split("/")[1] in ("att", "nonlinear"):
            assert same(one[k], two[k]), k


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_conv_sender_rows(tmp_path, isa):
    """TM_CONV_SEND_ROWS=1: each edge's sender term is formed next to its receiver's adjoint and added to the rows of a
    block of receivers, which are summed per sender afterwards, at the end or after a part of the blocks (TM_CONV_WAVE).
    - Against the paired edges' pass (TM_CONV_SEND_ROWS=0) and the two passes (TM_CONV_FUSE=0) the order of the sums
      differs, so results agree to rounding. The forces do differ where the kernels read the spline rows: on a periodic
      list, a domain halo and a list with missing and repeated edges.
    - Energies come from the forward, and models with a row of weights per edge keep their kernels: the same bytes.
    - The bytes depend neither on the thread count nor on the calls an engine has seen before.
    - TM_CONV_PASS=0 (several blocks of pairs per instruction) agrees to rounding.
    TM_CONV_BWD_ROWS=1: the kernels that read the spline rows are off by default on ARM and, in fp64, in the base
    build."""
    cases = _export_cases(tmp_path, [
        ("residual", {}, {}),
        ("wide", dict(hidden="64x0e+64x1o", max_ell=3, correlation=2), {}),
        ("l2", dict(hidden="16x0e+16x1o+16x2e", max_ell=2), {}),
        ("agnesi_zbl", dict(VARIANTS["agnesi_zbl"]), {}),
        ("exact", {}, dict(radial="exact")),
    ])
    run = lambda threads="4", **kw: _run_part(  # noqa: E731
        tmp_path, cases, dict(TM_ISA=isa, OMP_NUM_THREADS=threads, TM_CONV_BWD_ROWS="1", **kw))[0]
    got, paired = run(), run(TM_CONV_SEND_ROWS="0")
    _close(got, paired)
    _close(got, run(TM_CONV_FUSE="0"))
    _close(got, run(TM_CONV_PASS="0"))
    threaded = [run("1"), run("16"), run(TM_CONV_WAVE="40"), run(TM_CONV_WAVE="0")]
    for k in got:
        precision, name, graph, output = k.split("/")
        for other in threaded:
            assert got[k].tobytes() == other[k].tobytes(), k
        if name == "exact" or output in ("energy", "node_energy"):
            assert got[k].tobytes() == paired[k].tobytes(), k
        if graph in ("halo_moved", "thin_moved"):
            assert got[k].tobytes() == got[f"{precision}/{name}/fresh_{graph}/{output}"].tobytes(), k
    for graph in ("sym", "halo", "thin"):
        assert not np.array_equal(got[f"fp32/wide/{graph}/forces"], paired[f"fp32/wide/{graph}/forces"]), graph


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_conv_first_layer(tmp_path, isa):
    """TM_CONV_BASIS: the first convolution sums the last hidden layer of the radial network over the edges of each
    neighbour element, and its channels follow in one product per atom and element, with the linear layer behind it
    multiplied in (TM_CONV_FOLD) where that reads nothing else: with one matrix, or one for each element of the atom.
    - Against the convolution per edge results agree to the tolerance of the two radial tables, 1e-7 by default, and
      to nearly rounding with fine tables. Without that linear layer they agree to rounding. The forces differ.
    - TM_CONV_ORDER=0 takes the edges of an atom in the order of the list where a later layer reads more than 512
      radial weights: again to rounding.
    - Cases that the path does not take keep their bytes: the exact radial network, and models without the plain
      embedding of the element.
    - The bytes depend neither on the threads, nor on the blocks of atoms, nor on the calls an engine has seen before.
    On a periodic list, a domain halo, whose ghost atoms send, and a list with missing and repeated edges."""
    cases = _export_cases(tmp_path, [
        ("residual", {}, {}),
        ("density", dict(VARIANTS["density"]), {}),
        ("wide", dict(hidden="64x0e+64x1o", max_ell=3, correlation=2), {}),
        ("agnesi_zbl", dict(VARIANTS["agnesi_zbl"]), {}),
        ("exact", {}, dict(radial="exact")),
        ("fine", {}, dict(spline_tol=1e-12)),
    ])
    run = lambda threads="4", names=[c[0] for c in cases[:-1]], precisions=BOTH, **kw: _run_part(  # noqa: E731
        tmp_path, cases, dict(TM_ISA=isa, OMP_NUM_THREADS=threads, **kw), names, precisions)[0]
    got, edges, apart = run(), run(TM_CONV_BASIS="0"), run(TM_CONV_FOLD="0")
    _close(got, edges, fp64=1e-7)
    _close(*(run(names=("fine",), precisions=("fp64",), **kw) for kw in ({}, dict(TM_CONV_BASIS="0"))), fp64=1e-10)
    _close(got, apart)
    _close(got, run(TM_CONV_ORDER="0"))
    same = [run("1"), run("16"), run(TM_NODE_RUNS="0"), run(TM_NODE_BLOCK="5"), run(TM_PLAN="0")]
    for k in got:
        precision, name, graph, output = k.split("/")
        for other in same:
            assert got[k].tobytes() == other[k].tobytes(), k
        if name == "exact":
            assert got[k].tobytes() == edges[k].tobytes(), k
        elif output == "forces":
            assert got[k].tobytes() != edges[k].tobytes() != apart[k].tobytes() != got[k].tobytes(), k
        if graph in ("halo_moved", "thin_moved"):
            assert got[k].tobytes() == got[f"{precision}/{name}/fresh_{graph}/{output}"].tobytes(), k


SAME_SUMS_SCRIPT = """
import sys
import numpy as np
from ase.build import bulk, molecule
from turbomace import load

crystal = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 3)
rng = np.random.default_rng(0)
crystal.numbers[:] = rng.choice((1, 6, 8), size=len(crystal))
crystal.rattle(0.1, seed=1)
ethanol = molecule("CH3CH2OH")
ethanol.center(vacuum=5)
ethanol.pbc = False
uneven = ethanol + ethanol[[3, 0, 4]]  # atoms of an element with many, few and no neighbours
uneven.positions[-3:] += 40
uneven.positions[-2] += 9
cells = [crystal, ethanol, crystal[rng.permutation(len(crystal))[:150]], uneven]
for precision in ("fp32", "fp64"):
    forces = lambda what, **kw: load(sys.argv[1], precision=precision).compute(what, **kw)["forces"]
    alone = [forces(a) for a in cells]
    for order in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 0)):
        batch = np.split(forces([cells[i] for i in order]), np.cumsum([len(cells[i]) for i in order])[:-1])
        for i, f in zip(order, batch):
            assert f.tobytes() == alone[i].tobytes(), (precision, order, i)
    for i, a in enumerate(cells):
        for skin in (0.3, 1.0):
            assert forces(a, skin=skin).tobytes() == alone[i].tobytes(), (precision, skin, i)
    assert np.allclose(alone[3][:9], alone[1], atol=1e-5 if precision == "fp32" else 1e-12)
"""


@pytest.mark.parametrize("rows", [None, "1"])
def test_cpu_sender_rows_follow_the_atoms(tmp_path, rows):
    """Below the size from which atoms are put in spatial order, a structure's forces have the same bytes by itself, in
    a batch at any place and with any skin of the neighbour list, so that a restarted run repeats the unbroken one.
    This holds where the kernels read the spline rows and the linear layers use the packed weights, as in the AVX2 and
    AVX-512 modules by default: a product of the BLAS may round a row by its place."""
    (_, program, _), = _export_cases(tmp_path, [("residual", {}, {})])
    env = python_env({"TM_CONV_BWD_ROWS": "1", "TM_LIN_KERNEL": "1", **({} if rows is None else {"TM_CONV_SEND_ROWS": rows})},
                     remove=PART_SWITCHES)
    run_python(SAME_SUMS_SCRIPT, program, cwd=ROOT, env=env)


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_exact_radial_partial_fusion(tmp_path, part_programs, isa):
    """The blocked exact radial weights with the partial fusion on a domain halo, a thinned list with a
    duplicated edge and a symmetric list (the calls of PART_SCRIPT), read in place, at 16 and 12 channels and
    with sender groups of more than 8 pairs.
    - Old against new through the switches: the default against TM_REX_BLOCK=0 with TM_CONV_FUSE_PART=0 (the
      materialised weights and the whole-graph fallback to two passes) and against TM_CONV_FUSE=0, to rounding
      (TM_REX_BLOCK=0 alone is test_blocked_exact_against_materialised's, #740).
    - TM_CONV_FUSE_PART=0 runs the two passes of TM_CONV_FUSE=0 on every list with an unpaired edge (byte-identical)
      and the fused pass of the default on symmetric lists (byte-identical); the default differs from the two passes
      on the asymmetric lists (the partial fusion ran). The residual sender pass takes its blocks from the sender's
      whole edge list, so its rows are those of the two-pass sender pass.
    - TM_CONV_INPLACE=0 (rows copied into scratch from the same blocks) is byte-identical.
    - A kept reverse-edge map gives the bytes of a new scan. The default at 1, 4 and 16 threads: those runs are
      test_cpu_conv_partial_fusion's, which checks these cases too (#740).
    Each ISA module (the last layer on the packed-weight kernel in v3 and v4, through the BLAS in base), fp64 and fp32
    (in one process). The default, TM_CONV_FUSE=0 and TM_CONV_FUSE_PART=0 runs are those of the partial-fusion test;
    the other settings run the exact radial cases only."""
    env = {"TM_ISA": isa, "OMP_NUM_THREADS": "4", "TM_CONV_SEND_ROWS": "0"}
    shared = lambda **kw: _only(_run_part(tmp_path, part_programs, dict(env, **kw))[0], XPART_NAMES)  # noqa: E731
    own = lambda **kw: _run_part(tmp_path, part_programs, dict(env, **kw), names=XPART_NAMES)[0]  # noqa: E731
    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731
    got = shared()
    old = own(TM_REX_BLOCK="0", TM_CONV_FUSE_PART="0")
    _close(got, old)
    two_pass = shared(TM_CONV_FUSE="0")
    _close(got, two_pass)
    whole = shared(TM_CONV_FUSE_PART="0")
    assert whole.keys() == got.keys()
    for k in whole:
        graph = k.split("/")[2]
        assert same(whole[k], got[k] if graph in ("sym", "sym_moved") else two_pass[k]), k
    for p in BOTH:
        for name in XPART_NAMES:
            for graph in ("halo", "halo_moved", "thin", "thin_moved"):
                key = f"{p}/{name}/{graph}/forces"
                assert not np.array_equal(got[key], two_pass[key]), (p, name, graph)
            for graph in ("halo_moved", "thin_moved"):
                for q in ("energy", "forces", "virial", "node_energy"):
                    assert same(got[f"{p}/{name}/{graph}/{q}"], got[f"{p}/{name}/fresh_{graph}/{q}"]), (p, name, graph, q)
    copied = own(TM_CONV_INPLACE="0")
    for k in got:
        assert same(copied[k], got[k]), k


@pytest.mark.parametrize("isa", isa_params(compiled=True))
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_recv_block_kernels_native(tmp_path, precision, isa):
    """Every recv_block shape (1-10 hubs, 1-8 partners, at most 10 pairs; with and without the first-writer
    store) against a long-double reference, for channel counts with whole vectors, an odd vector and a scalar
    tail, and every row_block shape with and without the sender term: the model tests above reach only the shapes
    of their own instructions. Compiled with the flags of each
    ISA build; a build this CPU or compiler does not support is skipped."""
    exe = build_native(tmp_path, "conv_recv_block_test.cpp", isa,
                       [*(["-DTM_CPU_F32"] if precision == "fp32" else []), f"-I{ROOT / 'cpp/src/cpu'}"])
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "25 shapes, 0 failures" in result.stdout, result.stdout


def test_cpu_conv_fwd_blocks_bit_identical(tmp_path, recv_programs):
    """TM_CONV_FWD (default on): the instruction-level forward kernel (weighted inputs in registers, blocks
    of output or input components) keeps the sums of the previous loops (TM_CONV_FWD=0) term for term, so
    energies, forces and virials are bit-identical. The ISA module of the process, four threads; l = 2 hidden
    features (output components with 4 and 5 pairs), max_ell=4 (a hub with 9 pairs, split), channel counts with a
    scalar tail, materialised weights and the exact radial path."""
    env = {"OMP_NUM_THREADS": "4", "TM_CONV_TILE": "1"}  # the order-keeping kernels (the v3/v4 default is 2)
    ref = _run_recv(tmp_path, recv_programs, dict(env, TM_CONV_FWD="0"))
    got = _run_recv(tmp_path, recv_programs, env)
    assert ref.keys() == got.keys()
    for k in ref:
        assert np.array_equal(got[k], ref[k]), (k, float(np.abs(got[k] - ref[k]).max()))


@pytest.mark.parametrize("isa", isa_params(compiled=True))
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_conv_fwd_block_kernels_native(tmp_path, precision, isa):
    """Every fwd_block shape (1-10 hubs, 1-8 partners, at most 10 pairs; the three modes, and two hubs on one
    accumulator row) bit for bit against the previous forward loops and to rounding against a long-double
    reference, for channel counts with whole vectors, an odd vector and a scalar tail. Compiled with the flags of
    each ISA build; a build this CPU or compiler does not support is skipped."""
    exe = build_native(tmp_path, "conv_fwd_block_test.cpp", isa,
                       [*(["-DTM_CPU_F32"] if precision == "fp32" else []), f"-I{ROOT / 'cpp/src/cpu'}"])
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "25 shapes, 0 failures" in result.stdout, result.stdout


@pytest.mark.parametrize("isa", isa_params(compiled=True))
def test_cpu_sph_parity_native(tmp_path, isa):
    """The engine's harmonics of the exactly negated unit vector are (-1)^l times the edge's, bit for bit, and
    a CG-weighted sum of them (pair_T) is 0 - T, in float64 and float32, compiled with the flags of each ISA build
    (v3/v4: FMA contraction). Random directions, axis-aligned ones (zero components) and tiny components."""
    exe = build_native(tmp_path, "sph_parity_test.cpp", isa)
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
    one = (precision,)
    ref_all = _run(tmp_path, NAMES, "cuda", dict(env, TM_CONV_FUSE="0"), drop=["residual"], precisions=one)
    # opt-in on CUDA (TM_CONV_FUSE=1)
    got = _run(tmp_path, NAMES, "cuda", dict(env, TM_CONV_FUSE="1"), drop=["residual"], precisions=one)
    _close(got, ref_all)
    if precision == "fp64":
        for k in ref_all:  # asymmetric list: the fused kernel skipped its extra work and the sender kernel ran
            if "/drop/" in k:
                assert np.array_equal(got[k], ref_all[k]), k
    ref = {k: v for k, v in ref_all.items() if "/sym/" in k}
    # graph replay of the fused kernels (the symmetry check runs before capture)
    _close(_run(tmp_path, NAMES, "cuda", {"TM_CONV_FUSE": "1", "TM_GRAPH": "1"}, precisions=one), ref)
    # three channels per thread
    _close(_run(tmp_path, NAMES, "cuda", {"TM_CONV_FUSE": "1", "TM_RECV_CPT": "3", "TM_SEND_CPT": "3"},
                precisions=one), ref)


SKIN_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load, Graph
from turbomace.neighbors import build_graph

out = {}
for precision in ("fp64", "fp32"):
    for name, program in NAMES:
        tm = load(program, device="cpu", precision=precision)
        at = sample_structures()[0]
        for skin in (0.0, 1.5):
            g, _, _ = build_graph([at], tm.r_max + skin, tm.species_of)
            r = np.linalg.norm(g.positions[g.receiver] - g.positions[g.sender] + g.shifts, axis=1)
            idx = np.lexsort((r < tm.r_max, g.receiver))  # per receiver: skin edges (r >= r_max) first
            G = Graph(positions=g.positions, species=g.species, system=g.system, sender=g.sender[idx],
                      receiver=g.receiver[idx], shifts=g.shifts[idx], n_systems=g.n_systems)
            res = tm.compute_graph(G, forces=True, virial=True)
            for k in ("energy", "forces", "dE_dstrain"):
                out[f"{precision}/{name}/skin{skin}/{k}"] = res[k]
np.savez(sys.argv[1], **out)
'''


def test_cpu_fused_sender_skin_pair_dependent(tmp_path):
    """A pair-dependent radial (NonLinear block, ordered element-pair inputs) must never take the
    fused pass. With skin edges (r >= r_max) checked first, a sampled weight comparison saw zero weights in both
    directions and passed wrongly (forces off by up to 13 eV/A). Also checks fusion with a skin list on a
    direction-symmetric radial. fp64 and fp32."""
    from support.ab_runner import model_file

    names = ["nonlinear", "residual"]
    res = {}
    for tag, extra in (("ref", {"TM_CONV_FUSE": "0"}), ("def", {})):
        path = tmp_path / f"skin_{tag}.npz"
        env = python_env()
        env.pop("TM_CONV_FUSE", None)
        env.update(extra)
        run_python(SKIN_SCRIPT.replace("NAMES", repr([(n, model_file(n)) for n in names])), path,
                   cwd=ROOT, env=env, timeout=1800)
        res[tag] = dict(np.load(path))
    _close(res["def"], res["ref"])
    for precision, tol in (("fp64", 1e-9), ("fp32", 2e-4)):
        for name in names:  # skin edges contribute nothing
            for k in ("energy", "forces", "dE_dstrain"):
                a, b = res["def"][f"{precision}/{name}/skin1.5/{k}"], res["def"][f"{precision}/{name}/skin0.0/{k}"]
                assert np.abs(a - b).max() <= tol * max(1.0, float(np.abs(b).max())), (precision, name, k)


# The edge-tiled forward kernel (TM_CONV_TILE) on the lists of PART_SCRIPT (a domain halo, a periodic list, a
# thinned one with a duplicated edge, moved atoms). residual, three_layers, agnesi_zbl (per-pair grids), hidden_l2_c16
# (l = 2 features: the run-time pattern kernels): spline rows read by the kernel; att: materialised weights in place;
# exact: blocked exact rows copied into the tile's scratch; hidden_l2 (8 channels: tiled in fp64, not a multiple of two
# fp32 vectors), c12 (never two whole vectors) and lmax4 (an l = 4 output block): the per-edge path. c32: whole chunks of
# two 64-byte vectors in fp32 too (in fp64 also hidden_l2_c16, while hidden_l2 keeps 32-byte vectors there).
# c5_l2: channels that are not two whole vectors at either vector width (16 or 32 bytes) in either precision, so the
# per-edge path is always reported; c12 is tiled in fp64 with 16-byte vectors and keeps the per-edge path otherwise.
TILE_CASES = [c for c in RECV_CASES if c[0] in ("residual", "hidden_l2", "att", "c12", "c5_l2", "lmax4", "exact")] + [
    ("hidden_l2_c16", dict(hidden="16x0e+16x1o+16x2e", max_ell=2), {}),
    ("c32", dict(hidden="32x0e+32x1o"), {})] + [
    (name, dict(VARIANTS[name]), {}) for name in ("three_layers", "agnesi_zbl")]


@pytest.fixture(scope="module")
def tile_programs(tmp_path_factory):
    return _export_cases(tmp_path_factory.mktemp("tile-programs"), TILE_CASES)


@pytest.mark.parametrize("isa", isa_params())
def test_cpu_conv_tile_bit_identical(tmp_path, tile_programs, isa):
    """TM_CONV_TILE: the edge-tiled forward kernel with the per-edge path's sums (TM_CONV_TILE=1) gives energy,
    forces, virial and per-atom energies byte for byte equal to the per-edge path (TM_CONV_TILE=0). Check the
    default against TM_CONV_TILE=2 for AVX2+FMA targets and the original sums elsewhere.
    - Each ISA module this machine loads,
      both precisions, 1, 4 and 16 threads, on a domain halo, a periodic list, a thinned list and moved atoms.
    - Spline rows read by the kernel (fp64 packed table, fp32 table), materialised attention weights in place, blocked
      exact radial rows copied into scratch, l = 2 features (run-time pattern kernels), three layers, per-pair grids.
    - At 4 threads also: 3 edges per tile (TM_CONV_TILE_EDGES; tiles that cross the exact radial blocks), the double
      table (TM_SPLINE_PACK=0, fp64: read by the kernel), materialised exact weights (TM_REX_BLOCK=0) and
      every edge evaluated (TM_CONV_SKIP=0), each against TM_CONV_TILE=0 under the same switch.
    - The cases that keep the per-edge path (l = 4 output blocks, channel counts that are not two whole vectors) say so
      under TM_DEBUG, and the tiled paths ran.
    - AVX-512: the kernel on 64-byte vectors (TM_CONV_TILE_ZMM=1) and on 32-byte vectors give the same bytes.
    - TM_CONV_TILE=2 (one term at a time) agrees to rounding.
    - Also covers TM_CONV_TILE=1 against 0 at 16 threads for test_numa_split_with_tiled_forward_bit_identical (#740).
    Both precisions run in one process per setting; a setting is run once (the 4-thread TM_CONV_TILE=0 and =2
    runs serve several checks). TM_CONV_TILE_ZMM=0 needs a separate check only on AVX-512."""
    features = compiled_features(isa)

    def run(precisions=BOTH, **kw):
        return _run_part(tmp_path, tile_programs, dict(kw, TM_ISA=isa, TM_DEBUG="1"), precisions=precisions)

    same = lambda a, b: a.dtype == b.dtype and a.tobytes() == b.tobytes()  # noqa: E731

    def check(got, ref, what):
        assert got.keys() == ref.keys()
        for k in ref:
            assert same(got[k], ref[k]), (what, k, float(np.abs(got[k] - ref[k]).max()))

    for threads in ("1", "4", "16"):
        ref, ref_log = run(OMP_NUM_THREADS=threads, TM_CONV_TILE="0")
        got, log = run(OMP_NUM_THREADS=threads, TM_CONV_TILE="1")
        check(got, ref, f"t{threads}")
        for p in BOTH:
            assert "conv tile:" in ref_log[p] and "tiled" not in ref_log[p], (p, ref_log[p])
            for path in ("tiled, spline rows in the kernel", "tiled, weights in place",
                         "tiled, weights evaluated or copied into scratch", "per-edge path: a block with l > 3",
                         "per-edge path: channels not a multiple of two vectors"):
                assert path in log[p], (p, path, log[p])
        default, _ = run(OMP_NUM_THREADS=threads)
        if not {"avx2", "fma"} <= features:
            check(default, ref, f"default t{threads}")
        else:  # one term at a time by default
            check(default, run(OMP_NUM_THREADS=threads, TM_CONV_TILE="2")[0], f"default t{threads}")
    extras = [(dict(TM_CONV_TILE_EDGES="3"), BOTH), (dict(TM_REX_BLOCK="0"), BOTH), (dict(TM_CONV_SKIP="0"), BOTH),
              (dict(TM_SPLINE_PACK="0"), ("fp64",))]  # the fp32 table has one layout
    for extra, precisions in extras:
        ref, _ = run(precisions, OMP_NUM_THREADS="4", TM_CONV_TILE="0",
                     **{k: v for k, v in extra.items() if k != "TM_CONV_TILE_EDGES"})
        got, log = run(precisions, OMP_NUM_THREADS="4", TM_CONV_TILE="1", **extra)
        check(got, ref, extra)
        if "TM_CONV_TILE_EDGES" not in extra:  # every weight source through scratch or in place
            for p in precisions:
                assert "tiled" in log[p], (extra, p, log[p])
    ref, _ = run(OMP_NUM_THREADS="4", TM_CONV_TILE="0")
    if isa == default_module():
        zmm_built = "avx512f" in features
        for zmm in ("0", "1") if zmm_built else ("1",):
            got, log = run(OMP_NUM_THREADS="4", TM_CONV_TILE="1", TM_CONV_TILE_ZMM=zmm)
            check(got, ref, f"TM_CONV_TILE_ZMM={zmm}")
            for p in BOTH:
                assert "tiled, spline rows in the kernel" in log[p], (zmm, p, log[p])
                # c32 (and in fp64 hidden_l2_c16) fill whole 64-byte chunks on AVX-512
                assert ("(64-byte vectors)" in log[p]) == (zmm == "1" and zmm_built), (zmm, p, log[p])
    fused, log = run(OMP_NUM_THREADS="4", TM_CONV_TILE="2")
    for p in BOTH:
        assert "tiled, spline rows in the kernel" in log[p], (p, log[p])
        # the other summation order ran
        assert any(not np.array_equal(fused[k], ref[k]) for k in ref if k.startswith(p + "/")), p
    _close(fused, ref)
