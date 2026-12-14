"""The CPU engine's domain-decomposition halo (Engine.set_halo; used by the LAMMPS pair style on the CPU), with
the ghost rows sorted last and skipped by the row-local ops after the first layer.

One domain holding a whole periodic cell: the periodic images within the cutoff become explicit ghost atoms (no
shifts), only owned atoms receive edges, and before every interaction layer after the first the ghosts' layer
inputs come from their owners through the halo (here a copy, as the LAMMPS library does for images of a rank's
own atoms); their gradients go back after the layer's backward. Energy, forces (ghost forces added to their
owners) and virial must equal the same engine on the periodic graph. Runs without a GPU or LAMMPS."""

import os

import numpy as np
import pytest

from support.halo_helpers import _cell, _graphs

from turbomace import _isa
from turbomace.lowering import lower

pytestmark = []


def _engine(program, precision):
    cls = _isa.cpu.Engine if precision == "fp64" else _isa.cpu.EngineF32
    eng, _ = lower(program, engine_cls=cls)
    return eng


def _run(eng, g, version):
    N = g["N"]
    energy = np.zeros(1)
    forces = np.zeros((N, 3))
    virial = np.zeros((1, 3, 3))
    node_e = np.zeros(N)
    eng.compute(g["pos"], g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                version, True, True, energy, forces, virial, node_e)
    return energy, forces, virial, node_e


# density: edge_sum and node_div; agnesi_zbl: zbl; nonlinear: nl_gate; att: edge_mlp's sender term; one_layer: no
# exchange at all
@pytest.mark.parametrize("name,precision", [("density", "fp64"), ("agnesi_zbl", "fp64"), ("nonlinear", "fp64"),
                                            ("att", "fp64"), ("one_layer", "fp64"), ("att", "fp32")])
def test_cpu_halo_matches_periodic(name, precision, variant_cases):
    from turbomace.model import TurboMACE

    prog, _ = variant_cases(name)[0]
    tm = TurboMACE(prog, device="cpu", precision=precision)
    atoms = _cell()
    periodic, dom = _graphs(atoms, tm.r_max, tm.species_of)
    ref_e, ref_f, ref_v, ref_ne = _run(_engine(prog, precision), periodic, 1)

    eng = _engine(prog, precision)
    calls = []

    def exchange(reverse, cols, send, recv):  # every peer's rows are images of own rows: send layout = recv layout
        calls.append((reverse, cols))
        recv[:] = send

    max_cols = 7  # small chunks: exercises the column chunking
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], max_cols, exchange)
    _, f, v, ne = _run(eng, dom, 1)
    skip = os.environ.get("TM_SKIP_GHOSTS", "1") != "0"
    assert eng.owned_rows == (dom["n_own"] if skip else -1)  # ghosts sorted last and skipped after the first layer
    eng.clear_halo()
    n = dom["n_own"]
    e_own = ne[:n].sum()
    f_own = f[:n].copy()
    np.add.at(f_own, dom["owner"], f[n:])
    tol = 1e-10 if precision == "fp64" else 2e-5
    scale_e = max(1.0, abs(float(ref_e[0])))
    assert abs(e_own - float(ref_e[0])) <= tol * scale_e, (e_own, ref_e)
    np.testing.assert_allclose(ne[:n], ref_ne, atol=tol * max(1.0, np.abs(ref_ne).max()))
    np.testing.assert_allclose(f_own, ref_f, atol=tol * max(1.0, np.abs(ref_f).max()))
    np.testing.assert_allclose(v, ref_v, atol=tol * max(1.0, np.abs(ref_v).max()))
    n_layers = sum(1 for o in prog.ops if o.op == "conv")
    if n_layers > 1:  # forward and reverse, in column chunks of at most max_cols
        assert {r for r, _ in calls} == {0, 1} and max(c for _, c in calls) <= max_cols
    else:
        assert not calls


_SWITCH_CASES = {  # name: (environment, thread counts); "1" is each switch's default, so it is left unset
    "serial": ({"TM_HALO_PAR": "0", "TM_HALO_OVW": "0"}, (1, 4, 16)),
    "new": ({}, (1, 4, 16)),
    "par_only": ({"TM_HALO_OVW": "0"}, (4,)),
    "ovw_only": ({"TM_HALO_PAR": "0"}, (4,)),
}
HALO_MODELS = ["residual", "att", "density", "three_layers"]
GHOST_MODELS = ["residual", "three_layers"]
GHOST_RUNS = [({"TM_HALO_OVW": "0"}, 4), ({}, 4)]  # the ghost-edge test's settings: these children run its graph too
_DIGESTS = {}


@pytest.fixture(scope="module")
def halo_programs(tmp_path_factory, variant_cases):
    directory = tmp_path_factory.mktemp("halo-programs")
    out = []
    for name in HALO_MODELS:
        prog, _ = variant_cases(name)[0]
        path = str(directory / f"{name}.tmace")
        prog.save(path)
        out.append((name, path))
    return out


def _digests(programs, env, threads, model_threads=None, precisions=("fp64", "fp32")):
    """support/halo_digest.py on ``programs`` at ``precisions`` in one fresh process: OMP_NUM_THREADS=threads and
    ``env`` over the inherited environment without the halo switches; ``model_threads``: the models' own thread count.
    {"<name>/<precision>[/ghost_edge]": digest}; made once per worker process."""
    import json
    import subprocess
    import sys

    key = (tuple(sorted(env.items())), threads, model_threads, tuple(n for n, _ in programs), tuple(precisions))
    if key not in _DIGESTS:
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "support",
                              "halo_digest.py")
        e = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
        for k in ("TM_HALO_PAR", "TM_HALO_OVW", "TM_SKIP_GHOSTS", "TM_DIGEST_THREADS"):
            e.pop(k, None)
        e.update(env)
        if model_threads:
            e["TM_DIGEST_THREADS"] = str(model_threads)
        ghost = GHOST_MODELS if (env, threads) in GHOST_RUNS and not model_threads else []
        spec = dict(models=programs, precisions=list(precisions), ghost_edge=ghost)
        r = subprocess.run([sys.executable, script, json.dumps(spec)], capture_output=True, text=True, env=e,
                           timeout=1800)
        assert r.returncode == 0, r.stderr[-3000:]
        _DIGESTS[key] = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("DIGEST "))[7:])
    return _DIGESTS[key]


def test_cpu_halo_switches_byte_identical(halo_programs):
    """The parallel halo exchange (TM_HALO_PAR) and first-writer overwrite under a halo (TM_HALO_OVW) give
    the same bytes as the serial exchange with every gradient zeroed, at 1, 4 and 16 threads, each switch alone
    and both, also without skipped ghosts (TM_SKIP_GHOSTS=0); each run starts from an arena a larger call left
    stale, so a gradient row that is neither written nor zeroed shows. Every run also matches the periodic graph.
    The thread counts must agree with each other wherever the serial path's do. residual, att, density and
    three_layers, fp64 and fp32: every model and precision of a setting in one process."""
    for skip in ("1", "0"):
        cases = _SWITCH_CASES if skip == "1" else {k: (v[0], (4,)) for k, v in _SWITCH_CASES.items()}
        shas = {}
        for case, (env, threads) in cases.items():
            for t in threads:
                ds = _digests(halo_programs, dict(env, **({} if skip == "1" else {"TM_SKIP_GHOSTS": "0"})), t)
                for name in HALO_MODELS:
                    for precision, tol in (("fp64", 1e-10), ("fp32", 2e-5)):
                        d = ds[f"{name}/{precision}"]
                        assert (d["owned_rows"] >= 0) == (skip == "1"), d
                        scale = max(1.0, d["fmax"])
                        assert d["dev"]["forces"] <= tol * scale and d["dev"]["virial"] <= tol * scale, \
                            (name, precision, case, t, d)
                        shas.setdefault((name, precision), {})[(case, t)] = d["sha"]
        for (name, precision), by_run in shas.items():
            where = (name, precision, skip)
            for t in {t for _, t in by_run}:  # every switch setting gives the serial path's bytes at each thread count
                assert len({s for (c, tt), s in by_run.items() if tt == t}) == 1, (where, t, by_run)
            # and is as thread-independent as the serial path (under TM_ISA=base the att model's serial path already
            # differs between 1 and more threads, measured on main's code, so that is not asserted)
            if len({s for (c, _), s in by_run.items() if c == "serial"}) == 1:
                assert len(set(by_run.values())) == 1, (where, by_run)


def test_cpu_halo_model_num_threads(halo_programs):
    """A model given its own thread count (TurboMACE.num_threads) in a process started with
    OMP_NUM_THREADS=1 runs the halo call, including the parallel halo exchange, with that many threads and gives
    the bytes of a process started with OMP_NUM_THREADS equal to it. The OMP_NUM_THREADS=1 and =4 runs are the
    switch test's default ones; fp64 and fp32. The num_threads run is three_layers alone, one process per precision:
    the threads are counted per process, and a team an earlier call grew would hide a call that ignored num_threads."""
    if not os.path.isdir("/proc/self/task"):
        pytest.skip("counts threads through /proc/self/task (Linux)")
    one, four = _digests(halo_programs, {}, 1), _digests(halo_programs, {}, 4)
    alone = [(n, path) for n, path in halo_programs if n == "three_layers"]
    for precision in ("fp64", "fp32"):
        model4 = _digests(alone, {}, 1, model_threads=4, precisions=(precision,))
        key = f"three_layers/{precision}"
        assert model4[key]["sha"] == four[key]["sha"], (model4[key], four[key])
        # the team grew to 4 threads
        assert model4[key]["tasks"] >= one[key]["tasks"] + 3, (model4[key]["tasks"], one[key]["tasks"])


def test_cpu_halo_ghost_receiver_falls_back(halo_programs):
    """A ghost row that receives an edge breaks the owned-receivers assumption of TM_HALO_OVW (the conv's backward
    would read a gradient row the overwrite leaves unwritten). The engine then zeroes every gradient for that graph,
    so the default gives TM_HALO_OVW=0's bytes from a stale arena, and records a notice. residual and three_layers,
    fp64 and fp32, in the switch test's 4-thread children of the two settings."""
    (old_env, t_old), (new_env, t_new) = GHOST_RUNS
    old_all, new_all = _digests(halo_programs, old_env, t_old), _digests(halo_programs, new_env, t_new)
    for name in GHOST_MODELS:
        for precision in ("fp64", "fp32"):
            key = f"{name}/{precision}/ghost_edge"
            old, new = old_all[key], new_all[key]
            assert old["owned_rows"] >= 0 and new["owned_rows"] >= 0
            assert new["sha"] == old["sha"], key
            assert any("ghost row of the domain halo receives edges" in n for n in new["notices"]), new["notices"]
            assert not any("ghost row" in n for n in old["notices"]), old["notices"]


def test_cpu_halo_rejects_bad_rows(variant_cases):
    from turbomace.model import TurboMACE

    prog, _ = variant_cases()[0]
    tm = TurboMACE(prog, device="cpu")
    atoms = _cell()
    _, dom = _graphs(atoms, tm.r_max, tm.species_of)
    eng = _engine(prog, "fp64")
    bad = dom["recv_rows"].copy()
    bad[0] = dom["N"] + 5
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], bad, 0, lambda *a: None)
    with pytest.raises((IndexError, RuntimeError, ValueError)):
        _run(eng, dom, 1)
    with pytest.raises(ValueError):
        eng.set_halo([0, 2], dom["send_rows"], [0], dom["recv_rows"], 0, lambda *a: None)


def test_cpu_halo_keeps_prepared_graph(variant_cases):
    """A graph prepared under a halo survives clear_halo and the same halo set again (the Python domain driver
    installs its halo for each call, #577), with the results of the edge-array path; without a halo, or under other
    receive rows, compute refuses it."""
    import torch
    from turbomace.model import TurboMACE

    prog, _ = variant_cases("att")[0]
    tm = TurboMACE(prog, device="cpu", precision="fp64")
    atoms = _cell()
    _, dom = _graphs(atoms, tm.r_max, tm.species_of)

    def exchange(reverse, cols, send, recv):  # every peer's rows are images of own rows: send layout = recv layout
        recv[:] = send

    halo = (dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 0, exchange)
    ref = _engine(prog, "fp64")
    ref.set_halo(*halo)
    _, ref_f, ref_v, ref_ne = _run(ref, dom, 1)

    N, E = dom["N"], len(dom["sender"])
    species = torch.from_numpy(np.ascontiguousarray(dom["species"]))
    system = torch.zeros(N, dtype=torch.int32)
    tm.engine.set_halo(*halo)
    tm.prepare_graph(species, system, torch.from_numpy(dom["sender"]), torch.from_numpy(dom["receiver"]),
                     torch.zeros((E, 3), dtype=torch.int32), 1, 7)
    tm.engine.clear_halo()
    pos = torch.from_numpy(np.ascontiguousarray(dom["pos"]))
    cells = torch.as_tensor(atoms.cell.array, dtype=torch.float64)[None].contiguous()

    def call():
        return tm.compute_torch(pos, species, system, None, None, None, 1, 7, node_energy=True, cells=cells)

    for _ in range(2):  # the same halo for each call: the prepared graph holds
        tm.engine.set_halo(*halo)
        try:
            res = call()
        finally:
            tm.engine.clear_halo()
        np.testing.assert_allclose(res["node_energy"].numpy(), ref_ne, rtol=0, atol=1e-12 * np.abs(ref_ne).max())
        np.testing.assert_allclose(res["forces"].numpy(), ref_f, rtol=0, atol=1e-12 * np.abs(ref_f).max())
        np.testing.assert_allclose(res["dE_dstrain"].numpy().reshape(3, 3), ref_v.reshape(3, 3), rtol=0,
                                   atol=1e-12 * np.abs(ref_v).max())
    if os.environ.get("TM_SKIP_GHOSTS", "1") != "0":  # the graph sorted the ghosts last: it needs its halo
        with pytest.raises(ValueError):
            call()
        tm.engine.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"][::-1].copy(), 0, exchange)
        with pytest.raises(ValueError):  # other receive rows: the graph was dropped
            call()
        tm.engine.clear_halo()
