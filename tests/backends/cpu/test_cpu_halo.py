"""The CPU engine's domain-decomposition halo (#40, Engine.set_halo; used by the LAMMPS pair style on the CPU), with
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
