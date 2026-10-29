"""C++ CPU engine vs mace-torch, exact-MLP and spline radial modes."""

import numpy as np
import pytest

from helpers import (FEATURES, assert_spline_tables_used, load_spline_for_accuracy,
                     make_model, mace_oracle, sample_structures)
from test_export_reference import ENERGY_ONLY, VARIANTS
from turbomace.reference.executor import compute as ref_compute
from turbomace import Graph, load
from turbomace.export.mace_export import export_model


def engine_on_oracle_graph(tm, o, version=-1):
    snd, rcv = o["edge_index"]
    cell = o["cell"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], cell[o["batch"][snd]])
    g = Graph(positions=o["positions"], species=o["species"].astype(np.int32),
              system=o["batch"].astype(np.int32), sender=snd.astype(np.int32),
              receiver=rcv.astype(np.int32), shifts=shifts, n_systems=o["n_systems"],
              version=version)
    res = tm.compute_graph(g, features=o.get("features"))
    vol = np.abs(np.linalg.det(cell))
    res["stress"] = res["dE_dstrain"] / vol[:, None, None]
    return res


def check(o, r, tol_e, tol_f, tol_s):
    n_atoms = np.bincount(o["batch"])
    # absolute tolerances, scaled up only for models with huge outputs
    tol_e *= max(1.0, np.abs(o["energy"] / n_atoms).max())
    tol_f *= max(1.0, np.abs(o["forces"]).max())
    tol_s *= max(1.0, np.abs(o["stress"][:2]).max())
    de = np.abs((o["energy"] - r["energy"]) / n_atoms).max()
    df = np.abs(o["forces"] - r["forces"]).max()
    ds = np.abs(o["stress"][:2] - r["stress"][:2]).max()
    assert de < tol_e and df < tol_f and ds < tol_s, (de, df, ds)
    return de, df, ds


@pytest.mark.parametrize("name", list(VARIANTS))
def test_engine_exact(name):
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None]):
        prog = export_model(model, head=head)
        tm = load(prog, radial="exact")
        feats = FEATURES if kw.get("embedding") else None
        o = mace_oracle(model, sample_structures(), head=head, features=feats)
        if name in ENERGY_ONLY:  # mace-torch forces are wrong here: use the FD-checked reference
            ref = ref_compute(prog, o["positions"], o["species"], o["edge_index"],
                              o["unit_shifts"], o["cell"], o["batch"], o["n_systems"])
            o = dict(o, forces=ref["forces"], stress=ref["stress"])
        check(o, engine_on_oracle_graph(tm, o), 1e-10, 1e-9, 1e-10)


@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "no_apply_cutoff",
                                  "three_layers", "nonlinear", "nonlinear_mixed",
                                  "gaussian_basis", "soft_transform", "att", "att_mixed",
                                  "embedding"])
def test_engine_spline(name):
    model = make_model(**VARIANTS[name])
    tm = load_spline_for_accuracy(export_model(model))
    o = mace_oracle(model, sample_structures(),
                    features=FEATURES if VARIANTS[name].get("embedding") else None)
    de, df, ds = check(o, engine_on_oracle_graph(tm, o), 1e-6, 1e-5, 1e-6)
    assert_spline_tables_used(tm)
    assert tm.spline_error <= 1e-10


def test_graph_cache_reuse():
    model = make_model()
    tm = load(export_model(model), radial="exact")
    o = mace_oracle(model, sample_structures())
    r1 = engine_on_oracle_graph(tm, o, version=7)
    r2 = engine_on_oracle_graph(tm, o, version=7)  # cached graph metadata
    assert np.array_equal(r1["forces"], r2["forces"])  # bitwise deterministic
    assert np.array_equal(r1["energy"], r2["energy"])
