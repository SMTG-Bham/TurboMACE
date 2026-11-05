"""Numerical parity of every TurboMACE execution path with mace-torch, the reference implementation.

Each test evaluates the same structures with mace-torch (float64) and with TurboMACE on one execution path
(precision, radial mode, engine switch, decomposition or front end) and checks energy per atom, forces,
stress and, where the path returns them, per-atom energies. Paths that only rearrange the same arithmetic are
also compared with the engine's default path, so a path error cannot hide behind the spline error that both
share. The measured errors, the tolerances and where each error comes from are tabulated in
``docs/workflow/accuracy.md``.

Every comparison appends one JSON line to ``build/parity/errors.jsonl`` (``TM_PARITY_LOG`` overrides the path).
``TM_PARITY_MEASURE=1`` records without asserting (to re-measure after an engine change; then update the table).

Optional inputs (skipped when absent):

- ``TM_MACE_OFF_DIR``: directory with ``MACE-OFF23_small.model`` / ``MACE-OFF23_medium.model``;
- ``TM_OMAT_MODEL``: the mace-torch MACE-OMAT-0 medium checkpoint;
- ``TM_LAMMPS_PLUGIN`` and ``TM_LAMMPS_RUN`` (and ``TM_LAMMPS_KK_PLUGIN``, ``TM_LAMMPS_KK_RUN`` for
  ``turbomace/kk``): as for ``tests/test_lammps.py``.
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mace", reason="needs mace-torch (the reference)")

from turbomace import _core  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG = Path(os.environ.get("TM_PARITY_LOG", ROOT / "build" / "parity" / "errors.jsonl"))
MEASURE = os.environ.get("TM_PARITY_MEASURE", "") not in ("", "0")
OFF_DIR = os.environ.get("TM_MACE_OFF_DIR", "")
OMAT = os.environ.get("TM_OMAT_MODEL", "")

# Tolerances on error / max(1, largest reference magnitude), i.e. absolute for outputs of order one:
# E in eV/atom, F in eV/A, S (stress) in eV/A^3, NE (per-atom energy) in eV. Each is 3-5 times the largest
# error measured on an A100 over the models of that test (docs/workflow/accuracy.md explains every one).
# "key|model" overrides a key for one model: the randomised synthetic Att model has outputs of order 1e5 eV
# and cancellations that amplify float rounding about tenfold.
# "path/..." tolerances compare a path with the same engine's default path, relative to the largest magnitude.
TOL = {
    # exact radial MLP: rounding and summation order only
    "cpu/fp64/exact": dict(E=1e-13, F=1e-13, S=1e-13, NE=1e-13),
    # radial spline tables, default spline_tol=1e-7 (CPU, CUDA, LAMMPS)
    "cpu/fp64/spline1e-7": dict(E=5e-10, F=6e-7, S=1e-7, NE=5e-9),
    "cuda/fp64/spline1e-7": dict(E=5e-10, F=6e-7, S=1e-7, NE=5e-9),
    # tight tables: the remaining spline error is near the fp64 floor (engine-path and decomposition tests)
    "cpu/fp64/spline1e-10": dict(E=5e-13, F=1e-9, S=1e-10, NE=5e-13),
    "cuda/fp64/spline1e-10": dict(E=5e-13, F=1e-9, S=1e-10, NE=5e-13),
    # att: since #23 the first attention block's radial MLP (a function of r and the two species) is splined like
    # any other radial; the randomised model's cancellations amplify the spline error (measured 1e-7: E 5.3e-9,
    # F 3.1e-7, S 3.6e-7, NE 7.0e-9; 1e-10: S 3.1e-10, NE 3.7e-13, relative to outputs of order 1e5)
    "cpu/fp64/spline1e-7|att": dict(E=2e-8, F=1e-6, S=1.2e-6, NE=2.5e-8),
    "cuda/fp64/spline1e-7|att": dict(E=2e-8, F=1e-6, S=1.2e-6, NE=2.5e-8),
    # the first attention block is an element-pair spline radial since #23 (TM_ATT_PAIR; TM_ATT_PAIR=0 meets the
    # old 5e-13 / 1.5e-12): measured E 5.9e-13, NE 1.75e-12
    "cpu/fp64/spline1e-10|att": dict(E=1e-12, F=1e-9, S=1e-9, NE=3e-12),
    "cuda/fp64/spline1e-10|att": dict(E=1e-12, F=1e-9, S=1e-9, NE=3e-12),
    # float32 features and float spline coefficients
    "cpu/fp32/exact": dict(E=1e-6, F=5e-6, S=1e-6, NE=3e-6),
    "cpu/fp32/spline1e-7": dict(E=1e-6, F=5e-6, S=1e-6, NE=3e-6),
    "cuda/fp32/spline1e-7": dict(E=1e-6, F=5e-6, S=1e-6, NE=3e-6),
    "cpu/fp32/exact|att": dict(E=1e-5, F=5e-6, S=1e-5, NE=2e-5),
    "cpu/fp32/spline1e-7|att": dict(E=1e-5, F=5e-6, S=1e-5, NE=2e-5),
    "cuda/fp32/spline1e-7|att": dict(E=1e-5, F=5e-6, S=1e-5, NE=2e-5),
    # TF32 tensor-core GEMMs (10-bit mantissa)
    "cuda/fp32/tf32": dict(E=5e-4, F=2e-3, S=1e-4, NE=2e-3),
    "cuda/fp32/tf32|att": dict(E=1e-1, F=3e-2, S=1e-2, NE=1e-1),
    # another path of the same engine against its default path
    "path/fp64": 5e-15,
    # att: since #23 its conv runs the NVRTC kernels for materialised weights, so TM_JIT=0 changes the summation
    # order of the attention conv too; its cancellations amplify that (7.8e-15 measured on node energies)
    "path/fp64|att": 3e-14,
    "path/fp32": 2e-6,
    "path/fp32|att": 2e-5,
    # agnesi_zbl's fp32 forces carry about 1.4e-6 rounding error per path, and a path rounds independently of the
    # default one when cuBLAS picks other GEMM kernels for its shapes (split-K depends on the SM count): the gap
    # reaches 2.3e-6 on an RTX 4080 SUPER, with neither path further from fp64 than the default
    "path/fp32|agnesi_zbl": 5e-6,
    "path/tf32": 2e-3,
    "path/tf32|att": 1e-1,
}


def T(key, model=""):
    """The tolerance of ``key``, or its override for ``model``."""
    return TOL.get(f"{key}|{model}", TOL[key])


# ----------------------------------------------------------------------------------------------- reference

def mace_reference(model, atoms_list, device="cpu", head=None):
    """Energies, forces, stresses and per-atom energies of a batch from mace-torch in float64."""
    import torch
    from mace import data as mdata
    from mace.tools import torch_geometric, utils

    torch.set_default_dtype(torch.float64)
    model = model.double().to(device).eval()
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    heads = list(getattr(model, "heads", None) or ["Default"])
    data = []
    for at in atoms_list:
        cfg = mdata.config_from_atoms(at)
        cfg.head = head or heads[0]
        data.append(mdata.AtomicData.from_config(cfg, z_table=z_table, cutoff=float(model.r_max), heads=heads))
    batch = torch_geometric.batch.Batch.from_data_list(data).to(device)
    out = model(batch.to_dict(), compute_force=True, compute_stress=True, training=False)
    n = np.array([len(a) for a in atoms_list])
    return {
        "energy": out["energy"].detach().cpu().numpy(),
        "forces": out["forces"].detach().cpu().numpy(),
        "stress": out["stress"].detach().cpu().numpy().reshape(-1, 3, 3),
        "node_energy": out["node_energy"].detach().cpu().numpy(),
        "n_atoms": n,
        "periodic": np.array([bool(np.all(a.pbc)) for a in atoms_list]),
    }


def _errors(ref, got):
    """Per quantity: the max abs error ``X``, relative to the largest reference magnitude ``X_rel``, and the
    checked value ``X_chk`` = abs error / max(1, largest magnitude) (absolute for outputs of order one, relative
    for the large outputs of randomised synthetic models). Stress over fully periodic systems only."""
    n, per = ref["n_atoms"], ref["periodic"]
    out = {}

    def put(q, err, scale):
        out[q] = float(err)
        out[q + "_rel"] = float(err / max(scale, 1e-300))
        out[q + "_chk"] = float(err / max(scale, 1.0))

    e_got = np.atleast_1d(np.asarray(got["energy"], dtype=np.float64))
    put("E", (np.abs(e_got - ref["energy"]) / n).max(), np.abs(ref["energy"] / n).max())
    if "forces" in got:
        put("F", np.abs(np.asarray(got["forces"]) - ref["forces"]).max(), np.abs(ref["forces"]).max())
    if "stress" in got and per.any():
        s_got = np.asarray(got["stress"]).reshape(-1, 3, 3)
        put("S", np.abs(s_got[per] - ref["stress"][per]).max(), np.abs(ref["stress"][per]).max())
    if "node_energy" in got:
        put("NE", np.abs(np.asarray(got["node_energy"]) - ref["node_energy"]).max(),
            np.abs(ref["node_energy"]).max())
    return out


def _record(feature, precision, model, against, err, tol):
    row = dict(feature=feature, precision=precision, model=model, against=against, tol=tol,
               **{k: v for k, v in err.items()})
    print("PARITY " + json.dumps(row))
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def check_mace(feature, precision, model, ref, got, tol, absolute=False):
    """Compare a TurboMACE result with mace-torch; ``tol`` maps E/F/S/NE to tolerances on ``X_chk`` (on the
    absolute error ``X`` with ``absolute``, for real models whose energies per atom are far from one)."""
    err = _errors(ref, got)
    _record(feature, precision, model, "mace-torch", err, tol)
    if MEASURE:
        return err
    suffix = "" if absolute else "_chk"
    bad = {k: (err[k + suffix], tol[k]) for k in tol if k in err and not err[k + suffix] <= tol[k]}
    assert not bad, f"{feature} {precision} {model}: error above tolerance {bad}"
    return err


def check_path(feature, precision, model, base, got, rel=None, exact=False):
    """Compare a path with the same engine's default path: equal bits (``exact``) or relative ``rel``."""
    rel = T(f"path/{precision}", model) if rel is None else rel
    err = {}
    for k in ("energy", "forces", "stress", "node_energy"):
        if k in base and k in got:
            a, b = np.asarray(base[k], dtype=np.float64), np.asarray(got[k], dtype=np.float64)
            err[k] = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))
    _record(feature, precision, model, "default path", err, 0.0 if exact else rel)
    if MEASURE:
        return err
    if exact:
        diff = [k for k in err if not np.array_equal(np.asarray(base[k]), np.asarray(got[k]))]
        assert not diff, f"{feature} {precision} {model}: not bit-identical to the default path in {diff} {err}"
    else:
        bad = {k: v for k, v in err.items() if not v <= rel}
        assert not bad, f"{feature} {precision} {model}: differs from the default path {bad} (tol {rel})"
    return err


# ---------------------------------------------------------------------------------------------- fixtures

def _need_cuda():
    import torch

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")


def _batch():
    """Three systems, H/C/O: a rattled strained periodic diamond cell (16 atoms), a triclinic cell shorter than
    the cutoff (periodic self-images) and a molecule with an isolated atom (non-periodic)."""
    from helpers import sample_structures

    return sample_structures()


def _large_batch():
    """134 atoms: 128-atom rattled periodic H/C/O cell plus the triclinic cell and the molecule (enough rows
    for several receiver tiles; TurboMACE.compute uses the GPU neighbour list from 128 atoms)."""
    from helpers import sample_structures

    d, t, m = sample_structures()
    big = d * (2, 2, 2)
    big.rattle(0.05, seed=11)
    return [big, t, m]


SYN = {
    "residual": {},
    "three_layers": dict(num_interactions=3),
    "agnesi_zbl": dict(distance_transform="Agnesi", pair_repulsion=True),
    "att": dict(block="RealAgnosticAttResidualInteractionBlock",
                first_block="RealAgnosticAttResidualInteractionBlock"),
}


@pytest.fixture(scope="module")
def synthetic():
    """``get(name, which)``: (program, mace reference) of a synthetic model on the small or large batch."""
    from functools import cache

    from helpers import make_model
    from turbomace.export.mace_export import export_model

    @cache
    def model(name):
        m = make_model(**SYN[name])
        return m, export_model(m)

    @cache
    def get(name, which="small"):
        m, prog = model(name)
        atoms = _batch() if which == "small" else _large_batch()
        return prog, atoms, mace_reference(m, atoms)

    return get


def assert_spline_tables_used(tm):
    from helpers import assert_spline_tables_used as check

    check(tm)


def _tm(prog, device, precision, spline_tol=1e-7, radial="spline"):
    from turbomace import load

    return load(prog, device=device, precision=precision, radial=radial, spline_tol=spline_tol)


def _run(tm, atoms):
    return tm.compute(atoms, node_energy=True)


# ------------------------------------------------------------------------------- precision and radial mode

@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "att"])
@pytest.mark.parametrize("precision,radial,spline_tol", [
    ("fp64", "exact", 1e-7), ("fp64", "spline", 1e-7), ("fp64", "spline", 1e-10),
    ("fp32", "exact", 1e-7), ("fp32", "spline", 1e-7)])
def test_cpu_engine(synthetic, name, precision, radial, spline_tol):
    """CPU engine: exact radial MLP (only rounding and summation order differ from mace-torch) and the radial
    spline tables at the default and a tight tolerance (the interpolation error of the radial basis)."""
    prog, atoms, ref = synthetic(name)
    tm = _tm(prog, "cpu", precision, spline_tol, radial)
    if radial == "spline" and spline_tol < 1e-8:
        tm.engine.set_options(True, spline_tol, 1536 << 20)
    key = f"cpu/{precision}/{radial}" if radial == "exact" else f"cpu/{precision}/spline{spline_tol:.0e}"
    key = key.replace("e-07", "e-7")
    got = _run(tm, atoms)
    if radial == "spline":
        assert_spline_tables_used(tm)
    check_mace(key, precision, name, ref, got, T(key, name))


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "att"])
@pytest.mark.parametrize("precision,spline_tol", [("fp64", 1e-7), ("fp64", 1e-10), ("fp32", 1e-7)])
def test_cuda_engine(synthetic, name, precision, spline_tol):
    """CUDA engine, default path (splines only: CUDA has no exact radial mode)."""
    _need_cuda()
    prog, atoms, ref = synthetic(name)
    tm = _tm(prog, "cuda", precision, spline_tol)
    key = f"cuda/{precision}/spline{spline_tol:.0e}".replace("e-07", "e-7")
    check_mace(key, precision, name, ref, _run(tm, atoms), T(key, name))


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tf32(synthetic, name, precision):
    """TF32 tensor-core GEMMs (10-bit mantissa inputs) in the float32 engine; no effect in float64."""
    _need_cuda()
    prog, atoms, ref = synthetic(name, "large")
    tm = _tm(prog, "cuda", precision)
    base = _run(tm, atoms)
    tm.engine.tf32 = True
    assert tm.engine.tf32
    got = _run(tm, atoms)
    if precision == "fp64":
        check_path("tf32", precision, name, base, got, exact=True)
        check_mace("cuda/fp64/spline1e-7", precision, name, ref, got, T("cuda/fp64/spline1e-7", name))
    else:
        check_path("tf32", precision, name, base, got, rel=T("path/tf32", name))
        check_mace("cuda/fp32/tf32", precision, name, ref, got, T("cuda/fp32/tf32", name))


# ---------------------------------------------------------------------------------- engine execution paths

def _cuda_case(synthetic, name, precision):
    """Large batch on CUDA; fp64 with tight splines so a path error is not hidden by the spline error."""
    prog, atoms, ref = synthetic(name, "large")
    tol = 1e-10 if precision == "fp64" else 1e-7
    tm = _tm(prog, "cuda", precision, tol)
    key = f"cuda/{precision}/spline{tol:.0e}".replace("e-07", "e-7")
    return tm, atoms, ref, T(key, name)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "three_layers", "agnesi_zbl", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_receiver_tiling(synthetic, name, precision):
    """Receiver tiles (tile_rows), keep vs replay of the tiles' backward reads, layer checkpointing, and
    edge geometry per tile or graph-sized (tile_geometry). Same arithmetic per receiver, so tiled results
    equal the untiled ones up to summation order of the sender pass."""
    _need_cuda()
    tm, atoms, ref, tol = _cuda_case(synthetic, name, precision)
    e = tm.engine
    base = _run(tm, atoms)
    check_mace("untiled", precision, name, ref, base, tol)
    for rows in (7, 40):
        for ckpt in (False, True):
            for keep in (0, 1):
                for geo in (0, 1):
                    e.tile_rows, e.checkpointing, e.keep_tiles, e.tile_geometry = rows, ckpt, keep, geo
                    got = _run(tm, atoms)
                    feat = f"tile_rows={rows} checkpointing={int(ckpt)} keep_tiles={keep} tile_geometry={geo}"
                    check_mace(feat, precision, name, ref, got, tol)
                    check_path(feat, precision, name, base, got)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "three_layers"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_checkpointing_untiled(synthetic, name, precision):
    """Layer checkpointing without tiles replays the same pure ops: bit-identical to keeping them."""
    _need_cuda()
    tm, atoms, ref, tol = _cuda_case(synthetic, name, precision)
    base = _run(tm, atoms)
    tm.engine.checkpointing = True
    got = _run(tm, atoms)
    check_mace("checkpointing (untiled)", precision, name, ref, got, tol)
    check_path("checkpointing (untiled)", precision, name, base, got, exact=True)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tile_tradeoff_switches(synthetic, precision):
    """Lazy tile sender lists, keeping narrow values, recomputing layer inputs and the per-system virial sums
    (node_virial) of tiled runs: only the virial changes summation order."""
    _need_cuda()
    import itertools

    tm, atoms, ref, tol = _cuda_case(synthetic, "three_layers", precision)
    base = _run(tm, atoms)
    e = tm.engine
    e.tile_rows, e.checkpointing, e.keep_tiles, e.tile_geometry = 7, True, 0, 1
    for lazy, narrow, rec, nv in itertools.product((0, 1), (0, 64), (False, True), (0, 1)):
        e.lazy_tile_lists, e.keep_narrow, e.recompute_inputs, e.node_virial = lazy, narrow, rec, nv
        got = _run(tm, atoms)
        feat = f"lazy_tile_lists={lazy} keep_narrow={narrow} recompute_inputs={int(rec)} node_virial={nv}"
        check_mace(feat, precision, "three_layers", ref, got, tol)
        check_path(feat, precision, "three_layers", base, got)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "three_layers", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_sender_chunks(synthetic, name, precision):
    """Untiled conv sender pass in receiver blocks (sender_chunk_rows): the same terms, summed per block."""
    _need_cuda()
    tm, atoms, ref, tol = _cuda_case(synthetic, name, precision)
    base = _run(tm, atoms)
    for rows in (7, 64):
        tm.engine.sender_chunk_rows = rows
        got = _run(tm, atoms)
        check_mace(f"sender_chunk_rows={rows}", precision, name, ref, got, tol)
        check_path(f"sender_chunk_rows={rows}", precision, name, base, got)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_regenerated_edges(synthetic, precision):
    """regen_edges=1: fully tiled plans drop the stored senders and shifts and rebuild each tile's edges from
    the neighbour search's cell list in the stored order, so the result equals stored edges bit for bit."""
    _need_cuda()
    from helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model

    d, t, _ = sample_structures()
    atoms = [d * (4, 4, 2), t * (5, 5, 5)]  # 512 + 250 atoms (GPU neighbour list)
    model = make_model()
    ref = mace_reference(model, atoms)
    prog = export_model(model)
    outs = []
    for regen in (0, 1):
        tm = _tm(prog, "cuda", precision, 1e-10 if precision == "fp64" else 1e-7)
        e = tm.engine
        e.tile_rows, e.node_virial, e.tile_geometry, e.regen_edges = 128, 1, 1, regen
        outs.append(_run(tm, atoms))
        assert (e.memory_report()["graph_shifts"] == 0) == bool(regen)
    key = "cuda/fp64/spline1e-10" if precision == "fp64" else "cuda/fp32/spline1e-7"
    check_mace("regen_edges=1 (tile_rows=128)", precision, "residual", ref, outs[1], T(key))
    check_path("regen_edges=1 vs stored edges", precision, "residual", outs[0], outs[1], exact=True)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_batch_vs_single(synthetic, name, precision):
    """Several systems in one call against each alone: per-system work is independent."""
    _need_cuda()
    tm, atoms, ref, tol = _cuda_case(synthetic, name, precision)
    batch = _run(tm, atoms)
    singles = [tm.compute(a, node_energy=True) for a in atoms]
    joined = {"energy": np.array([s["energy"] for s in singles]),
              "forces": np.concatenate([s["forces"] for s in singles]),
              "stress": np.stack([s["stress"] for s in singles]),
              "node_energy": np.concatenate([s["node_energy"] for s in singles])}
    check_mace("one system per call", precision, name, ref, joined, tol)
    check_path("batched vs one system per call", precision, name, joined, batch)


# Process-wide switches (read once per process): run in a fresh interpreter.
ENV_SCRIPT = r"""
import pickle, sys
import numpy as np
from turbomace import load
path, atoms_file, out, precision, tol = sys.argv[1:6]
tm = load(path, device="cuda", precision=precision, spline_tol=float(tol))
with open(atoms_file, "rb") as fh:
    atoms = pickle.load(fh)
r = tm.compute(atoms, node_energy=True)
np.savez(out, **{k: np.asarray(v) for k, v in r.items()})
"""

ENV_CASES = {
    "default": {},
    "device graph build (TM_DEVICE_GRAPH_EDGES=1)": {"TM_DEVICE_GRAPH_EDGES": "1"},
    "no CUDA graph replay (TM_GRAPH=0)": {"TM_GRAPH": "0"},
    "CUDA graph replay (TM_GRAPH=1)": {"TM_GRAPH": "1"},
    "unplanned buffers (TM_PLAN=0)": {"TM_PLAN": "0"},
    "generic kernels (TM_JIT=0, TM_GRAPH=0)": {"TM_JIT": "0", "TM_GRAPH": "0"},
}


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_process_switches(synthetic, tmp_path, name, precision):
    """Host vs device graph build, CUDA graph replay on/off, the lifetime-planned arena, NVRTC-specialised vs
    generic kernels. The graph builds, replay and arena are identical arithmetic; generic kernels sum in
    another order."""
    _need_cuda()
    prog, atoms, ref = synthetic(name, "large")
    path = tmp_path / "m.tmace"
    prog.save(str(path))
    with open(tmp_path / "atoms.pkl", "wb") as fh:
        pickle.dump(atoms, fh)
    tol = 1e-10 if precision == "fp64" else 1e-7
    key = f"cuda/{precision}/spline{tol:.0e}".replace("e-07", "e-7")
    outs = {}
    for label, env_add in ENV_CASES.items():
        env = {k: v for k, v in os.environ.items() if k not in ("TM_DEVICE_GRAPH_EDGES", "TM_GRAPH", "TM_PLAN",
                                                                "TM_JIT")}
        env.update(env_add)
        out = tmp_path / "out.npz"
        run = subprocess.run([sys.executable, "-c", ENV_SCRIPT, str(path), str(tmp_path / "atoms.pkl"), str(out),
                              precision, str(tol)], env=env, capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout + run.stderr
        outs[label] = dict(np.load(out))
        check_mace(label, precision, name, ref, outs[label], T(key, name))
        if label != "default":
            exact = "TM_JIT" not in env_add
            check_path(label, precision, name, outs["default"], outs[label], exact=exact)


# ------------------------------------------------------------------------------------- domain decomposition

def _dd_structure():
    """432-atom rattled periodic H/C/O cell, about 10.7 x 10.7 x 21.4 A (room for slabs and a 2x2x2 grid)."""
    from helpers import sample_structures

    a = sample_structures()[0] * (3, 3, 3)
    a.rattle(0.05, seed=4)
    return a


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _slab_worker(rank, size, port, model_path, precision, tile_rows, backend, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain import DomainDecomposition, init_from_slurm

    _, _, dev = init_from_slurm(backend)
    tm = load(model_path, device=dev, precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
    tm.engine.tile_rows = tile_rows
    out = DomainDecomposition(tm).compute(_dd_structure())
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), energy=out["energy"], forces=out["forces"], stress=out["stress"])
    dist.destroy_process_group()


def _grid_worker(rank, size, port, model_path, precision, tile_rows, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch
    import torch.distributed as dist

    from turbomace import load
    from turbomace.dd import Comm, DistributedAtoms, DomainSystem, Grid
    from turbomace.domain import init_from_slurm

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision=precision, spline_tol=1e-10 if precision == "fp64" else 1e-7)
    tm.engine.tile_rows = tile_rows
    at = _dd_structure()
    grid = Grid(at.cell.array, size, tm.r_max)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    comm = Comm()
    out = DomainSystem(tm, da, comm, skin=0.0).compute()
    F = torch.zeros((len(at), 3), dtype=torch.float64, device=dev)
    F[da.ids] = out["forces"].to(torch.float64)
    comm.allreduce(F)
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), energy=out["energy"], forces=F.cpu().numpy(),
                 stress=np.asarray(out["stress"].cpu() if hasattr(out["stress"], "cpu") else out["stress"]),
                 dims=np.array(grid.dims))
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def dd_case(tmp_path_factory):
    from helpers import make_model
    from turbomace.export.mace_export import export_model

    model = make_model()
    at = _dd_structure()
    path = str(tmp_path_factory.mktemp("dd") / "model.tmace")
    export_model(model).save(path)
    return path, mace_reference(model, [at])


def _dd_check(feature, precision, ref, got, tile_rows):
    tol = T("cuda/fp64/spline1e-10" if precision == "fp64" else "cuda/fp32/spline1e-7")
    res = {"energy": np.array([float(got["energy"])]), "forces": got["forces"],
           "stress": np.asarray(got["stress"]).reshape(1, 3, 3)}
    check_mace(f"{feature} tile_rows={tile_rows}", precision, "residual", ref, res, tol)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("tile_rows", [0, 32])
def test_domain_slabs_one_rank(dd_case, tmp_path, precision, tile_rows):
    """turbomace.domain with one rank (NCCL, one GPU): the slab holds every atom once as owned and its periodic
    images within a cutoff as ghosts, exchanged through the engine halo with owned/ghost row ordering and
    ghost-row skipping in tiled layers (set_owned_rows)."""
    _need_cuda()
    import torch.multiprocessing as mp

    path, ref = dd_case
    mp.start_processes(_slab_worker, args=(1, _free_port(), path, precision, tile_rows, "nccl", str(tmp_path)),
                       nprocs=1, start_method="spawn")
    _dd_check("turbomace.domain 1 rank (nccl)", precision, ref, dict(np.load(tmp_path / "dd.npz")), tile_rows)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("tile_rows", [0, 32])
def test_domain_slabs_two_ranks_gloo(dd_case, tmp_path, precision, tile_rows):
    """turbomace.domain with two slabs on one GPU through gloo (NCCL needs one GPU per rank)."""
    _need_cuda()
    import torch.multiprocessing as mp

    path, ref = dd_case
    try:
        mp.start_processes(_slab_worker, args=(2, _free_port(), path, precision, tile_rows, "gloo",
                                               str(tmp_path)), nprocs=2, start_method="spawn")
    except mp.ProcessRaisedException as exc:
        if "all_to_all" in str(exc) or "not supported" in str(exc).lower():
            pytest.skip(f"gloo cannot run turbomace.domain's all_to_all on CUDA tensors: {str(exc)[-200:]}")
        raise
    _dd_check("turbomace.domain 2 slabs (gloo)", precision, ref, dict(np.load(tmp_path / "dd.npz")), tile_rows)


@pytest.mark.cuda
@pytest.mark.parametrize("ranks", [2, 8])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("tile_rows", [0, 32])
def test_domain_grid(dd_case, tmp_path, ranks, precision, tile_rows):
    """turbomace.dd on a 3D grid of gloo ranks sharing the visible GPU(s); per-rank owned forces gathered by
    id, energy and virial summed over ranks, against mace-torch on the whole system."""
    _need_cuda()
    import torch.multiprocessing as mp

    path, ref = dd_case
    mp.start_processes(_grid_worker, args=(ranks, _free_port(), path, precision, tile_rows, str(tmp_path)),
                       nprocs=ranks, start_method="spawn")
    got = dict(np.load(tmp_path / "dd.npz"))
    dims = "x".join(str(int(x)) for x in got["dims"])
    _dd_check(f"turbomace.dd {ranks} ranks ({dims})", precision, ref, got, tile_rows)


# ----------------------------------------------------------------------------------------------- LAMMPS

@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("variant", ["plain", "kk", "cpu"])
def test_lammps(tmp_path, precision, ranks, variant):
    """pair_style turbomace (CUDA, and the CPU engine) and turbomace/kk, one and two MPI ranks, against mace-torch."""
    from test_lammps import BAR, _lammps, _structure, _thermo, _variant

    PLUGIN, RUN, extra = _variant(variant)
    from ase.io import write
    from helpers import make_model
    from turbomace.export.mace_export import export_model

    model = make_model()
    path = str(tmp_path / "model.tmace")
    export_model(model).save(path)
    atoms = _structure()
    write(tmp_path / "data.lmp", atoms, format="lammps-data", specorder=["H", "C", "O"], masses=True)
    ref = mace_reference(model, [atoms])
    out = _lammps(tmp_path, ranks, f"""units metal
atom_style atomic
boundary p p p
atom_modify map array
read_data data.lmp
plugin load {PLUGIN}
pair_style turbomace {path} precision {precision} {extra}
pair_coeff * * H C O
compute vir all pressure NULL virial
thermo_style custom step pe c_vir[1] c_vir[2] c_vir[3] c_vir[4] c_vir[5] c_vir[6]
thermo_modify format float %.15g
dump d all custom 1 f.dump id fx fy fz
dump_modify d sort id format float %.15g
run 0
""", RUN)
    vals = [float(v) for v in _thermo(out, "Step")]
    fl = np.loadtxt(tmp_path / "f.dump", skiprows=9)
    fl = fl[np.argsort(fl[:, 0]), 1:4]
    p = np.array(vals[2:8]) / BAR  # pressure tensor = -stress
    S = -np.array([[p[0], p[3], p[4]], [p[3], p[1], p[5]], [p[4], p[5], p[2]]])
    got = {"energy": np.array([vals[1]]), "forces": fl, "stress": S[None]}
    dev = "cpu" if variant == "cpu" else "cuda"
    key = f"{dev}/fp64/spline1e-7" if precision == "fp64" else f"{dev}/fp32/spline1e-7"
    tol = T(key)
    style = {"kk": "turbomace/kk", "cpu": "turbomace (CPU)"}.get(variant, "turbomace")
    check_mace(f"LAMMPS pair_style {style}, {ranks} rank(s)", precision, "residual", ref, got, tol)


# -------------------------------------------------------------------------------------------- real models

def _water():
    from test_mace_off import _water as w

    return w()


def _organics(pbc):
    from test_mace_off import _organics as o

    return o(pbc=pbc)


def _omat_structures():
    """SrTiO3 3x3x3 (135 atoms, rattled, strained), rutile TiO2 (72 atoms, rattled) and a non-periodic SrTiO3
    cluster (40 atoms). Three elements: MACE-OMAT-0's radials depend on the element pair, so its spline tables
    grow with the square of the element count (nine elements need 7.8 GB in fp64, over the CUDA budget)."""
    from ase import Atoms

    rng = np.random.default_rng(3)
    a0 = 3.905
    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
                 cell=np.eye(3) * a0, pbc=True)
    sto = unit * (3, 3, 3)
    sto.rattle(0.05, seed=3)
    sto.set_cell(sto.cell * (1 + 0.01 * rng.normal(size=(3, 3))), scale_atoms=True)
    u = 0.305
    rutile = Atoms("Ti2O4", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [1 - u, 1 - u, 0],
                                              [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]],
                   cell=[4.594, 4.594, 2.959], pbc=True) * (2, 2, 3)
    rutile.rattle(0.06, seed=4)
    cluster = unit * (2, 2, 2)
    cluster.pbc = False
    cluster.center(vacuum=6.0)
    cluster.rattle(0.05, seed=5)
    return [sto, rutile, cluster]


REAL = []
if OFF_DIR:
    REAL += [f"MACE-OFF23_{s}" for s in ("small", "medium") if os.path.exists(os.path.join(OFF_DIR, f"MACE-OFF23_{s}.model"))]
if OMAT and os.path.exists(OMAT):
    REAL.append("MACE-OMAT-0-medium")


@pytest.fixture(scope="module")
def real():
    """``get(name)``: (program, structures, mace reference) for a real checkpoint."""
    from functools import cache

    import torch
    from turbomace.export.mace_export import export_model

    @cache
    def get(name):
        path = OMAT if name.startswith("MACE-OMAT") else os.path.join(OFF_DIR, f"{name}.model")
        model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
        atoms = _omat_structures() if name.startswith("MACE-OMAT") else [_water(), _organics(True), _organics(False)]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ref = mace_reference(model, atoms, device=dev)
        prog = export_model(model.to("cpu"))
        del model
        torch.cuda.empty_cache()
        return prog, atoms, ref

    return get


REAL_PATHS = {
    # label: (device, precision, engine settings)
    "cpu default": ("cpu", "fp64", {}),
    "cuda default": ("cuda", "fp64", {}),
    "cuda tiled (tile_rows=64, checkpointing, replay)": ("cuda", "fp64",
                                                          dict(tile_rows=64, checkpointing=True, keep_tiles=0)),
    "cuda fp32 default": ("cuda", "fp32", {}),
    "cuda fp32 tiled (tile_rows=64, checkpointing, replay)": ("cuda", "fp32",
                                                               dict(tile_rows=64, checkpointing=True, keep_tiles=0)),
    "cuda fp32 tf32": ("cuda", "fp32", dict(tf32=True)),
}

REAL_TOL = {  # absolute (eV/atom, eV/A, eV/A^3, eV); 3-5x the largest error measured over the three models
    "fp64": dict(E=5e-10, F=1e-6, S=1e-8, NE=5e-9),
    "fp32": dict(E=5e-7, F=1e-5, S=5e-8, NE=1e-5),
    "tf32": dict(E=2e-3, F=1e-2, S=2e-4, NE=1e-2),
}


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not REAL, reason="set TM_MACE_OFF_DIR and/or TM_OMAT_MODEL to the mace-torch checkpoints")
@pytest.mark.parametrize("label", list(REAL_PATHS))
@pytest.mark.parametrize("name", REAL or ["none"])
def test_real_models(real, name, label):
    """MACE-OFF23 (water box, periodic organics, a molecular cluster: H C N O S F P Cl) and MACE-OMAT-0 medium
    (SrTiO3, rutile TiO2, a SrTiO3 cluster), batched, on the main paths."""
    device, precision, settings = REAL_PATHS[label]
    if device == "cuda":
        _need_cuda()
    prog, atoms, ref = real(name)
    tm = _tm(prog, device, precision)
    for k, v in settings.items():
        setattr(tm.engine, k, v)
    got = _run(tm, atoms)
    assert_spline_tables_used(tm)  # no silent exact-MLP fallback on the CPU
    tol = REAL_TOL["tf32" if settings.get("tf32") else precision]
    check_mace(label, precision, name, ref, got, tol, absolute=True)
