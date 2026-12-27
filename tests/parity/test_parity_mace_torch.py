"""Numerical parity of TurboMACE with mace-torch, the reference implementation, on paths other tests do not compare
with it: the CUDA engine at the default spline tolerance, batched against one system per call, and real checkpoints.

Each test evaluates the same structures with mace-torch (float64) and with TurboMACE and checks energy per atom,
forces, stress and per-atom energies. The batched path is also compared with the engine's one-system path, so a path
error cannot hide behind the spline error that both share. The measured errors, the tolerances and where each error
comes from are tabulated in ``docs/workflow/accuracy.md``. The engine's execution paths (tiles, checkpointing, graph
builds, kernel switches) are compared with its default path in ``tests/backends/cuda``; parity of every architecture
variant is ``tests/qualification/test_q1_parity.py``.

Every comparison appends one JSON line to ``build/parity/errors.jsonl`` (``TM_PARITY_LOG`` overrides the path).
``TM_PARITY_MEASURE=1`` records without asserting (to re-measure after an engine change; then update the table).

Optional inputs (skipped when absent):

- ``TM_MACE_OFF_DIR``: directory with ``MACE-OFF23_small.model`` / ``MACE-OFF23_medium.model``;
- ``TM_OMAT_MODEL``: the mace-torch MACE-OMAT-0 medium checkpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mace", reason="needs mace-torch (the reference)")

from support.devices import skip_unless_cuda  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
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
    # radial spline tables, default spline_tol=1e-7
    "cuda/fp64/spline1e-7": dict(E=5e-10, F=6e-7, S=1e-7, NE=5e-9),
    # tight tables: the remaining spline error is near the fp64 floor
    "cuda/fp64/spline1e-10": dict(E=5e-13, F=1e-9, S=1e-10, NE=5e-13),
    # att: the first attention block's radial MLP (a function of r and the two species) is splined like
    # any other radial; the randomised model's cancellations amplify the spline error (measured 1e-7: E 5.3e-9,
    # F 3.1e-7, S 3.6e-7, NE 7.0e-9, relative to outputs of order 1e5)
    "cuda/fp64/spline1e-7|att": dict(E=2e-8, F=1e-6, S=1.2e-6, NE=2.5e-8),
    # another path of the same engine against its default path
    "path/fp64": 5e-15,
}


def T(key, model=""):
    """The tolerance of ``key``, or its override for ``model``."""
    return TOL.get(f"{key}|{model}", TOL[key])


# ----------------------------------------------------------------------------------------------- reference

def mace_reference(model, atoms_list, device="cpu", head=None):
    """Energies, forces, stresses and per-atom energies of a batch from mace-torch in float64."""
    import torch
    from support.helpers import mace_batch

    torch.set_default_dtype(torch.float64)
    model = model.double().to(device).eval()
    batch = mace_batch(model, atoms_list, head=head).to(device)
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


def _pair(base, got, key, shape=None, select=None):
    """Require the requested output on both sides before subtraction can broadcast a missing row."""
    assert key in base and key in got, f"missing {key}"
    a, b = np.asarray(base[key], dtype=np.float64), np.asarray(got[key], dtype=np.float64)
    expected = a.shape if shape is None else shape
    assert a.shape == b.shape == expected, f"{key} shapes {a.shape} and {b.shape}, expected {expected}"
    if select is not None:
        a, b = a[select], b[select]
    assert np.isfinite(a).all() and np.isfinite(b).all(), f"nonfinite {key}"
    return a, b


def _errors(ref, got):
    """Per quantity: the max abs error ``X``, relative to the largest reference magnitude ``X_rel``, and the
    checked value ``X_chk`` = abs error / max(1, largest magnitude) (absolute for outputs of order one, relative
    for the large outputs of randomised synthetic models). Stress over fully periodic systems only."""
    n, per = ref["n_atoms"], ref["periodic"]
    out = {}

    def put(q, key, shape, *, select=None, divisor=1.):
        a, b = _pair(ref, got, key, shape, select)
        err = np.abs((a - b) / divisor).max()
        scale = np.abs(a / divisor).max()
        out[q] = float(err)
        out[q + "_rel"] = float(err / max(scale, 1e-300))
        out[q + "_chk"] = float(err / max(scale, 1.0))

    atoms = int(n.sum())
    put("E", "energy", (len(n),), divisor=n)
    put("F", "forces", (atoms, 3))
    if per.any():
        put("S", "stress", (len(n), 3, 3), select=per)
    put("NE", "node_energy", (atoms,))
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


def check_path(feature, precision, model, base, got):
    """Compare a path with the same engine's default path, relative to the largest magnitude."""
    rel = T(f"path/{precision}", model)
    err = {}
    for k in ("energy", "forces", "stress", "node_energy"):
        a, b = _pair(base, got, k)
        err[k] = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))
    _record(feature, precision, model, "default path", err, rel)
    if MEASURE:
        return err
    bad = {k: v for k, v in err.items() if not v <= rel}
    assert not bad, f"{feature} {precision} {model}: differs from the default path {bad} (tol {rel})"
    return err


@pytest.mark.parametrize("key", ["energy", "forces", "stress", "node_energy"])
@pytest.mark.parametrize("fault", ["missing", "short", "nonfinite"])
def test_parity_requires_complete_batches(tmp_path, monkeypatch, key, fault):
    # Equal systems make the missing row invisible to broadcast subtraction.
    monkeypatch.setitem(globals(), "LOG", tmp_path / "errors.jsonl")
    base = dict(energy=np.ones(2), forces=np.zeros((2, 3)), stress=np.zeros((2, 3, 3)), node_energy=np.ones(2))
    ref = dict(base, n_atoms=np.array([1, 1]), periodic=np.ones(2, dtype=bool))
    got = {k: a.copy() for k, a in base.items()}
    if fault == "missing":
        del got[key]
    elif fault == "short":
        got[key] = got[key][:1]
    else:
        got[key][1] = np.nan
    with pytest.raises(AssertionError, match=key):
        check_mace("test", "fp64", "fixture", ref, got, REAL_TOL["fp64"])
    for a, b in ((base, got), (got, base)):
        with pytest.raises(AssertionError, match=key):
            check_path("test", "fp64", "fixture", a, b)
    assert not LOG.exists()


def test_parity_compares_stress_only_on_periodic_systems():
    base = dict(energy=np.ones(2), forces=np.zeros((3, 3)), stress=np.zeros((2, 3, 3)), node_energy=np.ones(3))
    ref = dict(base, n_atoms=np.array([2, 1]), periodic=np.array([True, False]))
    got = {k: a.copy() for k, a in base.items()}
    got["stress"][1] = np.nan
    got["stress"][0, 1, 1] = 1.e-4
    assert _errors(ref, got)["S"] == 1.e-4
    for a in (ref, got):
        a["forces"] = a["forces"][:1]
    with pytest.raises(AssertionError, match="forces"):
        _errors(ref, got)


# ---------------------------------------------------------------------------------------------- fixtures

def _need_cuda():
    skip_unless_cuda()


def _batch():
    """Three systems, H/C/O: a rattled strained periodic diamond cell (16 atoms), a triclinic cell shorter than
    the cutoff (periodic self-images) and a molecule with an isolated atom (non-periodic)."""
    from support.helpers import sample_structures

    return sample_structures()


def _large_batch():
    """134 atoms: 128-atom rattled periodic H/C/O cell plus the triclinic cell and the molecule
    (TurboMACE.compute uses the GPU neighbour list from 128 atoms)."""
    from support.helpers import sample_structures

    d, t, m = sample_structures()
    big = d * (2, 2, 2)
    big.rattle(0.05, seed=11)
    return [big, t, m]


SYN = {
    "residual": {},
    "agnesi_zbl": dict(distance_transform="Agnesi", pair_repulsion=True),
    "att": dict(block="RealAgnosticAttResidualInteractionBlock",
                first_block="RealAgnosticAttResidualInteractionBlock"),
}


@pytest.fixture(scope="module")
def synthetic():
    """``get(name, which)``: (program, mace reference) of a synthetic model on the small or large batch."""
    from functools import cache

    from support.helpers import make_model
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
    from support.helpers import assert_spline_tables_used as check

    check(tm)


def _tm(prog, device, precision, spline_tol=1e-7):
    from turbomace import load

    return load(prog, device=device, precision=precision, spline_tol=spline_tol)


def _run(tm, atoms):
    return tm.compute(atoms, node_energy=True)


# ------------------------------------------------------------------------------------------------ CUDA engine

@pytest.mark.cuda
@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "att"])
def test_cuda_engine(synthetic, name):
    """CUDA engine, default path and the default spline tolerance in fp64 (the tight tables and fp32 are
    tests/qualification/test_q1_parity.py::test_cuda_fp64_against_cpu_and_fp32_against_mace)."""
    _need_cuda()
    prog, atoms, ref = synthetic(name)
    tm = _tm(prog, "cuda", "fp64")
    key = "cuda/fp64/spline1e-7"
    check_mace(key, "fp64", name, ref, _run(tm, atoms), T(key, name))


@pytest.mark.cuda
def test_batch_vs_single(synthetic):
    """Several systems in one call against each alone: per-system work is independent. Large batch, fp64 with tight
    splines so a path error is not hidden by the spline error."""
    _need_cuda()
    prog, atoms, ref = synthetic("residual", "large")
    tm = _tm(prog, "cuda", "fp64", 1e-10)
    batch = _run(tm, atoms)
    singles = [tm.compute(a, node_energy=True) for a in atoms]
    joined = {"energy": np.array([s["energy"] for s in singles]),
              "forces": np.concatenate([s["forces"] for s in singles]),
              "stress": np.stack([s["stress"] for s in singles]),
              "node_energy": np.concatenate([s["node_energy"] for s in singles])}
    check_mace("one system per call", "fp64", "residual", ref, joined, T("cuda/fp64/spline1e-10"))
    check_path("batched vs one system per call", "fp64", "residual", joined, batch)


# -------------------------------------------------------------------------------------------- real models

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
    """Cache the reference on the device selected by each trained-model comparison."""
    from functools import cache

    import torch
    from support.molecules import organic_molecules, water_box
    from turbomace.export.mace_export import export_model

    @cache
    def get(name, device):
        path = OMAT if name.startswith("MACE-OMAT") else os.path.join(OFF_DIR, f"{name}.model")
        model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
        if name.startswith("MACE-OMAT"):
            atoms = _omat_structures()
        else:
            atoms = [water_box(), organic_molecules(True), organic_molecules(False)]
        ref = mace_reference(model, atoms, device=device)
        prog = export_model(model.to("cpu"))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return prog, atoms, ref

    return get


REAL_PATHS = {
    # label: (device, precision, radial)
    "cpu default": ("cpu", "fp64", "spline"),
    "cuda default": ("cuda", "fp64", "spline"),
    "cuda fp32 default": ("cuda", "fp32", "spline"),
    "cpu fp32 default": ("cpu", "fp32", "spline"),
    # exact radials: the engine apart from the spline interpolation, so its own limits can be tight
    "cpu exact": ("cpu", "fp64", "exact"),
    "cuda exact": ("cuda", "fp64", "exact"),
}

REAL_TOL = {  # absolute (eV/atom, eV/A, eV/A^3, eV); 3-5x the largest error measured over the three models
    "fp64": dict(E=5e-10, F=1e-6, S=1e-8, NE=5e-9),
    "fp32": dict(E=5e-7, F=1e-5, S=5e-8, NE=1e-5),
    # exact radials: rounding only (largest measured 1.5e-12 eV/atom on MACE-OFF23's large energies, 7e-14 eV/A,
    # 6e-16 eV/A^3, 5e-13 eV), so about 10x that; a spline limit cannot hide an engine change here
    "fp64 exact": dict(E=2e-11, F=1e-12, S=1e-14, NE=5e-12),
}
# Spline paths, per precision and model or per device and precision (#769, #770):
# - MACE-OMAT-0 fp64 energy: per-pair grids (#23) bring every element pair's table to spline_tol, not only the
#   hardest pair's, and the interpolation errors of a coordination shell's edges add up with one sign: 1.14e-9
#   eV/atom (rutile) at the default spline_tol, about 0.01 x spline_tol. The E limit above dates from one shared grid.
# - CPU fp32 stress: float32 parameters alone move OMAT's strain derivative by up to 1e-7 eV/A^3, and the float32
#   arithmetic by as much again (largest measured 9.4e-8; 1.3e-7 with exact radials). CUDA fp32 meets 5e-8 here.
REAL_TOL_OVERRIDE = {
    ("fp64", "MACE-OMAT-0-medium"): dict(E=4e-9),
    ("cpu fp32", ""): dict(S=3e-7),
}


def _real_tol(label, name):
    device, precision, radial = REAL_PATHS[label]
    tol = dict(REAL_TOL[precision + (" exact" if radial == "exact" else "")])
    for key in ((precision, name), (f"{device} {precision}", ""), (f"{device} {precision}", name)):
        if radial == "spline":
            tol.update(REAL_TOL_OVERRIDE.get(key, {}))
    return tol


@pytest.mark.slow
@pytest.mark.skipif(not REAL, reason="set TM_MACE_OFF_DIR and/or TM_OMAT_MODEL to the mace-torch checkpoints")
@pytest.mark.parametrize("label", [pytest.param(label, marks=pytest.mark.cuda) if path[0] == "cuda" else label
                                   for label, path in REAL_PATHS.items()])
@pytest.mark.parametrize("name", REAL or ["none"])
def test_real_models(real, name, label):
    """MACE-OFF23 (water box, periodic organics, a molecular cluster: H C N O S F P Cl) and MACE-OMAT-0 medium
    (SrTiO3, rutile TiO2, a SrTiO3 cluster), batched, on the default paths (fp64 and fp32, CPU and CUDA) and with
    exact radials in fp64."""
    from turbomace import load

    device, precision, radial = REAL_PATHS[label]
    if device == "cuda":
        _need_cuda()
    prog, atoms, ref = real(name, device)
    tm = load(prog, device=device, precision=precision, radial=radial)
    got = _run(tm, atoms)
    if radial == "spline":
        assert_spline_tables_used(tm)  # no silent exact-MLP fallback on the CPU
    check_mace(label, precision, name, ref, got, _real_tol(label, name), absolute=True)
