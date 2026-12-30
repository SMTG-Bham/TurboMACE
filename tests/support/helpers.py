"""Shared test helpers: synthetic mace-torch models and the mace-torch oracle."""

from __future__ import annotations

import contextlib
import os

# e3nn 0.4.4 (pinned by mace) loads its constants with a pickle that torch>=2.6 refuses
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk

from turbomace._testing import EMBEDDING_SPECS, make_model  # noqa: F401  (the tests import both from here)

torch.set_default_dtype(torch.float64)


def load_spline_for_accuracy(program, *, device="cpu", precision="fp64"):
    """Strict synthetic-model qualification, with an explicit table memory budget.

    At 1e-10, FP64 nonlinear_mixed needs about 1224 MiB after storing double
    coefficients and checking off-midpoint derivative errors. Production retains
    its 512 MiB default; these accuracy tests allow 1536 MiB rather than silently
    exercising the CPU exact fallback or weakening the requested tolerance.
    """
    from turbomace import load

    model = load(program, device=device, precision=precision, radial="spline", spline_tol=1e-10)
    model.engine.set_options(True, 1e-10, 1536 << 20)
    return model


@contextlib.contextmanager
def gpu_spline_table():
    """CPU fp64 tables built inside this block are double tables (TM_SPLINE_PACK=0), as the GPU backends upload.

    The CPU fp64 engine reads a packed table by default whose grid also meets spline_tol with float C and D
    coefficients, so its results differ from the GPU's at the level of the spline tolerance (a relative 1e-10 to
    1e-9 on the synthetic models). Both builders follow the same rules for the grid (#1076), but they round
    differently, so a segment close to the tolerance can still get another interval count. Tests that compare a GPU
    engine with a CPU reference more tightly than that build the reference here and also pass spline_tol=1e-10 to
    both engines. The tables are built at the first call, so the CPU reference's first compute must run inside the
    block.
    """
    old = os.environ.get("TM_SPLINE_PACK")
    os.environ["TM_SPLINE_PACK"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TM_SPLINE_PACK", None)
        else:
            os.environ["TM_SPLINE_PACK"] = old


def assert_spline_tables_used(model):
    """Require an active interpolation table for every radial output on both sides of a comparison."""
    assert not any("falling back to the exact radial MLP" in message for message in model.notices), model.notices
    # Notices alone cannot distinguish an unprepared engine or explicit exact mode from a spline.
    stats = model.engine.memory_report()
    tables = {k: v for k, v in stats.items() if k.startswith("radial ")}
    expected = {model.value_ids[op.output] for op in model.program.ops if op.op == "radial"}
    assert expected and len(tables) == len(expected), (expected, tables)
    assert {int(k.split()[1]) for k in tables} == expected, (expected, tables)
    assert all(k.split()[-1] in {"cubic", "bspline", "quintic", "xtable"} and v > 0 for k, v in tables.items()), tables
    assert sum(tables.values()) == stats["spline_tables"], (tables, stats["spline_tables"])


def regen_cases(counts="1"):
    """(TM_MD_REGEN, TM_REGEN_ONCE) cases of the drivers' counts-only-graph tests: stored edges; the counts-only graph
    with every tile's edges regenerated in each pass (``TM_REGEN_ONCE=0``, the path of calls with no room for the
    edges); and the counts-only graph with the default ``TM_REGEN_ONCE``, which materialises the edges once per call
    when they fit, so the engine reports a counts-only graph only until that call."""
    return (("0", "0"), (counts, "0"), (counts, None))


def regen_env(monkeypatch, mode, once):
    """Set (``None``: unset) ``TM_MD_REGEN`` and ``TM_REGEN_ONCE`` before a model is loaded."""
    for name, value in (("TM_MD_REGEN", mode), ("TM_REGEN_ONCE", once)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


FEATURES = {"total_charge": [1.0, -2.0, 0.0], "total_spin": [1.0, 3.0, 2.0]}


def sample_structures(zs=(1, 6, 8), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    a = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, 2)
    a.set_atomic_numbers(rng.choice(zs, size=len(a)))
    a.rattle(0.1, seed=seed)
    a.set_cell(a.cell * (1 + 0.02 * rng.normal(size=(3, 3))), scale_atoms=True)
    out.append(a)
    # small triclinic cell (shorter than the cutoff -> periodic self-images)
    b = Atoms(numbers=[zs[0], zs[-1]], positions=[[0, 0, 0], [1.1, 0.3, 0.2]],
              cell=[[2.6, 0.1, 0.0], [0.3, 2.4, 0.1], [0.0, 0.2, 2.7]], pbc=True)
    out.append(b)
    # molecule, incl. an isolated atom far away
    c = Atoms(numbers=[zs[1], zs[0], zs[0], zs[-1]],
              positions=[[0, 0, 0], [1.0, 0.1, 0], [-0.3, 1.0, 0.1], [20.0, 0, 0]],
              cell=np.eye(3) * 40.0, pbc=False)
    out.append(c)
    return out


def _open_slab(c):
    rng = np.random.default_rng(1)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 1)
    at.set_atomic_numbers(rng.choice((1, 6, 8), size=len(at)))
    at.rattle(0.1, seed=3)
    return Atoms(numbers=at.numbers, positions=at.positions + [3.1, -2.0, 1.0],
                 cell=[[7.14, 0, 0], [0.9, 7.14, 0], c], pbc=(True, True, False))


def _open_wire(axis, rest):
    rng = np.random.default_rng(2)
    pos = rng.uniform(-1.5, 1.5, size=(8, 3))
    pos[:, axis] = np.arange(8) * 1.05 + rng.normal(scale=0.1, size=8) + 5.0
    cell = np.zeros((3, 3))
    cell[axis, axis] = 8.4
    for k, v in zip([k for k in range(3) if k != axis], rest):
        cell[k] = v
    return Atoms(numbers=rng.choice((1, 6, 8), size=8), positions=pos, cell=cell, pbc=[k == axis for k in range(3)])


def open_cell_cases():
    """Partially periodic structures whose cell is singular along the open directions, as
    ``name -> (singular, frame, proper)``: the structure with the singular cell (ASE's slab cell ``[a, b, 0]``, a c
    vector in the plane or of 1e-14 A, a wire with zero or partly zero open rows), the same structure with the frame
    the searches complete such a cell with written out (the periodic rows are axis-aligned, so the completion is exact
    and the lists agree bit for bit), and with an arbitrary proper vector (the same edges, in another order). Positions
    are unwrapped along the periodic directions."""
    return {
        "slab_zero_c": (_open_slab([0, 0, 0]), _open_slab([0, 0, 1.0]), _open_slab([2.0, 1.5, 20.0])),
        "slab_c_in_plane": (_open_slab([3.0, 0, 0]), _open_slab([0, 0, 1.0]), _open_slab([0, 0, 20.0])),
        "slab_tiny_c": (_open_slab([0, 0, 1e-14]), _open_slab([0, 0, 1.0]), _open_slab([0, 0, 20.0])),
        "wire_x": (_open_wire(0, ([0, 0, 0], [0, 0, 0])), _open_wire(0, ([0, 0, 1.0], [0, -1.0, 0])),
                   _open_wire(0, ([0, 20.0, 0], [3.0, 0, 20.0]))),
        "wire_z": (_open_wire(2, ([0, 0, 0], [0, 0, 0])), _open_wire(2, ([0, 1.0, 0], [-1.0, 0, 0])),
                   _open_wire(2, ([20.0, 0, 0], [0, 20.0, 0]))),
        "wire_z_b_only": (_open_wire(2, ([0, 0, 0], [0, 5.0, 0])), _open_wire(2, ([0, 1.0, 0], [-1.0, 0, 0])),
                          _open_wire(2, ([20.0, 0, 0], [0, 20.0, 0]))),
    }


def mace_batch(model, atoms_list, head=None, features=None):
    """Construct the reference graph through the public MACE data API. ``head`` is one head for every structure or
    a list with one head per structure."""
    from mace import data as mdata
    from mace.tools import torch_geometric, utils

    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    heads = list(getattr(model, "heads", None) or ["Default"])
    per = list(head) if isinstance(head, (list, tuple)) else [head or heads[0]] * len(atoms_list)
    cfgs = []
    for at, h in zip(atoms_list, per):
        cfg = mdata.config_from_atoms(at)
        cfg.head = h
        if features:
            for k, v in features.items():
                cfg.properties[k] = v[len(cfgs)]
        cfgs.append(mdata.AtomicData.from_config(cfg, z_table=z_table,
                                                 cutoff=float(model.r_max), heads=heads))
    return torch_geometric.batch.Batch.from_data_list(cfgs)


def mace_oracle(model, atoms_list, head=None, features=None):
    """Energies/forces/stresses and the graph from mace-torch itself."""
    batch = mace_batch(model, atoms_list, head=head, features=features)
    out = model(batch.to_dict(), compute_force=True, compute_stress=True, training=False)
    species = batch["node_attrs"].argmax(-1).numpy()
    return {
        "energy": out["energy"].detach().numpy(),
        "forces": out["forces"].detach().numpy(),
        "stress": out["stress"].detach().numpy(),
        "species": species,
        "edge_index": batch["edge_index"].numpy(),
        "unit_shifts": batch["unit_shifts"].numpy(),
        "cell": batch["cell"].numpy().reshape(-1, 3, 3),
        "batch": batch["batch"].numpy(),
        "positions": batch["positions"].detach().numpy(),
        "n_systems": len(atoms_list),
        "periodic": np.array([a.pbc.all() for a in atoms_list]),
        "features": {k: np.asarray(v[: len(atoms_list)]) for k, v in (features or {}).items()},
    }


@contextlib.contextmanager
def _mps_double_as_float():
    """mace-torch sums node energies after ``.double()`` (``ScaleShiftMACE.forward``), which MPS cannot do: keep
    tensors on ``mps`` in float32 for the duration. CPU tensors are unaffected."""
    double = torch.Tensor.double

    def as_float_on_mps(self, *args, **kwargs):
        return self.float() if self.device.type == "mps" else double(self, *args, **kwargs)

    torch.Tensor.double = as_float_on_mps
    try:
        yield
    finally:
        torch.Tensor.double = double


def mace_on_mps(model, atoms_list, head=None):
    """Energies/forces/stresses of mace-torch itself on the Apple GPU in float32. MPS has no float64, so a
    float32 copy of the model and graph is moved there (a checkpoint must be loaded on the CPU first: unpickling
    float64 storage onto ``mps`` fails), the forward runs under a float32 default dtype, and the single ``.double()`` of the
    energy sum stays in float32."""
    import copy

    batch = mace_batch(model, atoms_list, head=head).to_dict()
    data = {k: (v.float() if v.is_floating_point() else v).to("mps") if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}
    gpu = copy.deepcopy(model).float().to("mps")
    old = torch.get_default_dtype()
    # Integer buffers combined with Python floats (the polynomial cutoff's ``p + 1.0``) promote to the default dtype,
    # which must be float32 on mps.
    torch.set_default_dtype(torch.float32)
    try:
        with _mps_double_as_float():
            out = gpu(data, compute_force=True, compute_stress=True, training=False)
    finally:
        torch.set_default_dtype(old)
    return {k: out[k].detach().cpu().double().numpy() for k in ("energy", "forces", "stress")}


def omat_checkpoint() -> str:
    """Path of the MACE-OMAT-0 medium ``.tmace`` used by the slow real-model tests, from ``TM_OMAT_TMACE`` (as in
    ``tests/md/test_md_npt.py``), or skip with what to set. Export it with ``mace_mp(model="medium-omat-0",
    return_raw_model=True)`` and ``turbomace-export`` (see ``docs/guide/export.md``)."""
    import pytest

    path = os.environ.get("TM_OMAT_TMACE", "")
    if not path:
        pytest.skip("set TM_OMAT_TMACE to the MACE-OMAT-0 medium .tmace (docs/guide/export.md)")
    if not os.path.isfile(path):
        pytest.skip(f"TM_OMAT_TMACE={path!r} is not a file")
    return path
