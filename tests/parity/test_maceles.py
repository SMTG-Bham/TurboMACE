"""MACELES (latent Ewald summation) against mace-torch with the ``les`` package as the oracle.

The oracle needs mace-torch >= 0.3.17 (``mace.modules.extensions.MACELES``) and the ``les`` package (ChengUCB/les);
without them the model-level tests skip, and the pinned kernel rows (``tests/fixtures/les/kernel.json``, written
from ``les`` and checked here without it) still run. ``les`` is used as a black box: no code of it is copied.
"""

import json
import math
import os

import numpy as np
import pytest
import torch
from ase import Atoms

from support.helpers import mace_batch, sample_structures

from turbomace.export.les import coulomb_constant
from turbomace.export.mace_export import UnsupportedModelError, export_model
from turbomace.program import Op, Program
from turbomace.reference.executor import ReferenceExecutor, compute_atoms

from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "les" / "kernel.json"


def oracle_skip():
    """None when the MACELES oracle runs, else the reason to skip."""
    from importlib.metadata import version
    from packaging.version import Version

    try:
        import les  # noqa: F401
        from mace.modules.extensions import MACELES  # noqa: F401
    except ImportError as exc:
        return f"MACELES oracle unavailable ({exc}); put les and mace-torch >= 0.3.17 on the path"
    if Version(version("mace-torch")) < Version("0.3.17"):
        return "MACELES oracle requires mace-torch >= 0.3.17 for its latent-charge output scale"
    return None


needs_oracle = pytest.mark.skipif(oracle_skip() is not None, reason=oracle_skip() or "")


# ---------------------------------------------------------------------------------------------------- kernel rows


def _kernel(row):
    """Evaluate per-atom energies and differentiate their sum in positions, strain and latent charges."""
    q = torch.tensor(row["q"], dtype=torch.float64, requires_grad=True)
    pos = torch.tensor(row["positions"], dtype=torch.float64).requires_grad_(True)
    cell = torch.tensor(row["cell"], dtype=torch.float64)
    eps = torch.zeros(3, 3, dtype=torch.float64, requires_grad=True)
    sym = 0.5 * (eps + eps.T)
    p = pos + pos @ sym
    c = cell + cell @ sym
    ex = ReferenceExecutor(Program(meta={}, ops=[], tensors={}),
                           systems={"cell": c[None], "pbc": np.array([[bool(np.any(row["cell"]))] * 3])})
    op = Op("lr_les", ["q"], "e", dict(sigma=row["sigma"], dl=row["dl"], coulomb=row["coulomb"]), {})
    per_atom = ex.op_lr_les(op, {"q": [q.reshape(-1, 1, 1)], "pos": p}, torch.zeros(len(q), dtype=torch.long), 1)
    energy = per_atom.sum()
    gpos, geps, gq = torch.autograd.grad(energy, [pos, eps, q])
    return per_atom.detach().numpy(), float(energy.detach()), gpos.numpy(), geps.numpy(), gq.numpy(), ex.aux


ROWS = json.loads(FIXTURE.read_text())["rows"] if FIXTURE.is_file() else []


@pytest.mark.parametrize("width", [1.0, 40.0])
def test_coulomb_calibration_handles_wide_gaussians(width):
    class GaussianPair:
        sigma = width

        def __call__(self, *, positions, **kwargs):
            distance = torch.linalg.vector_norm(positions[0] - positions[1])
            smoothing = torch.erf(distance / (math.sqrt(2) * self.sigma))
            return {"E_lr": 14.4 * smoothing / distance}

    assert coulomb_constant(GaussianPair()) == pytest.approx(14.4, rel=1e-14)


@pytest.mark.parametrize("row", ROWS, ids=[r["name"] for r in ROWS])
def test_kernel_matches_pinned_les_energies(row):
    per_atom, energy, gpos, geps, gq, aux = _kernel(row)
    assert energy == pytest.approx(row["energy"], rel=1e-11, abs=1e-11)
    np.testing.assert_allclose(gpos, row["grad_positions"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(geps, row["grad_strain"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(0.5 * np.asarray(row["q"]) * gq, per_atom, rtol=1e-12, atol=1e-12)
    assert float(aux["les_energy"][0].detach()) == pytest.approx(energy, rel=1e-13)


def test_periodic_blocks_bound_saved_phases_and_preserve_derivatives(monkeypatch):
    from turbomace.reference import executor

    row = next(r for r in ROWS if r["name"] == "periodic_triclinic")
    original = _kernel(row)
    budget = len(row["q"]) * 13
    monkeypatch.setattr(executor, "_LES_PHASE_ELEMENTS", budget)
    sizes = []
    block = executor._les_potential_block

    def record(positions, charges, vectors, weights):
        sizes.append(len(positions) * len(vectors))
        return block(positions, charges, vectors, weights)

    def pack(tensor):
        assert not tensor.is_complex(), "an atom-by-wavevector phase table survived the forward pass"
        return tensor

    monkeypatch.setattr(executor, "_les_potential_block", record)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        blocked = _kernel(row)
    assert len(sizes) > 2 and max(sizes) <= budget
    for got, want in zip(blocked[:5], original[:5]):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_reference_per_atom_energies_in_a_mixed_batch():
    # One readout per species supplies known charges, independently of the optional MACELES model package.
    program = Program(
        meta={"r_max": 2.0, "sh_lmax": 0, "atomic_numbers": [1, 8]},
        ops=[Op("embed", [], "q", {"irreps_out": [[1, 0, 1]]}, {"table": "q"}),
             Op("lr_les", ["q"], "long_range", {"sigma": 1.0, "dl": 2.0, "coulomb": 14.4}, {}),
             Op("energy", ["long_range"], "E", {"scale": 2.0, "shift": 0.3, "n_scaled": 0}, {"e0": "e0"})],
        tensors={"q": np.array([[0.4], [-0.6]]), "e0": np.array([1.0, 2.0])},
    )
    pair = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    crystal = Atoms("OHH", positions=[[0, 0, 0], [1.3, 0, 0], [0.2, 1.7, 0.5]], cell=[4, 5, 6], pbc=True)
    default = compute_atoms(program, [pair, crystal])
    assert "node_energy" not in default and "les_node_energy" not in default
    result = compute_atoms(program, [pair, crystal], node_energy=True)
    per_atom, long_range = result["node_energy"], result["les_node_energy"]
    np.testing.assert_allclose(per_atom - long_range, [1.3, 2.3, 2.3, 1.3, 1.3], atol=1e-14)
    half_pair = 0.5 * 14.4 * 0.4 * -0.6 * math.erf(1 / math.sqrt(2))
    np.testing.assert_allclose(long_range[:2], [half_pair, half_pair], atol=1e-14)
    for split, total in ((per_atom, "energy"), (long_range, "les_energy")):
        np.testing.assert_allclose([split[:2].sum(), split[2:].sum()], default[total], atol=1e-14)
    permutation = [2, 0, 1]
    reordered = compute_atoms(program, [crystal[permutation]], node_energy=True)
    np.testing.assert_allclose(reordered["les_node_energy"], long_range[2:][permutation], atol=1e-14)


# ---------------------------------------------------------------------------------------------------- the model


def _model(**kw):
    from turbomace._testing import make_les_model

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return make_les_model(**kw)
    finally:
        torch.set_default_dtype(old)


def _oracle(model, atoms_list):
    batch = mace_batch(model, atoms_list)
    out = model(batch.to_dict(), compute_force=True, compute_stress=True, training=False)
    cell = batch["cell"].numpy().reshape(-1, 3, 3)
    return {
        "energy": out["energy"].detach().numpy(), "forces": out["forces"].detach().numpy(),
        "stress": out["stress"].detach().numpy().reshape(-1, 3, 3),
        "les_energy": out["les_energy"].detach().numpy(), "latent_charges": out["latent_charges"].detach().numpy(),
        "node_energy": out["node_energy"].detach().numpy(), "cell": cell,
    }


STRUCTURES = {"crystal": 0, "small_triclinic": 1, "molecule": 2}


@needs_oracle
@pytest.mark.parametrize("name", list(STRUCTURES))
@pytest.mark.parametrize("args", [None, {"use_atomwise": False, "sigma": 1.4, "dl": 1.7, "output_scale": 0.2}],
                         ids=["default", "sigma_dl_scale"])
def test_matches_mace_torch(name, args):
    model = _model(les_arguments=args)
    atoms = sample_structures()[STRUCTURES[name]]
    ref = _oracle(model, [atoms])
    res = compute_atoms(export_model(model), [atoms], node_energy=True)
    np.testing.assert_allclose(res["node_energy"] - res["les_node_energy"], ref["node_energy"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res["latent_charges"], ref["latent_charges"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res["les_energy"], ref["les_energy"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res["energy"], ref["energy"], rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(res["forces"], ref["forces"], rtol=1e-9, atol=1e-9)
    if all(atoms.pbc):
        np.testing.assert_allclose(res["stress"], ref["stress"], rtol=1e-8, atol=1e-9)
    assert abs(float(ref["les_energy"][0])) > 1e-3, "the long-range energy must matter in this test"


@needs_oracle
def test_batch_of_periodic_and_open_structures(monkeypatch):
    monkeypatch.setattr("turbomace.reference.executor._LES_PHASE_ELEMENTS", 32)
    model = _model()
    atoms = sample_structures()
    ref = _oracle(model, atoms)
    res = compute_atoms(export_model(model), atoms)
    np.testing.assert_allclose(res["energy"], ref["energy"], rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(res["forces"], ref["forces"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(res["latent_charges"], ref["latent_charges"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res["stress"][:2], ref["stress"][:2], rtol=1e-8, atol=1e-9)


@needs_oracle
def test_legacy_unscaled_charge_readouts():
    model = _model(les_arguments={"output_scale": 1.0})
    del model.les_output_scale
    structures = [sample_structures()[0]]
    program = export_model(model)
    assert program.meta["les"]["output_scale"] == 1.0
    expected = _oracle(model, structures)
    result = compute_atoms(program, structures)
    for key in ("energy", "forces", "stress", "latent_charges", "les_energy"):
        np.testing.assert_allclose(result[key], expected[key], rtol=0, atol=1e-9, err_msg=key)


@needs_oracle
@pytest.mark.slow
def test_trained_maceles_off():
    from ase.build import molecule

    path = os.environ.get("TM_MACELES_OFF_MODEL")
    if not path:
        pytest.skip("set TM_MACELES_OFF_MODEL to the released MACELES-OFF small converted checkpoint")

    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = torch.load(path, map_location="cpu", weights_only=False).double().eval()
        water = molecule("H2O")
        box = water + water.copy()
        box.positions[3:] += [2.2, 2.1, 2.2]
        box.set_cell([[4.2, 0, 0], [0.17, 4.4, 0], [0.49, 0.2, 4.3]])
        box.pbc = True
        structures = [water, box]
        expected = _oracle(model, structures)
        result = compute_atoms(export_model(model), structures, node_energy=True)
    finally:
        torch.set_default_dtype(original_dtype)

    for key, tol in (("energy", 1e-9), ("forces", 1e-9), ("latent_charges", 1e-10), ("les_energy", 1e-10)):
        np.testing.assert_allclose(result[key], expected[key], rtol=0, atol=tol, err_msg=key)
    np.testing.assert_allclose(result["stress"][1], expected["stress"][1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(result["node_energy"] - result["les_node_energy"], expected["node_energy"],
                               rtol=0, atol=1e-9)
    for per_atom, total in (("node_energy", "energy"), ("les_node_energy", "les_energy")):
        split = np.split(result[per_atom], [len(water)])
        np.testing.assert_allclose([a.sum() for a in split], result[total], rtol=0, atol=1e-9)
    assert np.all(np.abs(expected["les_energy"]) > 1e-3)


@needs_oracle
@pytest.mark.parametrize("index", [0, 2])
def test_rigid_motions_and_strain_finite_differences(index):
    """Invariance under a rigid shift and rotation; the strain derivative of the energy is the stress."""
    from ase.build import bulk  # noqa: F401

    model = _model(seed=3)
    program = export_model(model)
    at = sample_structures()[index]
    base = compute_atoms(program, [at])
    shifted = at.copy()
    shifted.translate([0.37, -0.21, 0.5])
    assert float(compute_atoms(program, [shifted])["energy"][0]) == pytest.approx(float(base["energy"][0]), abs=1e-9)
    if not any(at.pbc):  # a rotation of an open structure (the cell of a periodic one would turn with it)
        turned = at.copy()
        turned.rotate(37.0, (1.0, 2.0, 0.5), center=(0, 0, 0))
        res = compute_atoms(program, [turned])
        assert float(res["energy"][0]) == pytest.approx(float(base["energy"][0]), abs=1e-9)
    if all(at.pbc):
        h = 1e-5
        vol = abs(np.linalg.det(at.cell.array))
        fd = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                e = []
                for sign in (1.0, -1.0):
                    eps = np.zeros((3, 3))
                    eps[a, b] = eps[b, a] = sign * h * (0.5 if a != b else 1.0)
                    s = at.copy()
                    s.set_cell(at.cell.array @ (np.eye(3) + eps), scale_atoms=True)
                    e.append(float(compute_atoms(program, [s], compute_stress=False)["energy"][0]))
                fd[a, b] = (e[0] - e[1]) / (2 * h) / vol
        np.testing.assert_allclose(base["stress"][0], fd, rtol=1e-5, atol=1e-8)


@needs_oracle
def test_forces_by_finite_differences_and_per_atom_split():
    model = _model(seed=5)
    program = export_model(model)
    at = sample_structures()[0]
    res = compute_atoms(program, [at])
    h = 1e-5
    for atom, axis in ((0, 0), (3, 2)):
        e = []
        for sign in (1.0, -1.0):
            moved = at.copy()
            moved.positions[atom, axis] += sign * h
            e.append(float(compute_atoms(program, [moved])["energy"][0]))
        assert -(e[0] - e[1]) / (2 * h) == pytest.approx(res["forces"][atom, axis], rel=1e-6, abs=1e-8)


@needs_oracle
@pytest.mark.parametrize("option,message", [
    ({"use_atomwise": False, "use_dipole": True}, "latent dipoles"),
    ({"use_atomwise": False, "use_quad": True}, "latent quadrupoles"),
    ({"use_atomwise": False, "use_induced_charge": True}, "induced charges"),
    ({"use_atomwise": False, "use_induced_dipole": True}, "induced dipoles"),
])
def test_extended_options_are_refused_by_name(option, message):
    model = _model(les_arguments=option)
    with pytest.raises(UnsupportedModelError, match=message):
        export_model(model)


@needs_oracle
def test_program_roundtrip_and_native_load(tmp_path):
    from turbomace import load

    model = _model()
    program = export_model(model)
    meta = program.meta["les"]
    assert meta["sigma"] == 1.0 and meta["dl"] == 2.0 and meta["output_scale"] == 0.1
    assert meta["coulomb"] == pytest.approx(14.399638969205085, rel=1e-12)
    program.save(str(tmp_path / "m.tmace"))
    again = Program.load(str(tmp_path / "m.tmace"))
    assert again.meta["les"] == meta
    at = sample_structures()[0]
    np.testing.assert_allclose(compute_atoms(again, [at])["energy"], compute_atoms(program, [at])["energy"], rtol=1e-13)
    native = load(again, radial="exact").compute([at])
    np.testing.assert_allclose(native["energy"], compute_atoms(program, [at])["energy"], rtol=1e-12)


def test_partially_periodic_systems_are_refused():
    row = {"q": [0.3, -0.3], "positions": [[0, 0, 0], [1, 0, 0]], "cell": [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
           "sigma": 1.0, "dl": 2.0, "coulomb": 14.4}
    q = torch.tensor(row["q"], dtype=torch.float64).reshape(-1, 1, 1)
    ex = ReferenceExecutor(Program(meta={}, ops=[], tensors={}),
                           systems={"cell": torch.tensor([row["cell"]], dtype=torch.float64),
                                    "pbc": np.array([[True, True, False]])})
    op = Op("lr_les", ["q"], "e", dict(sigma=1.0, dl=2.0, coulomb=14.4), {})
    with pytest.raises(ValueError, match="partially periodic"):
        ex.op_lr_les(op, {"q": [q], "pos": torch.tensor(row["positions"], dtype=torch.float64)},
                     torch.zeros(2, dtype=torch.long), 1)


# ---------------------------------------------------------------------------------------- native engines

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def _device(device):
    if device == "cuda":
        from support.devices import skip_unless_cuda

        skip_unless_cuda()
    return device


def _close(got, want, tol, what):
    """|got - want| <= tol * max(1, |want|max): relative to the scale of the quantity (CPU and CUDA sum in other
    orders than the reference executor)."""
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    scale = max(1.0, float(np.abs(want).max())) if want.size else 1.0
    err = float(np.abs(got - want).max()) if want.size else 0.0
    assert err <= tol * scale, f"{what}: max error {err:.3e} (scale {scale:.3e})"


def _row_program(row):
    """embed -> lr_les -> energy with the row's charges: one species per distinct charge, no other energy term."""
    values = sorted(set(row["q"]))
    species = [values.index(q) + 1 for q in row["q"]]  # atomic numbers 1.. carry the distinct charges
    program = Program(
        meta={"r_max": 1.0, "sh_lmax": 0, "atomic_numbers": list(range(1, len(values) + 1))},
        ops=[Op("embed", [], "q", {"irreps_out": [[1, 0, 1]]}, {"table": "q"}),
             Op("lr_les", ["q"], "e_les", {"sigma": row["sigma"], "dl": row["dl"], "coulomb": row["coulomb"]}, {}),
             Op("energy", ["e_les"], "E", {"scale": 1.0, "shift": 0.0, "n_scaled": 0}, {"e0": "e0"})],
        tensors={"q": np.asarray(values, dtype=np.float64)[:, None], "e0": np.zeros(len(values))})
    periodic = bool(np.any(row["cell"]))
    atoms = Atoms(numbers=species, positions=row["positions"], cell=row["cell"], pbc=periodic)
    return program, atoms


def _graph_call(tm, atoms_list, node_energy=False, forces=True):
    from turbomace.neighbors import build_graph

    g, cells, pbcs = build_graph(atoms_list, tm.r_max, tm.species_of)
    return tm.compute_graph(g, forces=forces, virial=forces, node_energy=node_energy, cells=cells, pbc=pbcs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("row", ROWS, ids=[r["name"] for r in ROWS])
def test_native_kernel_rows(row, device):
    """The native op against the pinned les energies and derivatives (fixed charges) and the reference executor's
    per-atom split."""
    from turbomace import load

    program, atoms = _row_program(row)
    tm = load(program, radial="exact", device=_device(device))
    res = _graph_call(tm, [atoms], node_energy=True)
    assert float(res["energy"][0]) == pytest.approx(row["energy"], rel=1e-11, abs=1e-11)
    _close(-res["forces"], row["grad_positions"], 1e-10, "forces")
    _close(res["dE_dstrain"][0], np.asarray(row["grad_strain"]), 1e-10, "strain derivative")
    ref = compute_atoms(program, [atoms], node_energy=True)
    _close(res["les_node_energy"], ref["les_node_energy"], 1e-12, "les_node_energy")
    _close(res["node_energy"], ref["node_energy"], 1e-12, "node_energy")
    _close(res["latent_charges"], row["q"], 0, "latent_charges")
    assert float(res["les_energy"][0]) == pytest.approx(row["energy"], rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("device", DEVICES)
def test_native_refuses_partially_periodic_systems(device):
    from turbomace import load

    row = next(r for r in ROWS if r["name"] == "periodic_triclinic")
    program, atoms = _row_program(row)
    atoms.pbc = [True, True, False]
    tm = load(program, radial="exact", device=_device(device))
    with pytest.raises(ValueError, match="partially periodic"):
        tm.compute([atoms])


@needs_oracle
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_native_matches_reference(device, precision):
    """load() runs MACELES: the native engine against the reference evaluation (itself equal to mace-torch) on a
    crystal, a small triclinic cell and an open molecule, alone and batched; fp32 to its own contract."""
    from turbomace import load

    model = _model(les_arguments={"use_atomwise": False, "sigma": 1.4, "dl": 1.7, "output_scale": 0.2})
    program = export_model(model)
    tm = load(program, radial="exact", device=_device(device), precision=precision)
    structures = sample_structures()
    tol = {"fp64": (1e-10, 1e-9, 1e-10, 1e-10), "fp32": (1e-5, 1e-4, 1e-5, 1e-5)}[precision]
    for atoms_list in [[a] for a in structures] + [structures]:
        ref = compute_atoms(program, atoms_list, node_energy=True)
        res = tm.compute(atoms_list, node_energy=True)
        e_tol, f_tol, s_tol, q_tol = tol
        _close(res["energy"], ref["energy"], e_tol * max(len(a) for a in atoms_list), "energy")
        _close(res["forces"], ref["forces"], f_tol, "forces")
        periodic = [i for i, a in enumerate(atoms_list) if all(a.pbc)]
        _close(res["stress"][periodic], ref["stress"][periodic], s_tol, "stress")
        _close(res["latent_charges"], ref["latent_charges"], q_tol, "latent_charges")
        _close(res["les_energy"], ref["les_energy"], e_tol * 10, "les_energy")
        _close(res["les_node_energy"], ref["les_node_energy"], e_tol, "les_node_energy")
        _close(res["node_energy"], ref["node_energy"], e_tol, "node_energy")
        assert np.all(np.abs(ref["les_energy"]) > 1e-3), "the long-range energy must matter in this test"
    if precision == "fp64":  # deterministic run to run (CUDA: TM_DETERMINISTIC=1, tests/conftest.py)
        again = tm.compute(structures)
        first = tm.compute(structures)
        for key in ("energy", "forces", "stress", "latent_charges", "les_energy"):
            assert np.array_equal(again[key], first[key]), key


@needs_oracle
@pytest.mark.parametrize("device", DEVICES)
def test_native_finite_differences(device):
    """Native forces (including the dE/dq dq/dr term through the charge readouts) and the strain derivative against
    central differences of the native energy."""
    from turbomace import load

    tm = load(export_model(_model(seed=5)), radial="exact", device=_device(device))
    for index in (0, 2):  # the crystal (k-space) and the open molecule (pair sum)
        at = sample_structures()[index]
        ref = _graph_call(tm, [at])
        for i, k in ((0, 0), (1, 2), (len(at) - 1, 1)):
            errs = []
            for h in (1e-3, 1e-4, 1e-5):
                p, m = at.copy(), at.copy()
                p.positions[i, k] += h
                m.positions[i, k] -= h
                fd = -(_graph_call(tm, [p], forces=False)["energy"][0]
                       - _graph_call(tm, [m], forces=False)["energy"][0]) / (2 * h)
                errs.append(abs(fd - ref["forces"][i, k]) / max(1.0, abs(fd)))
            assert min(errs) < 1e-7, (index, i, k, errs)
        if all(at.pbc):
            for a, b in ((0, 0), (2, 2), (0, 1), (1, 2)):
                errs = []
                for eps in (1e-4, 1e-5, 1e-6):
                    vals = []
                    for sgn in (1, -1):
                        strain = np.eye(3)
                        strain[a, b] += sgn * eps / (1 if a == b else 2)
                        strain[b, a] = strain[a, b]
                        s = at.copy()
                        s.set_cell(at.cell.array @ strain, scale_atoms=True)
                        vals.append(_graph_call(tm, [s], forces=False)["energy"][0])
                    fd = (vals[0] - vals[1]) / (2 * eps)
                    errs.append(abs(fd - ref["dE_dstrain"][0][a, b]) / max(1.0, abs(fd)))
                assert min(errs) < 1e-7, (a, b, errs)


@needs_oracle
@pytest.mark.parametrize("device", DEVICES)
def test_native_ase_md_and_relaxation(device):
    """The ASE calculator, MD and relaxation run MACELES and agree with compute(); a CUDA cell that changes between
    calls (another k-vector count) is not replayed from a stale graph."""
    from turbomace import load
    from turbomace.ase import TurboMACECalculator
    from turbomace.md import MD, NVE
    from turbomace.relax import NoCell, Relaxation

    tm = load(export_model(_model(seed=3)), radial="exact", device=_device(device))
    cpu = tm if device == "cpu" else load(tm.program, radial="exact")
    structures = sample_structures()
    calc = TurboMACECalculator(tm)
    assert "charges" in calc.implemented_properties
    for at in structures:
        a = at.copy()
        a.calc = calc
        r = cpu.compute([at])
        _close(a.get_potential_energy(), r["energy"][0], 1e-10, "ASE energy")
        _close(a.get_forces(), r["forces"], 1e-9, "ASE forces")
        _close(a.get_charges(), r["latent_charges"], 1e-10, "ASE charges")
        if all(at.pbc):
            _close(a.get_stress(voigt=False), r["stress"][0], 1e-10, "ASE stress")
    a = structures[0].copy()
    a.calc = calc
    for scale in (1.0, 1.08, 0.93, 1.0):  # the k-vector count changes with the cell
        a.set_cell(structures[0].cell.array * scale, scale_atoms=True)
        _close(a.get_potential_energy(), cpu.compute([a])["energy"][0], 1e-10, f"energy at cell scale {scale}")
    ref = [float(tm.compute([at])["energy"][0]) for at in structures]
    res = MD(tm, ensemble=NVE(), log_interval=1, timestep=0.1).run(structures, temperature=50.0, steps=3)
    for r, e in zip(res, ref):
        assert not r.failed
        assert abs(r.log["energy"][0] - e) <= 1e-9 * max(1.0, abs(e))
    rel = Relaxation(tm, cell=NoCell()).run(structures, steps=3)
    assert all(np.isfinite(r.energy) and not r.failed for r in rel)


@needs_oracle
@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_native_trained_maceles_off(device):
    from ase.build import molecule

    from turbomace import load

    path = os.environ.get("TM_MACELES_OFF_MODEL")
    if not path:
        pytest.skip("set TM_MACELES_OFF_MODEL to the released MACELES-OFF small converted checkpoint")
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        program = export_model(torch.load(path, map_location="cpu", weights_only=False).double().eval())
    finally:
        torch.set_default_dtype(original_dtype)
    water = molecule("H2O")
    box = water + water.copy()
    box.positions[3:] += [2.2, 2.1, 2.2]
    box.set_cell([[4.2, 0, 0], [0.17, 4.4, 0], [0.49, 0.2, 4.3]])
    box.pbc = True
    structures = [water, box]
    ref = compute_atoms(program, structures, node_energy=True)
    res = load(program, radial="exact", device=_device(device)).compute(structures, node_energy=True)
    for key, tol in (("energy", 1e-10), ("forces", 1e-9), ("latent_charges", 1e-10), ("les_energy", 1e-10),
                     ("node_energy", 1e-10), ("les_node_energy", 1e-10)):
        _close(res[key], ref[key], tol, key)
    _close(res["stress"][1], ref["stress"][1], 1e-10, "stress")


# --------------------------------------------------------------------------- drivers: torch-sim, committees, PIMD


def _kcount(cell, dl):
    """Reciprocal vectors 0 < |k| <= 2 pi / dl of a cell (rows a, b, c): the count the latent Ewald op sums."""
    kc = 2 * np.pi / dl
    recip = 2 * np.pi * np.linalg.inv(np.asarray(cell, dtype=float)).T
    n = [int(np.floor(kc * np.linalg.norm(a) / (2 * np.pi))) for a in np.asarray(cell, dtype=float)]
    grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    k2 = ((grid @ recip) ** 2).sum(-1)
    return int(((k2 > 0) & (k2 <= kc * kc * (1 + 1e-12))).sum())


def _kscales(cell, dl):
    """The cell scales closest to 1 above and below it (within 3%, inside a 1 A skin's strain bound) at which the
    reciprocal-vector count differs from the unscaled cell's and from each other's."""
    cell = np.asarray(cell, dtype=float)
    n0 = _kcount(cell, dl)
    up = next(s for s in np.linspace(1.001, 1.03, 59) if _kcount(cell * s, dl) != n0)
    down = next(s for s in np.linspace(0.999, 0.97, 59) if _kcount(cell * s, dl) not in (n0, _kcount(cell * up, dl)))
    return float(up), float(down)


@pytest.fixture(scope="module")
def les_program():
    if oracle_skip():
        pytest.skip(oracle_skip())
    return export_model(_model(seed=3))


def _open_molecule():
    mol = sample_structures()[2].copy()
    mol.pbc = False
    mol.center(vacuum=6.0)
    return mol


@pytest.mark.parametrize("device", DEVICES)
def test_native_torchsim_matches_compute(les_program, device):
    """TorchSimModel passes the cells and periodic flags: energy, forces, stress, latent charges and the long-range
    energy equal compute() (periodic batch, open molecule); a cell that changes without a neighbour-list rebuild (other
    reciprocal-vector counts, the same graph version) is evaluated afresh, not replayed from a stale CUDA graph."""
    torch_sim = pytest.importorskip("torch_sim")
    from turbomace import load
    from turbomace.torchsim import TorchSimModel

    tm = load(les_program, radial="exact", device=_device(device))
    dev = torch.device(device)
    model = TorchSimModel(tm, per_atom_energies=True)
    periodic = [a for a in sample_structures() if all(a.pbc)]
    for atoms_list in (periodic, [_open_molecule()]):
        ref = tm.compute(atoms_list, node_energy=True)
        out = model(torch_sim.io.atoms_to_state(atoms_list, device=dev, dtype=torch.float64))
        _close(out["energy"].cpu(), ref["energy"], 1e-10, "energy")
        _close(out["forces"].cpu(), ref["forces"], 1e-9, "forces")
        _close(out["latent_charges"].cpu(), ref["latent_charges"], 1e-10, "latent_charges")
        _close(out["les_energy"].cpu(), ref["les_energy"], 1e-10, "les_energy")
        _close(out["les_node_energy"].cpu(), ref["les_node_energy"], 1e-10, "les_node_energy")
        _close(out["energies"].cpu(), ref["node_energy"], 1e-10, "energies")
        if all(atoms_list[0].pbc):
            _close(out["stress"].cpu(), ref["stress"], 1e-10, "stress")
        assert np.all(np.abs(ref["les_energy"]) > 1e-3), "the long-range energy must matter in this test"
    dl = les_program.meta["les"]["dl"]
    base = periodic[0]
    model = TorchSimModel(tm, skin=1.0)
    counts, versions = [], []
    up, down = _kscales(base.cell.array, dl)
    for scale in (1.0, up, down, 1.0):
        a = base.copy()
        a.set_cell(base.cell.array * scale, scale_atoms=True)
        out = model(torch_sim.io.atoms_to_state([a], device=dev, dtype=torch.float64))
        ref = tm.compute([a])
        counts.append(_kcount(a.cell.array, dl))
        versions.append(model._cache["version"])
        _close(out["energy"].cpu(), ref["energy"], 1e-10, f"energy at cell scale {scale}")
        _close(out["forces"].cpu(), ref["forces"], 1e-9, f"forces at cell scale {scale}")
        _close(out["stress"].cpu(), ref["stress"], 1e-10, f"stress at cell scale {scale}")
    assert len(set(versions)) == 1, "the cell changes must not rebuild the neighbour list in this test"
    assert len(set(counts)) == 3, f"the reciprocal-vector count must change with the cell, got {counts}"


@pytest.mark.parametrize("device", DEVICES)
def test_native_committee_of_maceles_models(device):
    """A Committee of MACELES models: the means, members and variances equal separate compute() calls, also for the
    latent charges and the long-range energy; with a plain member those are left out; its ASE calculator returns the
    mean latent charges; MD runs on the mean."""
    if oracle_skip():
        pytest.skip(oracle_skip())
    from support.helpers import make_model

    from turbomace import Committee, load
    from turbomace.committee import CommitteeCalculator
    from turbomace.md import MD, NVE

    dev = _device(device)
    members = [load(export_model(_model(seed=s)), radial="exact", device=dev) for s in (3, 5)]
    structures = sample_structures()
    committee = Committee(members)
    out = committee.compute(structures, node_energy=True)
    sep = [m.compute(structures, node_energy=True) for m in members]
    for key in ("energy", "forces", "stress", "node_energy", "latent_charges", "les_energy", "les_node_energy"):
        comm = np.stack([np.asarray(r[key]) for r in sep])
        _close(out[key + "_comm"], comm, 1e-10, key + "_comm")
        _close(out[key], comm.mean(0), 1e-10, key)
        _close(out[key + "_var"], comm.var(0), 1e-10, key + "_var")
    single = committee.compute(structures[0])
    assert isinstance(single["les_energy"], float) and isinstance(single["energy"], float)

    plain = load(export_model(make_model(zs=(1, 6, 8))), radial="exact", device=dev)
    mixed = Committee([members[0], plain]).compute(structures)
    assert not any(k.startswith(("latent_charges", "les_")) for k in mixed)
    _close(mixed["energy"], (sep[0]["energy"] + plain.compute(structures)["energy"]) / 2, 1e-10, "mixed energy")

    a = structures[0].copy()
    a.calc = CommitteeCalculator(committee)
    _close(a.get_charges(), out["latent_charges"][:len(a)], 1e-10, "ASE charges")
    _close(a.get_potential_energy(), out["energy"][0], 1e-10, "ASE energy")

    res = MD(committee, ensemble=NVE(), log_interval=1, timestep=0.1).run(structures, temperature=50.0, steps=3)
    for r, e in zip(res, out["energy"]):
        assert not r.failed
        assert abs(r.log["energy"][0] - e) <= 1e-9 * max(1.0, abs(e))


@pytest.mark.parametrize("device", DEVICES)
def test_native_pimd_beads_are_independent_maceles_systems(les_program, device):
    """Each bead of each walker is its own MACELES system: the bead energies and forces equal compute() on the bead's
    positions (a periodic crystal and an open molecule), also in microbatches and, with variable cells, after the
    cells change without a neighbour-list rebuild."""
    from support.pimd_helpers import state_from

    from turbomace import load
    from turbomace.pimd.forces import BeadForces, bead_inputs

    tm = load(les_program, radial="exact", device=_device(device))
    cpu = load(les_program, radial="exact")  # its own engine: compute() would replace the adapter's owned graph
    items = [sample_structures()[0], _open_molecule()]
    st = state_from(items, 3, device=device)
    rng = np.random.default_rng(7)
    st.q += torch.as_tensor(rng.normal(scale=0.02, size=st.q.shape), device=st.q.device)

    def check(adapter, state, what):
        energy, forces, _ = adapter(state)
        for s in range(state.P):
            for w, ref in enumerate(items):
                sl = slice(state.offsets[w], state.offsets[w + 1])
                a = ref.copy()
                a.positions = state.q[s, sl].cpu().numpy()
                a.set_cell(state.cells[w].cpu().numpy())
                r = cpu.compute([a])
                _close(energy[s, w].cpu(), r["energy"][0], 1e-10, f"{what} energy bead {s} walker {w}")
                _close(forces[s, sl].cpu(), r["forces"], 1e-9, f"{what} forces bead {s} walker {w}")

    for budget in (None, len(items[0])):
        check(BeadForces(tm, st, max_atoms=budget, **bead_inputs(tm, items)), st, f"budget {budget}")
    adapter = BeadForces(tm, st, fixed_cell=False, **bead_inputs(tm, items))
    adapter(st)
    version = adapter.parts[0]["graph"]["version"]
    dl = les_program.meta["les"]["dl"]
    cell0, q0 = st.cells.clone(), st.q.clone()
    counts = [_kcount(cell0[0].cpu().numpy(), dl)]
    for scale in _kscales(cell0[0].cpu().numpy(), dl):
        cells = cell0.clone()
        cells[0] = cell0[0] * scale
        st.cells.copy_(cells)
        st.q.copy_(q0)
        st.q[:, :len(items[0])] *= scale
        counts.append(_kcount(cells[0].cpu().numpy(), dl))
        adapter.set_cells(st.cells)
        check(adapter, st, f"cell scale {scale}")
        assert adapter.parts[0]["graph"]["version"] == version, "no neighbour-list rebuild in this test"
    assert len(set(counts)) == 3, counts


@pytest.mark.parametrize("device", DEVICES)
def test_native_pimd_runs_maceles(les_program, device):
    """Path-integral MD of a MACELES model: a short run (crystal and molecule, P = 4), its first potential energy the
    mean bead energy; on CUDA the same trajectory as the CPU engine."""
    from turbomace import load
    from turbomace.pimd import pimd

    items = [sample_structures()[0], _open_molecule()]
    kw = dict(beads=4, temperature=100.0, timestep=0.1, steps=6, seed=1, log_interval=1, init="classical",
              thermostat=None)
    cpu = pimd([a.copy() for a in items], load(les_program, radial="exact"), **kw)
    for r, at in zip(cpu, items):
        assert not r.failed and np.isfinite(r.beads).all()
        e = float(load(les_program, radial="exact").compute([at])["energy"][0])
        assert abs(r.log["potential"][0] - e) <= 1e-9 * max(1.0, abs(e))
    if device == "cuda":
        gpu = pimd([a.copy() for a in items], load(les_program, radial="exact", device=_device(device)), **kw)
        for a, b in zip(cpu, gpu):
            np.testing.assert_allclose(b.beads, a.beads, rtol=0, atol=1e-8)
            scale = max(1.0, float(np.abs(a.log["potential"]).max()))
            np.testing.assert_allclose(b.log["potential"], a.log["potential"], rtol=0, atol=1e-9 * scale)

# ------------------------------------------------------------------------- Metal: the op on the host in fp64


@pytest.mark.metal
@pytest.mark.parametrize("row", ROWS, ids=[r["name"] for r in ROWS])
def test_native_metal_kernel_rows(row):
    """The Metal engine runs lr_les on the host in float64, as the polar ops (fixed charges, no les needed): the pinned
    energies and derivatives within the float32 rounding of the charges and per-atom energies the GPU holds."""
    from support.devices import skip_unless_metal

    from turbomace import load

    skip_unless_metal()
    program, atoms = _row_program(row)
    tm = load(program, radial="exact", device="metal", precision="fp32")
    res = tm.compute([atoms], node_energy=True)
    assert float(res["energy"][0]) == pytest.approx(row["energy"], rel=1e-6, abs=1e-6)
    _close(-res["forces"], row["grad_positions"], 1e-6, "forces")
    if bool(np.any(row["cell"])):
        vol = abs(np.linalg.det(np.asarray(row["cell"], dtype=float)))
        _close(res["stress"] * vol, np.asarray(row["grad_strain"]), 1e-6, "strain derivative")
    _close(res["latent_charges"], row["q"], 1e-7, "latent_charges")
    _close(res["les_node_energy"], compute_atoms(program, [atoms], node_energy=True)["les_node_energy"], 1e-6,
           "les_node_energy")


@needs_oracle
@pytest.mark.metal
def test_native_metal_matches_reference():
    """A synthetic MACELES on the Metal engine (fp32) against the reference evaluation, to the fp32 gates of the CPU and
    CUDA engines."""
    from support.devices import skip_unless_metal

    from turbomace import load

    skip_unless_metal()
    model = _model(les_arguments={"use_atomwise": False, "sigma": 1.4, "dl": 1.7, "output_scale": 0.2})
    program = export_model(model)
    tm = load(program, radial="exact", device="metal", precision="fp32")
    structures = sample_structures()
    for atoms_list in [[a] for a in structures] + [structures]:
        ref = compute_atoms(program, atoms_list, node_energy=True)
        res = tm.compute(atoms_list, node_energy=True)
        _close(res["energy"], ref["energy"], 1e-5 * max(len(a) for a in atoms_list), "energy")
        _close(res["forces"], ref["forces"], 1e-4, "forces")
        periodic = [i for i, a in enumerate(atoms_list) if all(a.pbc)]
        _close(res["stress"][periodic], ref["stress"][periodic], 1e-5, "stress")
        _close(res["latent_charges"], ref["latent_charges"], 1e-5, "latent_charges")
        _close(res["les_energy"], ref["les_energy"], 1e-4, "les_energy")

@needs_oracle
@pytest.mark.metal
def test_native_metal_md_and_relaxation():
    """The MD and relaxation drivers with a MACELES model on Metal (fp32; the drivers keep the float64 host state for
    these models) follow the CPU engine in fp64: NVE energies to fp32 rounding per atom over 10 steps, the same
    trajectory to 1e-4 A, and a relaxation that ends at the CPU's energy to fp32 rounding."""
    from support.devices import skip_unless_metal

    from turbomace import load
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, NoCell, Relaxation

    skip_unless_metal()
    program = export_model(_model(seed=3))
    cpu = load(program, radial="exact")
    met = load(program, radial="exact", device="metal", precision="fp32")
    structures = sample_structures()
    kw = dict(ensemble=NVE(), log_interval=1, timestep=0.25, seed=2)
    got = MD(met, **kw).run(structures, temperature=100.0, steps=10)
    want = MD(cpu, **kw).run(structures, temperature=100.0, steps=10)
    for a, b, at in zip(got, want, structures):
        assert not a.failed
        n = len(at)
        scale = max(1.0, np.abs(np.asarray(b.log["energy"])).max() / n)
        assert np.abs(np.asarray(a.log["energy"]) - np.asarray(b.log["energy"])).max() / n <= 1e-5 * scale
        assert np.abs(a.atoms.positions - b.atoms.positions).max() <= 1e-4
    rm = Relaxation(met, optimizer=FIRE(), cell=NoCell()).run(structures, steps=20)
    rc = Relaxation(cpu, optimizer=FIRE(), cell=NoCell()).run(structures, steps=20)
    for a, b, at in zip(rm, rc, structures):
        assert not a.failed and abs(a.energy - b.energy) <= 1e-5 * max(1.0, abs(b.energy))
