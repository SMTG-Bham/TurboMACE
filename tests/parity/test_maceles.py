"""MACELES (latent Ewald summation) against mace-torch with the ``les`` package as the oracle (#544).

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


# ---------------------------------------------------------------------------------------- native engines (#544)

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
    if precision == "fp64":  # deterministic run to run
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
