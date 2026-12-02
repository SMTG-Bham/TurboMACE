"""The opt-in particle-mesh path of the native MACELES ``lr_les`` op (#544, ``TM_LES_MESH``).

The mesh path keeps the direct sum's k-sphere and Gaussian and estimates the structure factors by smooth particle-mesh
Ewald, so it agrees with the direct sum to a tolerance set by the spline order and the oversampling, not bit for bit.
These tests check that tolerance (energy, forces, strain derivative, per-atom energies, which carry dE/dq), that the
error falls with the order and the mesh, that the mesh path's own derivatives are exact (finite differences), and that
the systems it does not select keep the direct sum's bits.
"""

import numpy as np
import pytest
from ase import Atoms

from turbomace.program import Op, Program

from parity.test_maceles import _close, _device, _graph_call, _model, needs_oracle

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
CHARGES = [0.61, -0.47, 0.23, -0.85]  # non-neutral on purpose


def _program(sigma=1.0, dl=2.0, coulomb=14.4):
    """embed -> lr_les -> energy: four species with fixed charges, no other energy term."""
    return Program(
        meta={"r_max": 1.0, "sh_lmax": 0, "atomic_numbers": [1, 2, 3, 4]},
        ops=[Op("embed", [], "q", {"irreps_out": [[1, 0, 1]]}, {"table": "q"}),
             Op("lr_les", ["q"], "e_les", {"sigma": sigma, "dl": dl, "coulomb": coulomb}, {}),
             Op("energy", ["e_les"], "E", {"scale": 1.0, "shift": 0.0, "n_scaled": 0}, {"e0": "e0"})],
        tensors={"q": np.asarray(CHARGES)[:, None], "e0": np.zeros(4)})


def _crystal(n=240, seed=1, cell=((14.0, 0.0, 0.0), (3.1, 13.2, 0.0), (-2.3, 1.7, 15.1))):
    rng = np.random.default_rng(seed)
    cell = np.asarray(cell)
    frac = rng.random((n, 3)) * 1.2 - 0.1  # some atoms outside the cell
    return Atoms(numbers=rng.integers(1, 5, n), positions=frac @ cell, cell=cell, pbc=True)


def _load(program, device, monkeypatch, mesh=None, order=None, oversample=None):
    from turbomace import load

    for key, value in (("TM_LES_MESH", mesh), ("TM_LES_MESH_ORDER", order), ("TM_LES_MESH_OVERSAMPLE", oversample)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(value))
    return load(program, radial="exact", device=_device(device))


def _errors(got, want):
    """Relative errors: energy over |E|, the others over the largest entry of the direct result."""
    rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())
    return {"energy": float(abs(got["energy"][0] - want["energy"][0]) / abs(want["energy"][0])),
            "forces": rel(got["forces"], want["forces"]),
            "strain": rel(got["dE_dstrain"][0], want["dE_dstrain"][0]),
            "les_node_energy": rel(got["les_node_energy"], want["les_node_energy"])}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sigma,dl", [(1.0, 2.0), (1.4, 1.7)])
def test_mesh_matches_direct_sum_within_documented_tolerance(device, sigma, dl, monkeypatch):
    """Default order 10, oversampling 2: within 1e-6 (energy), 1e-5 of the largest force, strain entry and per-atom
    energy (docs/guide/maceles.md states these). The per-atom energies are q phi / 2 - c_s q^2: phi is dE/dq."""
    program = _program(sigma, dl)
    atoms = _crystal()
    direct = _graph_call(_load(program, device, monkeypatch), [atoms], node_energy=True)
    mesh = _graph_call(_load(program, device, monkeypatch, mesh=1), [atoms], node_energy=True)
    err = _errors(mesh, direct)
    assert err["energy"] < 1e-6, err
    assert err["forces"] < 1e-5 and err["strain"] < 1e-5 and err["les_node_energy"] < 1e-5, err
    assert err["forces"] > 0, "the mesh path did not run"
    assert float(mesh["les_energy"][0]) == pytest.approx(float(mesh["energy"][0]), rel=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_error_falls_with_order_and_oversampling(device, monkeypatch):
    program = _program()
    atoms = _crystal()
    direct = _graph_call(_load(program, device, monkeypatch), [atoms], node_energy=True)
    errs = []
    for order, over in ((6, 1.5), (8, 2), (10, 2), (12, 3)):
        mesh = _graph_call(_load(program, device, monkeypatch, mesh=1, order=order, oversample=over), [atoms],
                           node_energy=True)
        errs.append(_errors(mesh, direct))
    for key in errs[0]:
        values = [e[key] for e in errs]
        assert all(b < a for a, b in zip(values, values[1:])), (key, values)
    assert errs[-1]["energy"] < 1e-10 and errs[-1]["forces"] < 1e-9, errs[-1]


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_derivatives_are_exact_derivatives_of_the_mesh_energy(device, monkeypatch):
    tm = _load(_program(), device, monkeypatch, mesh=1, order=8)
    # no sphere extent near an integer: the mesh size, which follows the extents, must not change within the steps
    at = _crystal(n=120, seed=4, cell=((14.3, 0.0, 0.0), (3.1, 13.7, 0.0), (-2.3, 1.7, 15.3)))
    ref = _graph_call(tm, [at])
    energy = lambda s: _graph_call(tm, [s], forces=False)["energy"][0]
    for i, k in ((0, 0), (7, 2), (len(at) - 1, 1)):
        errs = []
        for h in (1e-3, 1e-4, 1e-5):
            p, m = at.copy(), at.copy()
            p.positions[i, k] += h
            m.positions[i, k] -= h
            fd = -(energy(p) - energy(m)) / (2 * h)
            errs.append(abs(fd - ref["forces"][i, k]) / max(1.0, abs(fd)))
        assert min(errs) < 1e-7, (i, k, errs)
    # a reciprocal vector crossing the sphere, or a sphere extent crossing an integer (another mesh), makes the energy
    # jump: the smallest error over three steps, as for the direct sum (test_maceles)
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
                vals.append(energy(s))
            fd = (vals[0] - vals[1]) / (2 * eps)
            errs.append(abs(fd - ref["dE_dstrain"][0][a, b]) / max(1.0, abs(fd)))
        assert min(errs) < 1e-7, (a, b, errs)

@pytest.mark.parametrize("device", DEVICES)
def test_threshold_selects_systems_and_keeps_the_others_bits(device, monkeypatch):
    """A batch of a large periodic cell (mesh), a small periodic cell below the threshold and an open molecule (both
    the direct sums): the latter two equal the direct-only run bit for bit on the CPU. On CUDA the per-atom k-space
    sums are chunked by the batch's largest k-vector count, which the large cell no longer sets: rounding level."""
    program = _program()
    big = _crystal(n=200, seed=2)
    small = Atoms(numbers=[1, 2, 3, 4], positions=[[0, 0, 0], [1.4, 0.2, 0], [0.3, 1.6, 0.4], [2.0, 2.1, 1.1]],
                  cell=[[4.0, 0, 0], [0.3, 4.4, 0], [0.2, 0.1, 5.0]], pbc=True)
    mol = Atoms(numbers=[1, 2, 4], positions=[[0, 0, 0], [1.2, 0, 0], [0.1, 1.3, 0.2]])
    batch = [small, big, mol]
    direct = _graph_call(_load(program, device, monkeypatch), batch, node_energy=True)
    mixed = _graph_call(_load(program, device, monkeypatch, mesh=50), batch, node_energy=True)
    n0, n1 = len(small), len(small) + len(big)
    same = np.testing.assert_array_equal if device == "cpu" else (
        lambda x, y, err_msg="": _close(x, y, 1e-13, err_msg))
    for key in ("forces", "les_node_energy"):
        same(mixed[key][:n0], direct[key][:n0], err_msg=key)
        same(mixed[key][n1:], direct[key][n1:], err_msg=key)
    for s in (0, 2):
        same(mixed["energy"][s], direct["energy"][s], err_msg="energy")
        same(mixed["dE_dstrain"][s], direct["dE_dstrain"][s], err_msg="strain")
    assert not np.array_equal(mixed["forces"][n0:n1], direct["forces"][n0:n1]), "the large cell took the direct sum"
    _close(mixed["forces"][n0:n1], direct["forces"][n0:n1], 1e-5, "mesh forces")


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_off_values_are_the_direct_sum(device, monkeypatch):
    program = _program()
    atoms = _crystal(n=60)
    unset = _graph_call(_load(program, device, monkeypatch), [atoms], node_energy=True)
    zero = _graph_call(_load(program, device, monkeypatch, mesh=0), [atoms], node_energy=True)
    above = _graph_call(_load(program, device, monkeypatch, mesh=61), [atoms], node_energy=True)
    for key in ("energy", "forces", "dE_dstrain", "les_node_energy"):
        np.testing.assert_array_equal(zero[key], unset[key], err_msg=key)
        np.testing.assert_array_equal(above[key], unset[key], err_msg=key)


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_is_deterministic_and_follows_cell_changes(device, monkeypatch):
    tm = _load(_program(), device, monkeypatch, mesh=1)
    ref = _load(_program(), device, monkeypatch)
    at = _crystal(n=150, seed=7)
    first = _graph_call(tm, [at])
    again = _graph_call(tm, [at])
    if device == "cpu":  # CUDA spreads with atomics: rounding-level differences run to run
        for key in ("energy", "forces", "dE_dstrain"):
            np.testing.assert_array_equal(first[key], again[key], err_msg=key)
    for scale in (1.07, 0.94, 1.0):  # another mesh, then back
        s = at.copy()
        s.set_cell(at.cell.array * scale, scale_atoms=True)
        err = _errors(_graph_call(tm, [s], node_energy=True), _graph_call(ref, [s], node_energy=True))
        assert err["energy"] < 1e-6 and err["forces"] < 1e-5, (scale, err)


@pytest.mark.parametrize("name,value,message", [
    ("TM_LES_MESH", "yes", "TM_LES_MESH"), ("TM_LES_MESH", "-1", "TM_LES_MESH"),
    ("TM_LES_MESH_ORDER", "7", "even B-spline order"), ("TM_LES_MESH_ORDER", "14", "even B-spline order"),
    ("TM_LES_MESH_OVERSAMPLE", "0.5", "TM_LES_MESH_OVERSAMPLE")])
def test_invalid_mesh_settings_are_refused(name, value, message, monkeypatch):
    from turbomace import load

    monkeypatch.setenv(name, value)
    with pytest.raises(Exception, match=message):
        load(_program(), radial="exact")


@needs_oracle
@pytest.mark.parametrize("device", DEVICES)
def test_synthetic_maceles_forces_with_dq_dr_on_the_mesh(device, monkeypatch):
    """The full model: forces carry dE/dq dq/dr through the charge readouts; mesh against direct on a supercell."""
    from support.helpers import sample_structures

    from turbomace.export.mace_export import export_model

    program = export_model(_model(les_arguments={"use_atomwise": False, "sigma": 1.4, "dl": 1.7,
                                                 "output_scale": 0.2}))
    at = sample_structures()[0].repeat((3, 3, 3))
    at.rattle(0.05, seed=3)
    direct = _load(program, device, monkeypatch).compute([at], node_energy=True)
    mesh = _load(program, device, monkeypatch, mesh=1).compute([at], node_energy=True)
    assert abs(float(direct["les_energy"][0])) > 1e-3
    _close(mesh["les_energy"], direct["les_energy"], 1e-6, "les_energy")
    _close(mesh["energy"], direct["energy"], 1e-6, "energy")
    scale = float(np.abs(direct["forces"]).max())
    assert float(np.abs(mesh["forces"] - direct["forces"]).max()) < 1e-5 * scale
    _close(mesh["stress"], direct["stress"], 1e-6, "stress")
    np.testing.assert_array_equal(mesh["latent_charges"], direct["latent_charges"])
