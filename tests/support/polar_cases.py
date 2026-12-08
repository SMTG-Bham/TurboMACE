"""Polar (PolarMACE / MACE-POLAR) cases shared by the polar tests: synthetic configurations, structures that
exercise every electrostatic path (k-space crystal, slab correction, real-space molecule, tiny cell without
k-vectors), per-structure charges, spins and fields, and the mace-torch oracle.

The oracle needs graph_longrange and a mace-torch whose PolarMACE runs with it (0.3.17 or later;
mace-torch 0.3.16 calls graph_longrange 0.4.4 with an older signature). ``oracle_skip()`` gives the reason when it
is missing; run the tests with both on the path (on the workstation: ``PYTHONPATH=$PWD/.conda/oracle``).
"""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk

from support.helpers import sample_structures

CONFIGS = {
    "dipoles": {},
    "charges_only": dict(multipoles_l=0, field_l=0, widths=(1.5,)),
    "dipoles_scalar_field": dict(multipoles_l=1, field_l=0),
    "charges_one_step": dict(multipoles_l=0, field_l=1, recursion_steps=1, local_electron_energy=False),
    "si_flags": dict(electrostatic_si=False, field_si=True, kspace_cutoff_factor=1.3),
}

# total charge, spin multiplicity and external field per structure of structures()
INPUTS = {
    "total_charge": [1.0, -1.0, 0.0, 2.0, 0.0],
    "total_spin": [2.0, 1.0, 3.0, 1.0, 1.0],
    "external_field": [[0.1, -0.2, 0.05], [0.0, 0.0, 0.0], [0.02, 0.0, -0.1], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]],
}


def structures():
    """A rattled crystal, an open molecule, a TTF slab, a larger crystal and a cell too small for k-vectors."""
    s = sample_structures()
    rng = np.random.default_rng(1)
    slab = bulk("C", "diamond", a=3.57, cubic=True)
    slab.set_atomic_numbers(rng.choice((1, 6, 8), size=len(slab)))
    slab.rattle(0.1, seed=3)
    slab.set_cell(np.diag([3.57, 3.7, 14.0]), scale_atoms=False)
    slab.pbc = (True, True, False)
    big = bulk("C", "diamond", a=3.57, cubic=True) * (2, 1, 1)
    big.set_atomic_numbers(rng.choice((1, 6, 8), size=len(big)))
    big.rattle(0.1, seed=5)
    return [s[0], s[2], slab, big, s[1]]


def with_inputs(atoms_list, index=None):
    """Copies of the structures with INPUTS in ``atoms.info`` (``index`` picks the inputs of one structure)."""
    out = []
    for i, at in enumerate(atoms_list):
        j = i if index is None else index
        a = at.copy()
        a.info["total_charge"] = INPUTS["total_charge"][j]
        a.info["total_spin"] = INPUTS["total_spin"][j]
        a.info["external_field"] = list(INPUTS["external_field"][j])
        out.append(a)
    return out


def oracle_skip():
    """None when the mace-torch PolarMACE oracle runs, else the reason to skip."""
    try:
        import torch

        from turbomace._testing import make_polar_model

        torch.set_default_dtype(torch.float64)
        m = make_polar_model(num_interactions=1, recursion_steps=1)
        oracle(m, [Atoms("HO", positions=[[0, 0, 0], [0.97, 0, 0]], cell=np.eye(3) * 20)])
    except ImportError as exc:
        return f"PolarMACE oracle unavailable ({exc}); put graph_longrange and mace-torch >= 0.3.17 on the path"
    except TypeError as exc:
        return f"mace-torch PolarMACE does not run with this graph_longrange ({exc}); use mace-torch >= 0.3.17"
    return None


def oracle(model, atoms_list):
    """mace-torch's energies, forces, stress, charges, multipoles and dipoles with the graph it used (charge/spin/field
    from info)."""
    from mace import data as mdata
    from mace.tools import torch_geometric, utils

    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    cfgs = []
    for at in atoms_list:
        cfg = mdata.config_from_atoms(at)
        cfg.head = "Default"
        for k in ("total_charge", "total_spin", "external_field"):
            if at.info.get(k) is not None:
                cfg.properties[k] = at.info[k]
        cfgs.append(mdata.AtomicData.from_config(cfg, z_table=z_table, cutoff=float(model.r_max), heads=["Default"]))
    b = torch_geometric.batch.Batch.from_data_list(cfgs)
    out = model(b.to_dict(), compute_force=True, compute_stress=True, training=False)
    return {
        "energy": out["energy"].detach().numpy(),
        "forces": out["forces"].detach().numpy(),
        "stress": out["stress"].detach().numpy().reshape(-1, 3, 3),
        "charges": out["charges"].detach().numpy(),
        "density_coefficients": out["density_coefficients"].detach().numpy(),  # [q, p_y, p_z, p_x] per atom
        "dipole": out["dipole"].detach().numpy(),
        "spins": out["spins"].detach().numpy(),
        "spin_charge_density": out["spin_charge_density"].detach().numpy(),  # (N, 2, [q, p_y, p_z, p_x])
        "batch": b,
    }


def graph_inputs(o, atoms_list):
    """The oracle's graph as a turbomace Graph plus the polar keyword arguments of compute_graph."""
    from turbomace import Graph

    b = o["batch"]
    cell = b["cell"].numpy().reshape(-1, 3, 3)
    snd, rcv = b["edge_index"].numpy()
    sh = np.einsum("ei,eij->ej", b["unit_shifts"].numpy(), cell[b["batch"].numpy()[snd]])
    g = Graph(positions=b["positions"].detach().numpy(), species=b["node_attrs"].argmax(-1).numpy().astype(np.int32),
              system=b["batch"].numpy().astype(np.int32), sender=snd.astype(np.int32),
              receiver=rcv.astype(np.int32), shifts=sh, n_systems=len(atoms_list), version=-1)
    kw = dict(cells=cell, pbc=np.array([at.pbc for at in atoms_list]),
              total_charges=[at.info.get("total_charge", 0.0) for at in atoms_list],
              total_spins=[at.info.get("total_spin", 1.0) for at in atoms_list],
              external_fields=[at.info.get("external_field", [0.0, 0.0, 0.0]) for at in atoms_list])
    return g, kw


def check(at, ref, res, tol_e, tol_f, tol_s, rel=False):
    n = len(at)
    se = max(1.0, abs(float(ref["energy"][0])) / n) if rel else 1.0
    sf = max(1.0, float(np.abs(ref["forces"]).max())) if rel else 1.0
    de = abs(float(res["energy"][0]) - float(ref["energy"][0])) / n
    df = float(np.abs(res["forces"] - ref["forces"]).max())
    assert de <= tol_e * se, (at.get_chemical_formula(), de)
    assert df <= tol_f * sf, (at.get_chemical_formula(), df)
    if all(at.pbc):
        st = res["dE_dstrain"][0] / abs(np.linalg.det(at.cell.array))
        ss = max(1.0, float(np.abs(ref["stress"]).max())) if rel else 1.0
        ds = float(np.abs(st - ref["stress"][0]).max())
        assert ds <= tol_s * ss, (at.get_chemical_formula(), ds)


def check_multipoles(o, res, tol):
    """Charges, Cartesian atomic dipoles and total dipoles against mace-torch, relative to the magnitudes."""
    dc = o["density_coefficients"]
    p = dc[:, [3, 1, 2]] if dc.shape[1] == 4 else np.zeros((len(dc), 3))  # [q, p_y, p_z, p_x]
    assert res["dipoles"].shape == p.shape
    for k, ref in (("charges", o["charges"]), ("dipoles", p), ("dipole", o["dipole"]), ("spins", o["spins"]),
                   ("spin_charge_density", o["spin_charge_density"])):  # spins: #511
        assert np.shape(res[k]) == np.shape(ref), k
        scale = max(1.0, float(np.abs(ref).max()))
        # the spin outputs are differences of the two spin channels' charges: in fp32 up to 5.8e-5 of the magnitudes from
        # mace-torch on the A100 (CUDA fp32, job 63106956), where the charges themselves stay within 1.2e-5
        ktol = tol * 4 if (k in ("spins", "spin_charge_density") and tol > 1e-8) else tol
        assert float(np.abs(res[k] - ref).max()) <= ktol * scale, (k, float(np.abs(res[k] - ref).max()), scale)


def check_multipoles_alone(tm, g, kw, o, res, precision):
    """The multipoles of one structure against mace-torch, the same with and without gradients (they are kept to
    the end of the call either way)."""
    # fp32: up to 1.2e-5 of the magnitudes from mace-torch (charge equilibration in the field steps)
    check_multipoles(o, res, 1e-10 if precision == "fp64" else 5e-5)
    assert res["dipole"].shape == (1, 3)
    e_only = tm.compute_graph(g, forces=False, virial=False, **kw)
    for k in ("charges", "dipoles", "dipole", "spins", "spin_charge_density"):
        assert np.array_equal(e_only[k], res[k]), k


def check_multipoles_batch(res, single, ats, precision):
    """A batch gives each system the multipoles it gets alone."""
    sys_of = np.repeat(np.arange(len(ats)), [len(at) for at in ats])
    rel = 1e-11 if precision == "fp64" else 1e-4  # fp32: the batch sorts the atoms of all systems together
    for s, r in enumerate(single):
        for k, got in (("charges", res["charges"][sys_of == s]), ("dipoles", res["dipoles"][sys_of == s]),
                       ("dipole", res["dipole"][s:s + 1]), ("spins", res["spins"][sys_of == s]),
                       ("spin_charge_density", res["spin_charge_density"][sys_of == s])):
            assert np.abs(got - r[k]).max() <= rel * max(1.0, float(np.abs(r[k]).max())), (s, k)
