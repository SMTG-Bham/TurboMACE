"""Structure files to distributed atoms (#39): turbomace.domain_decomposition.io.convert, then
DistributedAtoms.load per rank."""

import numpy as np
import pytest


def _system(seed=0):
    """Water with a few ions, some atoms outside the box (molecules kept whole across the boundary)."""
    rng = np.random.default_rng(seed)
    L = np.array([24.0, 20.0, 18.0])
    oh, ang = 0.9572, np.deg2rad(104.52)
    mol = np.array([[0, 0, 0], [oh, 0, 0], [oh * np.cos(ang), oh * np.sin(ang), 0]])
    pos, res, names, sym = [], [], [], []
    for _ in range(300):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        pos += list(mol @ q.T + rng.uniform(-1.0, 1.0, 3) * 0 + rng.uniform(0, 1, 3) * L - 0.5)
        res += ["SOL"] * 3
        names += ["OW", "HW1", "HW2"]
        sym += [8, 1, 1]
    for r, z in (("NA", 11), ("CL", 17)) * 4:
        pos.append(rng.uniform(0, 1, 3) * L)
        res.append(r)
        names.append(r)
        sym.append(z)
    pos = np.array(pos)
    vel = rng.normal(size=pos.shape) * 0.5  # nm/ps
    return L, pos, res, names, np.array(sym), vel


def _write_gro(path, L, pos, res, names, vel):
    with open(path, "w") as f:
        f.write("test system\n%5d\n" % len(pos))
        for i, (p, r, a, v) in enumerate(zip(pos, res, names, vel)):
            f.write("%5d%-5s%5s%5d%8.3f%8.3f%8.3f%8.4f%8.4f%8.4f\n" % (i // 3 + 1, r, a, (i + 1) % 100000,
                                                                     *(p / 10), *v))
        f.write("%10.5f%10.5f%10.5f\n" % tuple(L / 10))


def _load_all(directory, cell, P, dims):
    from turbomace.domain_decomposition import Grid, restart

    grid = Grid(cell, P, 2.0, dims=dims)
    return [restart(directory, grid, r, "cpu")[0] for r in range(P)]


def test_gro_to_blocks_to_any_grid(tmp_path):
    import torch
    from ase import units

    from turbomace.domain_decomposition.io import convert, read_gro

    L, pos, res, names, z, vel = _system()
    gro = tmp_path / "s.gro"
    _write_gro(gro, L, pos, res, names, vel)
    out = tmp_path / "s.tmd"
    info = convert(read_gro(str(gro), chunk=200), str(out), per_block=100)  # several chunks and blocks
    assert info["atoms"] == len(pos) and np.prod(info["blocks"]) > 4 and info["elements"] == [1, 8, 11, 17]
    want = np.round(pos / 10, 3) * 10  # what the file holds
    cell = np.diag(L)
    for P, dims in ((1, (1, 1, 1)), (8, (2, 2, 2)), (6, (3, 2, 1))):
        parts = _load_all(str(out), cell, P, dims)
        ids = torch.cat([p.ids for p in parts])
        assert len(ids) == len(pos) and torch.equal(torch.sort(ids).values, torch.arange(len(pos)))
        o = torch.argsort(ids)
        unwrapped = torch.cat([p.positions + p.image.double() @ torch.as_tensor(cell) for p in parts])[o]
        assert np.allclose(unwrapped.numpy(), want, atol=1e-9, rtol=0)
        assert np.array_equal(torch.cat([p.numbers for p in parts])[o].numpy(), z)
        v = torch.cat([p.velocities for p in parts])[o].numpy()
        assert np.allclose(v, np.round(vel, 4) * 0.01 / units.fs, rtol=1e-12, atol=1e-12)
        for r, p in enumerate(parts):  # every atom on its owner, inside the cell
            assert bool((p.grid.owner(p.frac()) == r).all())
    assert np.any(want < 0)  # some atoms were outside the box: wrapped with image counters


def test_pdb_to_blocks(tmp_path):
    import torch
    from ase import Atoms
    from ase.io import write

    from turbomace.domain_decomposition.io import convert, read_pdb

    L, pos, res, names, z, _ = _system(1)
    a = Atoms(numbers=z, positions=pos, cell=np.diag(L), pbc=True)
    write(tmp_path / "s.pdb", a)
    convert(read_pdb(str(tmp_path / "s.pdb"), chunk=250), str(tmp_path / "s.tmd"), per_block=120)
    parts = _load_all(str(tmp_path / "s.tmd"), np.diag(L), 4, (2, 2, 1))
    ids = torch.cat([p.ids for p in parts])
    o = torch.argsort(ids)
    assert np.array_equal(torch.cat([p.numbers for p in parts])[o].numpy(), z)
    unwrapped = torch.cat([p.positions + p.image.double() @ torch.as_tensor(np.diag(L)) for p in parts])[o]
    assert np.allclose(unwrapped.numpy(), np.round(pos, 3), atol=1e-9, rtol=0)
    assert parts[0].velocities is None


def _masses_by_id(directory, L):
    import torch

    parts = _load_all(directory, np.diag(L), 4, (2, 2, 1))
    ids = torch.cat([p.ids for p in parts])
    return torch.cat([p.masses for p in parts])[torch.argsort(ids)].numpy()


def test_per_atom_masses_through_the_out_of_core_path(tmp_path):
    """#514: read_gro, read_pdb and convert take per-atom masses (here hydrogen mass repartitioning of the waters,
    from an in-memory ase.Atoms, as the docs recommend); the default stays the per-element masses."""
    from ase import Atoms
    from ase.data import atomic_masses
    from ase.io import write

    from turbomace.domain_decomposition.io import convert, read_gro, read_pdb
    from turbomace.md import repartition_masses

    L, pos, res, names, z, vel = _system()
    gro = tmp_path / "s.gro"
    _write_gro(gro, L, pos, res, names, vel)
    pbc_atoms = Atoms(numbers=z, positions=np.round(pos / 10, 3) * 10, cell=np.diag(L), pbc=True)
    rep = repartition_masses(pbc_atoms).get_masses()
    assert (rep == 3.024).sum() > 500 and rep.sum() == pytest.approx(pbc_atoms.get_masses().sum())
    # default: per-element masses, unchanged
    convert(read_gro(str(gro), chunk=200), str(tmp_path / "d.tmd"), per_block=100)
    assert np.array_equal(_masses_by_id(str(tmp_path / "d.tmd"), L), atomic_masses[z])
    # read_gro(masses=array) over several chunks, and a .npy path (memory-mapped)
    convert(read_gro(str(gro), chunk=200, masses=rep), str(tmp_path / "a.tmd"), per_block=100)
    assert np.array_equal(_masses_by_id(str(tmp_path / "a.tmd"), L), rep)
    np.save(tmp_path / "m.npy", rep)
    convert(read_gro(str(gro), chunk=130, masses=str(tmp_path / "m.npy")), str(tmp_path / "b.tmd"), per_block=100)
    assert np.array_equal(_masses_by_id(str(tmp_path / "b.tmd"), L), rep)
    # convert(masses=array) on a source without masses, and read_pdb(masses=)
    convert(read_gro(str(gro), chunk=200), str(tmp_path / "c.tmd"), per_block=100, masses=rep)
    assert np.array_equal(_masses_by_id(str(tmp_path / "c.tmd"), L), rep)
    write(tmp_path / "s.pdb", pbc_atoms)
    convert(read_pdb(str(tmp_path / "s.pdb"), chunk=250, masses=rep), str(tmp_path / "p.tmd"), per_block=120)
    assert np.array_equal(_masses_by_id(str(tmp_path / "p.tmd"), L), rep)
    # per-element dict still works
    convert(read_gro(str(gro), chunk=200), str(tmp_path / "e.tmd"), per_block=100, masses={1: 2.014})
    assert np.array_equal(_masses_by_id(str(tmp_path / "e.tmd"), L), np.where(z == 1, 2.014, atomic_masses[z]))
    # errors: wrong length, bad values, both kinds at once
    with pytest.raises(ValueError, match="values for"):
        convert(read_gro(str(gro), chunk=200, masses=rep[:-1]), str(tmp_path / "x.tmd"), per_block=100)
    with pytest.raises(ValueError, match="values for"):
        convert(read_gro(str(gro), chunk=200, masses=np.append(rep, 1.0)), str(tmp_path / "x.tmd"), per_block=100)
    with pytest.raises(ValueError, match="positive"):
        convert(read_gro(str(gro), chunk=200, masses=rep * 0), str(tmp_path / "x.tmd"), per_block=100)
    with pytest.raises(ValueError, match="per-element"):
        convert(read_gro(str(gro), chunk=200, masses=rep), str(tmp_path / "x.tmd"), per_block=100, masses={1: 2.0})


@pytest.mark.parametrize("res,name,sym", [("ALA", "CA", "C"), ("CA", "CA", "Ca"), ("SOL", "HW1", "H"),
                                          ("TIP3", "OH2", "O"), ("SOD", "SOD", "Na"), ("CLA", "CLA", "Cl"),
                                          ("LYS", "1HZ", "H"), ("ARG", "NE", "N"), ("LIG", "CL1", "Cl"),
                                          ("CYS", "SG", "S")])
def test_gro_element_names(res, name, sym):
    from turbomace.domain_decomposition.io import _element_from_names

    assert _element_from_names(res, name, None) == sym
