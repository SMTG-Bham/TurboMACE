"""Structure files to distributed atoms: turbomace.domain_decomposition.io.convert, then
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
    """read_gro, read_pdb and convert take per-atom masses (here hydrogen mass repartitioning of the waters,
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


def test_gro_element_names_beyond_the_rules():
    """Single-atom residues of a two-letter element, an explicit map (atom name or (residue, atom) pair), and an
    atom the rules cannot place."""
    from turbomace.domain_decomposition.io import _element_from_names

    assert _element_from_names("FE", "FE", None) == "Fe"
    assert _element_from_names("MN", "MN", None) == "Mn"
    with pytest.raises(ValueError, match="pass elements="):
        _element_from_names("LIG", "X1", None)
    assert _element_from_names("LIG", "X1", {"X1": "Zn"}) == "Zn"
    assert _element_from_names("LIG", "X1", {("LIG", "X1"): "Se", "X1": "Zn"}) == "Se"  # the pair wins
    assert _element_from_names("SOL", "OW", {"X1": "Zn"}) == "O"  # names not in the map follow the rules


def _chunks(source):
    out = list(source())
    return {k: np.concatenate([c[k] for c in out]) for k in out[0]}, len(out)


def _ase_gro(tmp_path):
    """A triclinic structure written by ASE (9-value .gro box line, velocities)."""
    from ase import Atoms
    from ase.io import write

    cell = np.array([[20.0, 0.0, 0.0], [5.0, 18.0, 0.0], [-3.0, 4.0, 16.0]])  # GROMACS: lower triangular
    rng = np.random.default_rng(0)
    a = Atoms("H8C6N3O3", positions=rng.uniform(-2.0, 18.0, (20, 3)), cell=cell, pbc=True)
    a.set_velocities(rng.normal(size=(20, 3)) * 0.01)
    write(tmp_path / "t.gro", a)
    return tmp_path / "t.gro"


def test_triclinic_gro_matches_ase(tmp_path):
    from ase.io import read

    from turbomace.domain_decomposition.io import read_gro

    gro = _ase_gro(tmp_path)
    assert len(gro.read_text().splitlines()[-1].split()) == 9
    ref = read(gro)
    src = read_gro(str(gro), chunk=7)
    np.testing.assert_allclose(src.cell, ref.cell.array, rtol=0, atol=1e-12)
    assert src.cell[1, 0] == pytest.approx(5.0) and src.cell[2, 0] == pytest.approx(-3.0)
    got, n_chunks = _chunks(src)
    assert n_chunks == 3
    assert np.array_equal(got["numbers"], ref.numbers)
    np.testing.assert_allclose(got["positions"], ref.positions, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["velocities"], ref.get_velocities(), rtol=1e-12, atol=1e-15)


def test_gro_crlf_ragged_lines_and_unaligned_decimals(tmp_path):
    """The same atoms with CRLF line ends and trailing blanks on some lines read as the plain file does; coordinates
    whose decimal points are not in one column go through numpy's general float conversion."""
    from turbomace.domain_decomposition.io import read_gro

    gro = _ase_gro(tmp_path)
    lines = gro.read_text().splitlines()
    atoms = lines[2:-1]
    ragged = [ln + " " * (i % 3) for i, ln in enumerate(atoms)]
    (tmp_path / "crlf.gro").write_bytes(("\r\n".join(lines[:2] + ragged + lines[-1:]) + "\r\n").encode())
    # %8.2f / %8.4f columns on alternate rows (no velocities): the fast fixed-point path does not apply
    unaligned = []
    for i, ln in enumerate(atoms):
        xyz = [float(ln[20 + 8 * k:28 + 8 * k]) for k in range(3)]
        unaligned.append(ln[:20] + "".join(("%8.2f" if i % 2 else "%8.4f") % x for x in xyz))
    (tmp_path / "unaligned.gro").write_text("\n".join(lines[:2] + unaligned + lines[-1:]) + "\n")

    plain, _ = _chunks(read_gro(str(gro), chunk=6))
    got, _ = _chunks(read_gro(str(tmp_path / "crlf.gro"), chunk=6))
    assert np.array_equal(got["numbers"], plain["numbers"])
    assert np.array_equal(got["positions"], plain["positions"])
    assert np.array_equal(got["velocities"], plain["velocities"])
    got, _ = _chunks(read_gro(str(tmp_path / "unaligned.gro"), chunk=6))
    want = np.array([[float(ln[20 + 8 * k:28 + 8 * k]) for k in range(3)] for ln in unaligned]) * 10.0
    np.testing.assert_allclose(got["positions"], want, rtol=1e-15, atol=0)
    assert "velocities" not in got
    assert np.array_equal(got["numbers"], plain["numbers"])


def test_fixed_floats_fast_and_general_paths():
    from turbomace.domain_decomposition.io import _fixed_floats

    def field(rows):
        return np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1).copy()

    aligned = ["  -1.250", "  12.000", "   0.005", "-100.125"]
    np.testing.assert_allclose(_fixed_floats(field(aligned)), [-1.25, 12.0, 0.005, -100.125], rtol=1e-15, atol=0)
    general = ["   1e-02", "  +3.500", " -2.5000", "     7.0"]  # exponent, plus sign, moved decimal point
    np.testing.assert_array_equal(_fixed_floats(field(general)), [0.01, 3.5, -2.5, 7.0])
    assert _fixed_floats(np.zeros((0, 8), dtype=np.uint8)).shape == (0,)


def _ligand_gro(path):
    pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    _write_gro(path, np.array([12.0, 12.0, 12.0]), pos, ["LIG", "LIG", "SOL"], ["X1", "X2", "OW"], np.zeros_like(pos))
    return pos


def test_gro_with_an_element_map(tmp_path):
    from turbomace.domain_decomposition.io import read_gro

    pos = _ligand_gro(tmp_path / "lig.gro")
    with pytest.raises(ValueError, match="pass elements="):
        list(read_gro(str(tmp_path / "lig.gro"))())
    got, _ = _chunks(read_gro(str(tmp_path / "lig.gro"), elements={"X1": "Zn", "X2": "H", ("LIG", "X2"): "Fe"}))
    assert got["numbers"].tolist() == [30, 26, 8]
    np.testing.assert_allclose(got["positions"], pos, rtol=0, atol=1e-12)


def test_gro_atom_count_past_the_end_of_the_file(tmp_path):
    from turbomace.domain_decomposition.io import read_gro

    _write_gro(tmp_path / "w.gro", np.array([12.0] * 3), np.ones((3, 3)), ["SOL"] * 3, ["OW", "HW1", "HW2"],
               np.zeros((3, 3)))
    assert len(list(read_gro(str(tmp_path / "w.gro"))())[0]["numbers"]) == 3
    # an atom count larger than the file's atom lines (the box line is read as an atom, then the file ends)
    text = (tmp_path / "w.gro").read_text().splitlines()
    text[1] = "%5d" % 5
    (tmp_path / "short.gro").write_text("\n".join(text) + "\n")
    with pytest.raises(ValueError, match="ends before its atoms"):
        list(read_gro(str(tmp_path / "short.gro"))())


def test_pdb_triclinic_first_model_matches_ase(tmp_path):
    from ase import Atoms
    from ase.io import read, write

    from turbomace.domain_decomposition.io import read_pdb

    cell = np.array([[20.0, 0.0, 0.0], [5.0, 18.0, 0.0], [-3.0, 4.0, 16.0]])
    rng = np.random.default_rng(3)
    a = Atoms("H8C6N3O3Fe", positions=rng.uniform(0, 15, (21, 3)), cell=cell, pbc=True)
    b = a.copy()
    b.positions += 1.0
    write(tmp_path / "m.pdb", [a, b])  # MODEL 1 ... ENDMDL, MODEL 2 ... ENDMDL
    assert (tmp_path / "m.pdb").read_text().count("ENDMDL") == 2
    ref = read(tmp_path / "m.pdb", index=0)
    src = read_pdb(str(tmp_path / "m.pdb"), chunk=8)
    np.testing.assert_allclose(src.cell, ref.cell.array, rtol=0, atol=1e-12)
    assert abs(src.cell[1, 0]) > 1.0  # not orthogonal
    got, n_chunks = _chunks(src)
    assert n_chunks == 3  # 8 + 8 + 5 atoms: the second model is not read
    assert np.array_equal(got["numbers"], ref.numbers)
    np.testing.assert_allclose(got["positions"], ref.positions, rtol=0, atol=1e-12)


def test_pdb_errors(tmp_path):
    from turbomace.domain_decomposition.io import read_pdb

    atom = "ATOM      1    C MOL     1       1.000   2.000   3.000  1.00  0.00           C  \n"
    cryst = "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1\n"
    (tmp_path / "late.pdb").write_text(atom + cryst + "END\n")
    with pytest.raises(ValueError, match="no CRYST1"):
        read_pdb(str(tmp_path / "late.pdb"))
    (tmp_path / "nocell.pdb").write_text("REMARK nothing\nEND\n")
    with pytest.raises(ValueError, match="no CRYST1"):
        read_pdb(str(tmp_path / "nocell.pdb"))
    (tmp_path / "noel.pdb").write_text(cryst + atom[:76] + "\nEND\n")
    with pytest.raises(ValueError, match="no element"):
        list(read_pdb(str(tmp_path / "noel.pdb"))())


class _Chunked:
    """A minimal chunk source: ``cell`` and a callable returning the given chunks."""

    def __init__(self, cell, chunks):
        self.cell, self._chunks = cell, chunks

    def __call__(self):
        return iter([dict(c) for c in self._chunks])


def test_convert_rejects_inconsistent_chunks(tmp_path):
    import torch

    from turbomace.domain_decomposition.io import convert

    cell = np.eye(3) * 10.0
    rng = np.random.default_rng(0)

    def chunk(n, **extra):
        return dict(numbers=np.full(n, 8), positions=rng.uniform(0, 10, (n, 3)), **extra)

    with pytest.raises(ValueError, match="velocities are present in some chunks only"):
        convert(_Chunked(cell, [chunk(3, velocities=np.zeros((3, 3))), chunk(2)]), str(tmp_path / "v"))
    with pytest.raises(ValueError, match="masses are present in some chunks only"):
        convert(_Chunked(cell, [chunk(3), chunk(2, masses=np.ones(2))]), str(tmp_path / "m"))
    with pytest.raises(ValueError, match="already carry masses"):
        convert(_Chunked(cell, [chunk(3, masses=np.ones(3))]), str(tmp_path / "mm"), masses=np.ones(3))
    for bad in (np.ones((3, 1)), np.array(["a", "b", "c"]), np.ones(3, dtype=complex)):
        with pytest.raises(ValueError, match="one-dimensional"):
            convert(_Chunked(cell, [chunk(3)]), str(tmp_path / "m2"), masses=bad)
    # a consistent custom source converts, its per-atom masses and velocities kept by id
    info = convert(_Chunked(cell, [chunk(3, velocities=np.ones((3, 3)), masses=np.full(3, 2.0)),
                                   chunk(2, velocities=np.full((2, 3), 2.0), masses=np.full(2, 3.0))]),
                   str(tmp_path / "ok"), per_block=1)
    assert info["atoms"] == 5 and info["elements"] == [8]
    part = _load_all(str(tmp_path / "ok"), cell, 1, (1, 1, 1))[0]
    o = torch.argsort(part.ids)
    assert part.masses[o].tolist() == [2.0, 2.0, 2.0, 3.0, 3.0]
    assert part.velocities[o][:, 0].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0]
