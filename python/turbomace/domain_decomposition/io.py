"""Large structures from files, for the distributed driver.

A structure of a billion atoms cannot be loaded by one process (nor by ``ase.io``). :func:`convert` streams a
file once, in chunks, and writes it as spatial blocks in the checkpoint layout of
:meth:`DistributedAtoms.save <turbomace.domain_decomposition.system.DistributedAtoms.save>`; every rank then
reads only the blocks overlapping its domain with :func:`turbomace.domain_decomposition.restart` (any number of ranks)::

    from turbomace.domain_decomposition.io import convert, read_gro
    convert(read_gro("system.gro"), "system.tmd")          # once, one process
    atoms, _ = restart("system.tmd", grid, rank, device)   # every rank

Readers yield chunks ``dict(numbers, positions[, velocities][, masses])`` (numpy; positions in Angstrom, velocities in
ASE units, masses in amu per atom, default the standard masses of the elements) and expose ``cell``: :func:`read_gro` (GROMACS, elements from atom and residue names) and
:func:`read_pdb` (elements from columns 77-78). Any callable returning such chunks works with :func:`convert`.
Global atom ids are the input order. Positions are wrapped into the cell with integer image counters, so
molecules stay whole in unwrapped coordinates.
"""

from __future__ import annotations

import os
from typing import Callable, Iterator, Optional

import numpy as np

__all__ = ["convert", "read_gro", "read_pdb"]

_HIST = 64  # positions are counted on a 64^3 grid first; block dims divide it


class _Source:
    """A chunk source with the cell (``convert`` reads it once)."""

    def __init__(self, cell, open_chunks: Callable[[], Iterator[dict]]):
        self.cell = np.asarray(cell, dtype=np.float64)
        self._open = open_chunks

    def __call__(self) -> Iterator[dict]:
        return self._open()


def _atom_masses(masses):
    """Per-atom masses as a float array: a ``.npy`` path is memory-mapped (nothing is read up front), an array
    (``numpy.memmap`` included) is used as it is. Checked finite and positive when it is sliced."""
    if isinstance(masses, (str, os.PathLike)):
        arr = np.load(os.fspath(masses), mmap_mode="r")
    else:
        arr = np.asarray(masses)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError("per-atom masses must be a one-dimensional array of numbers (or the path of a .npy file)")
    return arr


def _with_masses(open_chunks: Callable[[], Iterator[dict]], masses) -> Callable[[], Iterator[dict]]:
    """``open_chunks`` with each chunk given its slice of the per-atom ``masses`` (input order), as ``"masses"``."""
    arr = _atom_masses(masses)

    def chunks():
        done = 0
        for c in open_chunks():
            m = len(c["numbers"])
            if "masses" in c:
                raise ValueError("the chunks already carry masses: give per-atom masses once")
            if done + m > len(arr):
                raise ValueError(f"per-atom masses: {len(arr)} values for more atoms than that")
            c = dict(c)
            c["masses"] = np.array(arr[done:done + m], dtype=np.float64)
            done += m
            yield c
        if done != len(arr):
            raise ValueError(f"per-atom masses: {len(arr)} values for {done} atoms")

    return chunks


# ---------------------------------------------------------------- fixed-width parsing

def _fixed_floats(field: np.ndarray) -> np.ndarray:
    """Floats of a fixed-width text column (``(m, w)`` uint8). Fast path when every row has its decimal point in
    the same place and only digits, spaces and a sign (as GROMACS and PDB writers produce); else numpy's
    general conversion."""
    m, w = field.shape
    if not m:
        return np.zeros(0)
    dots = np.flatnonzero(field[0] == ord("."))
    if len(dots) == 1 and bool((field[:, dots[0]] == ord(".")).all()):
        d = int(dots[0])
        rest = np.delete(field, d, axis=1)
        digit = (rest >= ord("0")) & (rest <= ord("9"))
        ok = digit | (rest == ord(" ")) | (rest == ord("-"))
        if bool(ok.all()):
            pw = 10.0 ** np.arange(d - 1, d - w, -1, dtype=np.float64)  # place values left of and right of the dot
            vals = (np.where(digit, rest - ord("0"), 0).astype(np.float64) * pw).sum(axis=1)
            return np.where((rest == ord("-")).any(axis=1), -vals, vals)
    return field.copy().view(f"S{w}").ravel().astype(np.float64)


def _line_block(f, n_lines: int, carry: bytes):
    """Read ``n_lines`` lines as an ``(n, width)`` uint8 array padded with spaces (numpy, no per-line Python
    work); returns the array and the bytes read past the last line."""
    parts, have, data = [carry], carry.count(b"\n"), carry
    while have < n_lines:
        more = f.read(max(1 << 24, 64 * (n_lines - have)))
        if not more:
            break
        parts.append(more)
        have += more.count(b"\n")
    data = b"".join(parts)
    buf = np.frombuffer(data, dtype=np.uint8)
    nl = np.flatnonzero(buf == 10)
    if len(nl) < n_lines:
        raise ValueError("the file ends before its atoms do")
    nl = nl[:n_lines]
    starts = np.concatenate([[0], nl[:-1] + 1])
    ends = nl.copy()
    ends -= (ends > starts) & (buf[np.maximum(ends - 1, 0)] == 13)  # CRLF
    lens = ends - starts
    width = int(lens.max())
    stride = int(nl[0] - starts[0]) + 1  # line length with its terminator
    if bool((lens == width).all()) and bool((np.diff(starts) == stride).all()):  # equal lines: one reshape
        rows = buf[:n_lines * stride].reshape(n_lines, stride)[:, :width].copy()
    else:
        idx = starts[:, None] + np.arange(width)[None, :]
        rows = np.where(np.arange(width)[None, :] < lens[:, None], buf[np.minimum(idx, len(buf) - 1)], ord(" "))
        rows = rows.astype(np.uint8)
    return rows, data[int(nl[-1]) + 1:]


# ---------------------------------------------------------------- GROMACS .gro

_ION = {"NA": "Na", "SOD": "Na", "NA+": "Na", "K": "K", "POT": "K", "K+": "K", "CL": "Cl", "CLA": "Cl", "CL-": "Cl",
        "MG": "Mg", "MG2+": "Mg", "CA": "Ca", "CAL": "Ca", "CA2+": "Ca", "ZN": "Zn", "ZN2+": "Zn", "BR": "Br",
        "I": "I", "F": "F", "LI": "Li", "CS": "Cs", "RB": "Rb"}
_TWO = {"CL": "Cl", "BR": "Br", "FE": "Fe", "ZN": "Zn", "MG": "Mg", "MN": "Mn", "CU": "Cu", "SE": "Se"}


def _element_from_names(resname: str, atomname: str, elements: Optional[dict]) -> str:
    """Element of a GROMACS atom: explicit map, then ions by residue name, then the atom name (leading digits
    dropped; one letter H/C/N/O/S/P/F/I, or a known two-letter element when the residue is a single atom)."""
    if elements:
        residue, atom = resname.strip(), atomname.strip()
        for key in ((residue, atom), (resname, atomname), atom, atomname):
            if key in elements:
                return elements[key]
    r, a = resname.strip().upper(), atomname.strip().upper()
    if r in _ION and (a == r or a.rstrip("+-0123456789") == r.rstrip("+-0123456789")):
        return _ION[r]
    a = a.lstrip("0123456789")
    if a[:2] in _TWO and r == a.rstrip("+-0123456789"):
        return _TWO[a[:2]]
    if a[:2] in ("CL", "BR") and r not in ("CYS", "CYX", "CYM"):  # chlorine/bromine in ligands (not CA of CYS)
        return _TWO[a[:2]]
    if a[:1] in "HCNOSPFI":
        return a[:1]
    raise ValueError(f"cannot tell the element of atom {atomname!r} in residue {resname!r}: pass elements=")


def read_gro(path: str, chunk: int = 1 << 22, elements: Optional[dict] = None, masses=None) -> _Source:
    """A ``.gro`` file as a chunk source (positions nm -> A, velocities nm/ps -> ASE units).

    ``elements`` maps atom names, or ``(residue name, atom name)`` pairs, to element symbols where the name rules
    (see :func:`_element_from_names`) do not apply. ``masses`` gives one mass in amu per atom, in file order (an array,
    a ``numpy.memmap`` or the path of a ``.npy`` file, which is memory-mapped), for example after hydrogen mass
    repartitioning; the chunks then carry them and :func:`convert` stores them. Default: the standard atomic masses
    of the elements."""
    from ase import units
    from ase.data import atomic_numbers

    with open(path, "rb") as f:
        f.readline()
        n = int(f.readline())
        f.seek(0, os.SEEK_END)
        end = f.tell()
        f.seek(max(0, end - 512))
        box = [float(x) for x in f.read().splitlines()[-1].split()]
    if len(box) == 3:
        cell = np.diag(box) * 10.0
    else:  # v1(x) v2(y) v3(z) v1(y) v1(z) v2(x) v2(z) v3(x) v3(y)
        cell = np.array([[box[0], box[3], box[4]], [box[5], box[1], box[6]], [box[7], box[8], box[2]]]) * 10.0
    vscale = 0.01 / units.fs  # nm/ps = 0.01 A/fs
    cache: dict = {}

    def number(res: bytes, name: bytes) -> int:
        key = (res, name)
        z = cache.get(key)
        if z is None:
            z = cache[key] = atomic_numbers[_element_from_names(res.decode(), name.decode(), elements)]
        return z

    def chunks():
        with open(path, "rb") as f:
            f.readline()
            f.readline()
            left, carry = n, b""
            while left:
                m = min(chunk, left)
                rows, carry = _line_block(f, m, carry)
                left -= m
                xyz = np.stack([_fixed_floats(rows[:, 20 + 8 * k:28 + 8 * k]) for k in range(3)], axis=1) * 10.0
                key = np.ascontiguousarray(rows[:, 5:15])
                keys, inv = np.unique(key.view(np.dtype((np.void, 10))).ravel(), return_inverse=True)
                zs = np.array([number(bytes(k)[:5], bytes(k)[5:]) for k in keys], dtype=np.int64)
                out = {"numbers": zs[inv.ravel()], "positions": xyz}
                if rows.shape[1] >= 68 and bytes(rows[0, 44:52]).strip():
                    v = np.stack([_fixed_floats(rows[:, 44 + 8 * k:52 + 8 * k]) for k in range(3)], axis=1)
                    out["velocities"] = v * vscale
                yield out

    return _Source(cell, chunks if masses is None else _with_masses(chunks, masses))


# ---------------------------------------------------------------- PDB

def read_pdb(path: str, chunk: int = 1 << 22, masses=None) -> _Source:
    """ATOM/HETATM records of a ``.pdb`` file as a chunk source (cell from CRYST1, elements from columns 77-78).

    ``masses``: one mass in amu per atom, in file order, as for :func:`read_gro`."""
    from ase.data import atomic_numbers
    from ase.geometry import cellpar_to_cell

    cell = None
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"CRYST1"):
                cell = cellpar_to_cell([float(line[6:15]), float(line[15:24]), float(line[24:33]),
                                        float(line[33:40]), float(line[40:47]), float(line[47:54])])
                break
            if line.startswith((b"ATOM", b"HETATM")):
                break
    if cell is None:
        raise ValueError(f"{path} has no CRYST1 record before its atoms: the distributed driver needs a periodic cell")
    cache: dict = {}

    def number(sym: bytes) -> int:
        z = cache.get(sym)
        if z is None:
            s = sym.decode().strip()
            if not s:
                raise ValueError("a PDB atom has no element (columns 77-78)")
            z = cache[sym] = atomic_numbers[s[0].upper() + s[1:].lower()]
        return z

    def flush(lines):
        rows = np.frombuffer(b"".join(x.rstrip(b"\r\n").ljust(80) for x in lines), dtype="S1").reshape(len(lines), -1)
        def col(a, b):
            return rows[:, a:b].copy().view(f"S{b - a}").ravel()
        xyz = np.stack([col(30 + 8 * k, 38 + 8 * k).astype(np.float64) for k in range(3)], axis=1)
        keys, inv = np.unique(col(76, 78), return_inverse=True)
        zs = np.array([number(k) for k in keys], dtype=np.int64)
        return {"numbers": zs[inv.ravel()], "positions": xyz}

    def chunks():
        lines = []
        with open(path, "rb") as f:
            for line in f:
                if line.startswith((b"ATOM", b"HETATM")):
                    lines.append(line)
                    if len(lines) == chunk:
                        yield flush(lines)
                        lines = []
                elif line.startswith((b"END", b"ENDMDL")) and not line.startswith(b"ENDROOT"):
                    if line.startswith(b"ENDMDL"):
                        break
        if lines:
            yield flush(lines)

    return _Source(cell, chunks if masses is None else _with_masses(chunks, masses))


# ---------------------------------------------------------------- conversion

def _block_dims(n_atoms: int, spacing, per_block: int):
    """Power-of-two block counts per axis (dividing the 64^3 histogram) for about ``per_block`` atoms per
    block, as close to cubes as possible."""
    import itertools

    target = max(1, n_atoms // per_block)
    best, cost = (1, 1, 1), np.inf
    pw = [1, 2, 4, 8, 16, 32, 64]
    for d in itertools.product(pw, repeat=3):
        k = d[0] * d[1] * d[2]
        if k > 4 * target or k < target / 4:
            continue
        side = np.asarray(spacing) / np.asarray(d)
        c = abs(np.log(k / target)) + np.log(side.max() / side.min())
        if c < cost:
            best, cost = d, c
    return best


def convert(source, directory: str, per_block: int = 1 << 20, masses: Optional[dict] = None) -> dict:
    """Write a structure from a chunk source (:func:`read_gro`, :func:`read_pdb`, or any object with ``cell``
    that is callable and returns chunks ``dict(numbers, positions[, velocities])``) as spatial blocks in
    ``directory``, readable by :func:`turbomace.domain_decomposition.restart` on any grid. Reads the source once
    (spooling the parsed arrays to a temporary binary file, about 34 bytes per atom, 58 with velocities) and holds
    one chunk at a time. Masses (amu): the standard atomic masses by default; a ``masses`` dict maps element numbers
    to other per-element masses; per-atom masses (for example after hydrogen mass repartitioning) come from a
    ``"masses"`` entry of each chunk (``read_gro(..., masses=)``, ``read_pdb(..., masses=)``) or from ``masses`` given
    here as an array of one value per atom in input order (or the path of a ``.npy`` file), 8 bytes per atom more
    in the spool. They are stored with the blocks, so every rank restarts with them. Returns a summary (atoms,
    blocks, elements)."""
    from ase.data import atomic_masses

    from .system import _write_part, write_meta

    per_element = masses if isinstance(masses, dict) else None
    if masses is not None and per_element is None:
        src_cell, inner = source.cell, source
        source = _Source(src_cell, _with_masses(inner, masses))
    cell = np.asarray(source.cell, dtype=np.float64)
    cinv = np.linalg.inv(cell)
    spacing = 1.0 / np.linalg.norm(cinv, axis=0)

    def wrapped(pos):
        f = pos @ cinv
        k = np.floor(f)
        return f - k, k.astype(np.int64)

    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, ".convert")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    # pass 1 (the only read of the source): atom count, histogram on a 64^3 grid, elements, velocities, and a
    # binary spool of the parsed arrays that pass 2 reads back
    spool = {k: open(os.path.join(tmp, f"spool_{k}"), "wb") for k in ("positions", "numbers", "velocities", "masses")}
    hist = np.zeros(_HIST ** 3, dtype=np.int64)
    n_atoms, present, has_v, has_m = 0, set(), None, None
    for c in source():
        spool["positions"].write(np.ascontiguousarray(c["positions"], dtype=np.float64).tobytes())
        spool["numbers"].write(np.ascontiguousarray(c["numbers"], dtype=np.int16).tobytes())
        if "velocities" in c:
            spool["velocities"].write(np.ascontiguousarray(c["velocities"], dtype=np.float64).tobytes())
        m_here = "masses" in c
        if m_here and per_element:
            raise ValueError("the chunks carry per-atom masses: do not also give per-element masses")
        if m_here:
            cm = np.ascontiguousarray(c["masses"], dtype=np.float64)
            if cm.shape != (len(c["numbers"]),) or not np.all(np.isfinite(cm)) or np.any(cm <= 0):
                raise ValueError("per-atom masses must be one positive, finite mass per atom")
            spool["masses"].write(cm.tobytes())
        if has_m is not None and m_here != has_m:
            raise ValueError("masses are present in some chunks only")
        has_m = m_here
        f, _ = wrapped(c["positions"])
        h = np.minimum((f * _HIST).astype(np.int64), _HIST - 1)
        hist += np.bincount((h[:, 0] * _HIST + h[:, 1]) * _HIST + h[:, 2], minlength=_HIST ** 3)
        n_atoms += len(f)
        present.update(np.unique(c["numbers"]).tolist())
        v = "velocities" in c
        if has_v is not None and v != has_v:
            raise ValueError("velocities are present in some chunks only")
        has_v = v
    for fh in spool.values():
        fh.close()
    dims = _block_dims(n_atoms, spacing, per_block)
    q = np.array([_HIST // d for d in dims])
    hb = hist.reshape(_HIST, _HIST, _HIST)
    hb = hb.reshape(dims[0], q[0], dims[1], q[1], dims[2], q[2]).sum(axis=(1, 3, 5)).ravel()  # atoms per block
    fields = {"ids": (np.int64, ()), "positions": (np.float64, (3,)), "image": (np.int64, (3,)),
              "numbers": (np.int64, ()), "masses": (np.float64, ())}
    if has_v:
        fields["velocities"] = (np.float64, (3,))
    maps = {k: np.lib.format.open_memmap(os.path.join(tmp, f"{k}.npy"), mode="w+", dtype=dt,
                                         shape=(n_atoms,) + sh) for k, (dt, sh) in fields.items()}
    start = np.concatenate([[0], np.cumsum(hb)])
    fill = start[:-1].copy()
    mass_of = np.array(atomic_masses, dtype=np.float64)
    if has_m and per_element:
        raise ValueError("the chunks carry per-atom masses: do not also give per-element masses")
    if per_element:
        for z, m in per_element.items():
            mass_of[int(z)] = float(m)
    # pass 2: rows in block order (within a block, input order), through one file per field
    sp_pos = np.memmap(os.path.join(tmp, "spool_positions"), dtype=np.float64, mode="r", shape=(n_atoms, 3)) \
        if n_atoms else np.zeros((0, 3))
    sp_num = np.memmap(os.path.join(tmp, "spool_numbers"), dtype=np.int16, mode="r", shape=(n_atoms,)) \
        if n_atoms else np.zeros(0, dtype=np.int16)
    sp_vel = np.memmap(os.path.join(tmp, "spool_velocities"), dtype=np.float64, mode="r", shape=(n_atoms, 3)) \
        if has_v and n_atoms else None
    sp_mass = np.memmap(os.path.join(tmp, "spool_masses"), dtype=np.float64, mode="r", shape=(n_atoms,)) \
        if has_m and n_atoms else None
    step = 1 << 22

    def spooled():
        for s0 in range(0, n_atoms, step):
            c = {"positions": np.array(sp_pos[s0:s0 + step]), "numbers": np.array(sp_num[s0:s0 + step])}
            if sp_vel is not None:
                c["velocities"] = np.array(sp_vel[s0:s0 + step])
            if sp_mass is not None:
                c["masses"] = np.array(sp_mass[s0:s0 + step])
            yield c

    base = 0
    for c in spooled():
        pos = np.asarray(c["positions"], dtype=np.float64)
        f, img = wrapped(pos)
        b = np.minimum((f * np.asarray(dims)).astype(np.int64), np.asarray(dims) - 1)
        blk = (b[:, 0] * dims[1] + b[:, 1]) * dims[2] + b[:, 2]
        order = np.argsort(blk, kind="stable")
        blk_s = blk[order]
        cuts = np.flatnonzero(np.diff(blk_s)) + 1
        segs = np.split(np.arange(len(order)), cuts)
        ids = base + np.arange(len(pos), dtype=np.int64)
        rows = {"ids": ids, "positions": f @ cell, "image": img, "numbers": np.asarray(c["numbers"], dtype=np.int64)}
        rows["masses"] = np.asarray(c["masses"], dtype=np.float64) if has_m else mass_of[rows["numbers"]]
        if has_v:
            rows["velocities"] = np.asarray(c["velocities"], dtype=np.float64)
        for seg in segs:
            if not len(seg):
                continue
            k = int(blk_s[seg[0]])
            sel = order[seg]
            a = fill[k]
            for name, arr in rows.items():
                maps[name][a:a + len(sel)] = arr[sel]
            fill[k] += len(sel)
        base += len(pos)
    if not np.array_equal(fill, start[1:]) or base != n_atoms:
        raise RuntimeError("internal error: the spool and the histogram disagree")
    for m in maps.values():
        m.flush()
    for k in range(len(hb)):
        _write_part(os.path.join(directory, f"rank{k:06d}"),
                    {name: np.asarray(m[start[k]:start[k + 1]]) for name, m in maps.items()}, 0)
    del maps, sp_pos, sp_num, sp_vel, sp_mass
    shutil.rmtree(tmp, ignore_errors=True)
    write_meta(directory, cell, dims, 0, 0.0)
    return {"atoms": n_atoms, "blocks": tuple(int(x) for x in dims), "elements": sorted(int(z) for z in present)}
