"""Inputs and edge-array hashes for the neighbour-list order test (``tests/interfaces/test_neighbors_order.py``).

The inputs are built from integers with exact float arithmetic, so they are the same on every platform.
``python tests/support/nl_order_cases.py`` prints the hashes of the build it imports, as JSON (no pytest needed,
so it also runs in an environment without the test dependencies).
"""

import functools
import hashlib
import json

import numpy as np


def uniform(n, seed):
    """``n`` floats in [0, 1) from a 48-bit LCG (exact, platform independent)."""
    s, out = seed, []
    for _ in range(n):
        s = (s * 25214903917 + 11) % (1 << 48)
        out.append((s >> 24) / float(1 << 24))
    return np.array(out, dtype=np.float64)


def _bcc(reps, a=3.5):
    cells = np.array([[x, y, z] for x in range(reps[0]) for y in range(reps[1]) for z in range(reps[2])],
                     dtype=np.float64)
    pos = np.concatenate([cells, cells + 0.5]) * a
    return pos, np.diag(np.asarray(reps, dtype=np.float64) * a)


@functools.cache
def cases():
    """name -> (positions, cell, pbc, cutoff); one shared dict, so callers must not modify the arrays."""
    out = {}
    # cubic, unwrapped: every atom moved by 3.1 and every seventh atom by two more cells
    pos, cell = _bcc((8, 8, 8))
    pos = pos + (uniform(pos.size, 1).reshape(-1, 3) - 0.5) * 0.2 + 3.1
    pos[::7] += 2 * cell[0] - cell[2]
    out["cubic_1024"] = (pos, cell, [True] * 3, 6.0)
    pos, cell = _bcc((16, 16, 8))
    out["cubic_4096"] = (pos + (uniform(pos.size, 2).reshape(-1, 3) - 0.5) * 0.3, cell, [True] * 3, 6.0)
    pos, cell = _bcc((2, 2, 2))
    pos = pos[np.arange(16) % 4 != 0]  # 12 atoms: the serial search
    pos[3] -= cell[1]
    out["cubic_12"] = (pos + (uniform(pos.size, 3).reshape(-1, 3) - 0.5) * 0.2, cell, [True] * 3, 6.0)
    tri = np.array([[18.25, 0.0, 0.0], [4.5, 17.375, 0.0], [-2.75, 3.75, 20.5]])
    frac = uniform(1800, 4).reshape(-1, 3) * 1.5 - 0.25
    out["triclinic_600"] = (frac @ tri, tri, [True] * 3, 5.0)
    box = np.diag([14.0, 15.0, 16.0])
    frac = uniform(1200, 5).reshape(-1, 3) * 1.6 - 0.3
    out["partial_xz_400"] = (frac @ box, box, [True, False, True], 5.0)
    frac = uniform(900, 6).reshape(-1, 3) * np.array([1.0, 1.0, 1.75]) - np.array([0.0, 0.0, 0.375])
    out["partial_tri_300"] = (frac @ tri, tri, [True, True, False], 5.5)
    small = np.array([[2.125, 0.0, 0.0], [0.375, 2.25, 0.0], [0.25, -0.25, 2.625]])
    out["small_cell_3"] = (uniform(9, 7).reshape(-1, 3) @ small, small, [True] * 3, 6.5)
    out["small_cell_1"] = (np.array([[0.25, 0.5, 0.75]]), np.eye(3) * 2.0, [True] * 3, 5.0)
    thin = np.diag([30.0, 30.0, 3.0])
    out["thin_cell_260"] = (uniform(780, 8).reshape(-1, 3) @ thin, thin, [True] * 3, 6.0)
    out["molecule_300"] = (uniform(900, 9).reshape(-1, 3) * 14.0 - 2.0, np.zeros((3, 3)), [False] * 3, 5.0)
    out["molecule_cell_64"] = (uniform(192, 10).reshape(-1, 3) * 9.0, np.eye(3) * 4.0, [False] * 3, 4.0)
    return out


def batch():
    """64 systems of 8 atoms (small cells, many images), one of 300 atoms and an empty system; the system index
    is interleaved, so each system's atoms are scattered through the arrays. Returns the arguments of
    :func:`batched`."""
    pos, cells, pbc, sysidx = [], [], [], []
    base, _ = _bcc((2, 2, 1), a=2.75)
    for s in range(64):
        cell = np.diag([5.5, 5.5, 2.75]) + np.array([[0, 0, 0], [0.25 * (s % 4), 0, 0], [0, 0.125 * (s % 3), 0]])
        frac = base / np.array([5.5, 5.5, 2.75]) + (uniform(24, 100 + s).reshape(-1, 3) - 0.5) * 0.05
        pos.append(frac @ cell)
        cells.append(cell)
        pbc.append([True, True, s % 5 != 0])
        sysidx.append(np.full(8, s))
    p300, c300, b300, _ = cases()["partial_tri_300"]
    pos.append(p300)
    cells += [c300, np.eye(3) * 10.0]
    pbc += [b300, [True] * 3]
    sysidx.append(np.full(300, 64))
    pos, sysidx = np.concatenate(pos), np.concatenate(sysidx)
    perm = np.argsort((np.arange(len(sysidx)) * 37) % len(sysidx), kind="stable")
    return pos[perm], np.stack(cells), np.array(pbc), sysidx[perm], 66, 6.0


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a, dtype="<i4").tobytes())
    return h.hexdigest()


def batched(pos, cells, pbc, sysidx, n, cutoff):
    """``batched_neighbor_list`` on CPU tensors."""
    import torch

    from turbomace.neighbors import batched_neighbor_list

    return batched_neighbor_list(torch.from_numpy(pos), torch.from_numpy(cells), torch.from_numpy(pbc), cutoff,
                                 torch.from_numpy(sysidx), n)


def hashes():
    from turbomace import _core

    out = {name: digest(_core.neighbor_list(p, c, b, rc)) for name, (p, c, b, rc) in cases().items()}
    out["batch_66"] = digest([a.numpy() for a in batched(*batch())])
    return out


if __name__ == "__main__":
    print(json.dumps(hashes(), sort_keys=True))
