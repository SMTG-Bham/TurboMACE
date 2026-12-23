"""Periodic and explicit-ghost representations for native halo tests."""

import numpy as np


def _cell(seed=3, reps=2):
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (reps, reps, reps)
    rng = np.random.default_rng(seed)
    a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
    a.rattle(0.08, seed=seed)
    return a



def _graphs(atoms, r_max, species_of):
    """(periodic graph, domain with explicit ghosts and its halo)."""
    from ase.neighborlist import neighbor_list

    i, j, S = neighbor_list("ijS", atoms, r_max)
    cell = atoms.cell.array
    n = len(atoms)
    pos = atoms.positions.astype(np.float64)
    species = species_of(atoms.numbers).astype(np.int32)
    periodic = dict(pos=pos, species=species, sender=j.astype(np.int32), receiver=i.astype(np.int32),
                    shifts=-(S @ cell).astype(np.float64), N=n)
    # ghosts: one per (atom, image) used as a sender; peers group them so an owned row appears once per peer
    ghost_of, gpos, gsp, owner, count = {}, [], [], [], {}
    sender = np.empty(len(i), dtype=np.int32)
    for e, (jj, s) in enumerate(zip(j, map(tuple, S))):
        if s == (0, 0, 0):
            sender[e] = jj
            continue
        key = (int(jj), s)
        if key not in ghost_of:
            ghost_of[key] = n + len(gpos)
            gpos.append(pos[jj] + np.asarray(s) @ cell)
            gsp.append(species[jj])
            owner.append(int(jj))
        sender[e] = ghost_of[key]
    n_gh = len(gpos)
    dpos = np.concatenate([pos, np.asarray(gpos).reshape(-1, 3)])
    dsp = np.concatenate([species, np.asarray(gsp, dtype=np.int32)])
    peers = {}  # c-th image of an owned row -> peer c
    for g, o in enumerate(owner):
        c = count.get(o, 0)
        count[o] = c + 1
        peers.setdefault(c, []).append((o, n + g))
    send_rows, recv_rows, off = [], [], [0]
    for c in sorted(peers):
        send_rows += [o for o, _ in peers[c]]
        recv_rows += [g for _, g in peers[c]]
        off.append(len(send_rows))
    domain = dict(pos=dpos, species=dsp, sender=sender, receiver=i.astype(np.int32),
                  shifts=np.zeros((len(i), 3)), N=n + n_gh, n_own=n, owner=np.asarray(owner, dtype=np.int64),
                  send_rows=np.asarray(send_rows, dtype=np.int32), recv_rows=np.asarray(recv_rows, dtype=np.int32),
                  off=off)
    return periodic, domain

