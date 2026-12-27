"""Gather domain MD profiles after the timed interval and check rank coverage (#120)."""

TIMES = ("compute", "engine", "exchange", "update", "build", "halo_wait", "halo_xfer")
COUNTS = ("n_build", "n_compute", "halo_bytes", "halo_rounds")
HALO_KEYS = ("halo_gap_fwd_us", "halo_gap_bwd_us", "halo_cb_us", "halo_rounds", "halo_overlap_fwd", "halo_overlap_bwd")


def pack(acc, halo, edges):
    """One fixed-width suffix for dd.py's existing float64 all-gather.

    Each rank can have different engine counters available. Include an explicit
    presence flag so a missing GPU timer never becomes a measured zero.
    """
    return [edges, int(bool(halo))] + [acc[k] for k in TIMES + COUNTS] + [halo.get(k, 0) for k in HALO_KEYS]


def rank_records(values, *, prof, rank, gpus, atoms, steps, tag, job, step_ms, owned, ghosts):
    """Convert one gathered row back to the traditional DDPROF and HALO records."""
    edges, has_halo, *counters = values
    meta = dict(rank=rank, gpus=gpus, atoms=atoms, tag=tag, job=job, step_ms=round(float(step_ms), 2))
    data = dict(zip(TIMES + COUNTS, counters))
    if prof:
        rec = {k: round(1e3 * float(data[k]) / steps, 3) for k in TIMES}
        rec.update({k: int(data[k]) for k in COUNTS})
        seconds = float(data["halo_xfer"])
        yield "DDPROF", dict(**rec, **meta, owned=int(owned), ghosts=int(ghosts), edges=int(edges),
                             halo_mb_per_step=round(rec["halo_bytes"] / steps / 2**20, 2),
                             halo_gbps=round(rec["halo_bytes"] / seconds / 1e9, 2) if seconds > 0 else None)
    if has_halo:
        fwd, bwd, cb, rounds, f, b = map(float, counters[-len(HALO_KEYS):])
        yield "HALO", dict(**meta, gap_fwd_ms=round(fwd / 1e3 / steps, 2), gap_bwd_ms=round(bwd / 1e3 / steps, 2),
                           gap_ms=round((fwd + bwd) / 1e3 / steps, 2), cb_ms=round(cb / 1e3 / steps, 2),
                           rounds_per_step=round(rounds / steps, 2), overlapped=[int(f), int(b)])
