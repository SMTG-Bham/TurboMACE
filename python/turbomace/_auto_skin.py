"""Automatic list admission for small, repeated CUDA host calls."""

import numpy as np
import torch

from . import _core
from ._batching import _is_device_oom
from ._repeated import _MP, _MPA
from ._stress import stress_volume
from ._env import env_get
from .model import _raw_stream, _skin_species
from .neighbors import SkinGraphBuilder, _device_lists_on, _same_flags, packed_skin

try:
    from ase import Atoms as _Atoms
except ImportError:  # ASE is optional
    _Atoms = ()


def _motion_width(model, n, portable):
    """Target width on expiry, or zero to keep the ordinary search policy."""
    # The portable path includes SM80 and small FP32 batches of one.
    if not 2048 <= n <= (8192 if portable else 65536):
        return 0.
    if model.precision == "fp32":
        eligible = not portable
    else:
        eligible = model.precision == "mixed" and (not portable or getattr(model, "_sm80_mixed_skin", False))
    if not eligible or model.radial != "spline" or env_get("TM_MIXED_MD_SKIN") == "0":
        return 0.
    return .4 if n > 8192 else .32


_SM80_MD_SKIN = .44
_SM80_FAST_SKIN = .64
_SM80_DENSE_SKIN = .84
_SM80_MD_LEADS = {_SM80_MD_SKIN: 8., _SM80_FAST_SKIN: 12., _SM80_DENSE_SKIN: 11.}


def _sm80_md_width(model, atoms, nl):
    """Widen an expiring device list only for a nearby frame on the same cell."""
    n = len(atoms)
    old = nl._ref
    if (not 2048 <= n <= 65536 or not getattr(model, "_sm80_fp32_skin", False)
            or nl.cutoff != 6. or "dev" not in old or "roundoff" not in old
            or not 1 <= model._auto_hits <= 32 or not 32 * n <= old.n_edges() <= 120 * n
            or env_get("TM_SM80_AUTO_SKIN") == "0" or env_get("TM_SM80_MD_SKIN") == "0"
            or env_get("TM_DETERMINISTIC") not in (None, "", "0") or not _device_lists_on()):
        return 0.
    rec = getattr(model, "_skin_rec", None)
    td = getattr(model, "_topo_dev", None)
    if (rec is None or td is None or td[0] != old["version"] or not rec.get("auto")
            or rec["auto"][0] is not td or rec["in_host"] is not model._cuda_io._in_host
            or rec["h_cell"].tobytes() != old["cell"].tobytes()
            or atoms.cell.array.tobytes() != old["cell"].tobytes()
            or not atoms.positions.flags.c_contiguous or not atoms.pbc.all()
            or not _same_flags(atoms.pbc, old["pbc"]) or not _same_flags(atoms.numbers, old["numbers"])):
        return 0.
    # The last submission supplies a motion hint, never permission to
    # reuse a list. Large jumps and wraps use the ordinary search policy.
    last = rec["h_pos"]
    edges = old.n_edges()
    if edges <= 68 * n:
        # Sparse lists can afford extra padding at higher velocities.
        if not _core._skin_fixed_motion(atoms.positions, last, .06):
            return 0.
        if not _core._skin_fixed_motion(atoms.positions, last, .028):
            return _SM80_FAST_SKIN
    elif n <= 8192 and not _core._skin_fixed_motion(atoms.positions, last, .042):
        # Keep the largest lists out of this denser search.
        return _SM80_DENSE_SKIN if _core._skin_fixed_motion(atoms.positions, last, .072) else 0.
    if edges > 108 * n:
        return 0.
    return _SM80_MD_SKIN if _core._skin_fixed_motion(atoms.positions, last, .05) else 0.


def _wide(model, atoms):
    """The width of a list whose skin costs a call little (:func:`~turbomace.neighbors.packed_skin`), or zero."""
    if not _device_lists_on():
        return 0.
    return packed_skin(model, len(atoms), atoms.cell.array, atoms.pbc, numbers=atoms.numbers)


def _build_width(model, atoms, nl, portable=False):
    """Sampling selects a padding width only. It never authorises reuse."""
    n = len(atoms)
    step = max(1, n // 16)
    sample = atoms.positions[::step].copy()
    cell = atoms.cell.array
    previous = getattr(model, "_auto_probe", None)
    model._auto_probe = n, cell.copy(), sample
    if nl is not None and nl.skin > 1. and model._auto_hits >= 4 and _same_flags(atoms.numbers, nl._ref["numbers"]):
        # This list was reused, and its atoms have since moved too far for the tests below.
        return _wide(model, atoms) or None
    skip = getattr(model, "_auto_skip", 0)
    if skip:
        model._auto_skip = skip - 1
        return None
    if nl is not None:
        ref = nl._ref
        if ref["n"] != n:
            return None
        wide = _wide(model, atoms)
        if (wide > nl.skin and _same_flags(atoms.numbers, ref["numbers"])
                and _core._skin_fixed_motion(sample, ref["pos"][::step].copy(), max(.48, 4 * nl.skin))):
            return wide  # a nearby structure left the narrow list
        if portable:
            width = _sm80_md_width(model, atoms, nl)
            if width:
                return width
        old_cell = ref["cell"]
        old = ref["pos"][::step].copy()
        # A short lifetime favours a wider search. At .32 and above
        # allow the sample to move up to half the current width per
        # component before dropping automatic padding.
        target = _motion_width(model, n, portable)
        if (target and model._auto_hits and nl.skin <= target
                and (nl.skin >= .32 or model._auto_hits < 8)
                and old_cell.tobytes() == cell.tobytes() and atoms.pbc.all()
                and _same_flags(atoms.pbc, ref["pbc"]) and _same_flags(atoms.numbers, ref["numbers"])):
            limit = 2 * nl.skin if nl.skin >= .32 else .48
            return target if _core._skin_small_motion(sample, old, limit) else None
        # In small, fixed cells rebuilding is expensive relative to extra edges.
        # Widen only after actual hits and only on related structures. The sample
        # chooses the width of a *new* list. It cannot authorise reuse.
        if (128 <= n <= 1024 and model._auto_hits and old_cell.tobytes() == cell.tobytes()
                and _same_flags(atoms.numbers, ref["numbers"]) and _same_flags(atoms.pbc, ref["pbc"])
                and _core._skin_small_motion(sample, old, min(2., 4 * nl.skin))):
            if model._auto_hits < 12:
                return min(1.0, 2 * nl.skin)
            # Moderate lifetimes can still leave a wide list expiring
            # repeatedly during bounded motion. Try one smaller increase.
            if portable and model._auto_hits < 20 and .64 <= nl.skin < .8:
                return .8
            return nl.skin
    elif previous is not None and previous[0] == n:
        _, old_cell, old = previous
    else:
        return None
    # Require closer initial frames in the extended range. An expired
    # list can still grow using the hits recorded before expiry.
    limit = .16 if portable and nl is None and not 216 <= n <= 13824 else .48
    # A wide list outlasts larger moves.
    wide = _wide(model, atoms) if nl is None and _core._skin_small_motion(sample, old, 1.) else 0.
    limit = max(limit, min(1., wide))
    if not _core._skin_small_motion(sample, old, limit):
        # A bounded excursion in a fixed cell can outlive a narrow list.
        # Try a wider search once. Every later hit still checks all atoms.
        if (portable and nl is None and 216 <= n <= 1024
                and old_cell.tobytes() == cell.tobytes() and atoms.pbc.all()
                and _core._skin_fixed_motion(sample, old, .8)):
            return .8
        return None
    if cell.tobytes() != old_cell.tobytes() and not np.max(np.abs(cell - old_cell)) <= .25:
        return None
    if nl is None:
        # Tiny moves and a changing cell start on a narrow list. It costs less per call, and may never expire.
        if _core._skin_small_motion(sample, old, .04):
            return .04
        small = _core._skin_small_motion(sample, old, .16)
        if wide and not (small and cell.tobytes() != old_cell.tobytes()):
            return wide
        return .16 if small else .32
    if model._auto_hits >= 4:
        # A projected list must qualify again on every new search.
        return .32 if 2048 <= n <= 65536 and nl.skin in _SM80_MD_LEADS else nl.skin
    if nl.skin >= .32 and not model._auto_hits:
        return None
    return min(.32, 2 * nl.skin)


def _fresh_small(model, atoms, stress):
    """Submit one native tight list and its cell through a single synchronous compute_io call."""
    from ._cuda_io import _round
    from .neighbors import _single_nl

    index = model._cuda_index()
    if ((env_get("TM_CG_LEAN") or "").strip() == "0" or getattr(torch.version, "hip", None)
            or not hasattr(model.engine, "compute_io") or not getattr(_core, "_packed_host_output", False)
            or torch.cuda.current_device() != index):
        return None

    # _single_nl returns int32 sender, receiver and integer image offsets in native order.
    # Let CUDA form the Cartesian shifts directly. The fresh version (-1) cannot reuse topology.
    n = len(atoms)
    cell = np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
    sn, rc, images = _single_nl(atoms, model.r_max, images=True)
    e = len(sn)
    if not 0 < e < 2**31:
        return None
    arrays = (atoms.positions, model.species_of(atoms.numbers), np.zeros(n, dtype=np.int32), sn, rc, images, cell)
    io = model._io()
    # As in CudaIO.slots, wait for outstanding transfers before reusing pinned storage.
    # The synchronous engine call only needs device addresses, so skip creating torch views.
    if io._ev is not None:
        io._ev.synchronize()
    size = sum(_round(a.nbytes) for a in arrays)
    io._grow_in(size)
    base = io._in_dev.data_ptr()
    offset = 0
    ptrs = []
    for arr in arrays:
        io._in_np[offset:offset + arr.nbytes].view(arr.dtype).reshape(arr.shape)[:] = arr
        ptrs.append(base + offset)
        offset += _round(arr.nbytes)
    views = io.outputs(n, 1, True, stress)
    host, out, device, size_out = io.out_slots()
    model._prepared = None
    model._prepared_counts = False
    model._graph_cache.clear()
    stream = _raw_stream(torch, index)
    static = (env_get("TM_STATIC_IO") or "").strip() != "0"
    model.engine.compute_io(n, e, 1, *ptrs[:6], -1, True, stress, views["e"].data_ptr(), views["f"].data_ptr(),
                            views["w"].data_ptr() if stress else 0, stream, io._in_host.data_ptr(), base, size,
                            out, 0 if views["e"].data_ptr() == device else device, size_out, static, ptrs[6], True)
    model._flush_notices()
    result = {"energy": host["e"].copy(), "forces": host["f"].copy()}
    if stress:
        result["dE_dstrain"] = host["w"]
    return model._finish(result, [cell], [atoms.pbc], True, stress, False, True)


def _prepared(model, ref, pos, cell, stress, volume, index):
    """Submit device-resident topology and collect host outputs synchronously."""
    rec = model._skin_rec
    td = model._topo_dev
    io = model._cuda_io
    ver, n = ref["version"], len(pos)
    # A prepared graph owns reordered integer images. The direct variant
    # owns its original edge tensors and always supplies their addresses.
    direct = ref.get("direct") if model._prepared is None else None
    e = ref.n_edges()
    if (rec is None or td is None or td[0] != ver or (direct is None and model._prepared != (ver, n, e, 1))
            or rec["key"] != (n, stress) or rec["index"] != index
            or rec["in_host"] is not io._in_host or rec["out_host"] is not io._out_host
            or (env_get("TM_CG_LEAN") or "").strip() == "0"):
        return None
    # Input and output addresses can change if other calls resized a buffer.
    # The tests above require the exact pinned records used by the preceding call.
    np.copyto(rec["h_pos"], pos)
    np.copyto(rec["h_cell"], cell)
    static = (env_get("TM_STATIC_IO") or "").strip() != "0"
    # Topology tensors are immutable for one version. Cache scalar arguments
    # in the pinned record, never the stream, geometry or returned arrays.
    plan = rec.get("auto")
    if plan is None or plan[0] is not td or plan[1] != direct:
        device = rec["d_out"]
        if rec["outs"][0] == device and getattr(_core, "_packed_host_output", False):
            device = 0
        if direct is None:
            snd = rcv = sh = 0
        else:
            snd, rcv, sh = (a.data_ptr() for a in ref["dev"])
            ver = direct
        before = (n, e, 1, rec["d_pos"], td[1].data_ptr(), td[2].data_ptr(),
                  snd, rcv, sh, ver, True, stress, *rec["outs"])
        copies = (rec["in_ptr"], rec["d_pos"], rec["in_bytes"], rec["out_ptr"], device, rec["out_bytes"])
        rec["auto"] = plan = (td, direct, before, copies)
        rec.pop("fixed", None)
        # Both supported mixed paths use the fp32 engine. On short calls
        # check the displacement and stage the coordinates in one call.
        short_mixed = model.precision == "mixed" and 64 <= n < 1024
        if ((model.precision == "fp32" or short_mixed) and "radii2" not in ref
                and ref["pos"].flags.c_contiguous and ref["cell"].flags.c_contiguous):
            submit = _core._bind_fixed_io(*before, *copies, rec["d_cell"], rec["h_pos"], rec["h_cell"],
                                          ref["pos"], ref["cell"])
            rec["fixed"] = (ref["version"], model._prepared, ref["numbers"].tobytes(), ref["pbc"].tobytes(), submit)
    try:
        model.engine.compute_io(*plan[2], _raw_stream(torch, index), *plan[3], static, rec["d_cell"], True)
    except Exception:
        model._discard_cuda_graph()
        raise
    return _result(model, rec, stress, volume)


def _result(model, rec, stress, volume):
    model._flush_notices()
    hv = rec["h_out"]
    out = {"energy": hv["e"][0], "forces": hv["f"].copy()}
    if stress:
        out["stress"] = hv["w"][0] / volume if volume else np.zeros((3, 3))
    return out


def _md_anchor(model, nl, old, pos, td):
    """Choose a bounded search centre on a fixed cell. Never predict the evaluated positions."""
    hits = model._auto_hits
    rec = model._skin_rec
    plan = rec.get("auto")
    sm80_md = nl.skin in _SM80_MD_LEADS
    if ((not sm80_md and nl.skin not in (.32, .4)) or not 2 <= hits <= (32 if sm80_md else 23)
            or not pos.flags.c_contiguous
            or old["condition"] * np.sqrt(np.finfo(float).eps) >= 1
            or plan is None or plan[0] is not td or rec["in_host"] is not model._cuda_io._in_host
            or rec["h_cell"].tobytes() != old["cell"].tobytes()):
        return None
    # The last staged coordinates are a hint only. Reject jumps, wrapping
    # and changes of direction before building a list ahead of the motion.
    last = rec["h_pos"]
    # A previous hit can exceed half the skin at one site when the
    # two-site bound passed. Permit that history for the search hint.
    if (not _core._skin_fixed_motion(last, old["pos"], 2 * nl.skin)
            or not _core._skin_fixed_motion(pos, last, nl.skin)):
        return None
    # Project by part of the observed lifetime with a cap for each width. Reject
    # a reversal or poor alignment between the last step and the drift.
    anchor = np.empty_like(pos)
    if sm80_md:
        lead = min(_SM80_MD_LEADS[nl.skin], .7 * (hits + 1))
    else:
        lead = min(6., .65 * (hits + 1))
    scale = _core._skin_project(pos, last, old["pos"], lead, anchor)
    if scale < 0 or not np.isfinite(scale):
        return None
    # Check every site against the projected centre even on the first call.
    limit = nl.skin - old["roundoff"] * (nl.cutoff + 2 * nl.skin + scale)
    return anchor if _core._skin_fixed_motion(pos, anchor, limit) else None


def _rebuild(model, nl, old, atoms, stress, *, portable, anchor=None, radii=None):
    """Keep device metadata across a full search on an unchanged periodic cell."""
    from .neighbors import _SkinRecord, _cuda_nl_core, _retry_search, next_graph_version

    n = len(atoms)
    td = getattr(model, "_topo_dev", None)
    motion = (_motion_width(model, n, portable)
              and nl.cutoff == 6. and anchor is None and radii is None and "roundoff" in old
              and getattr(model, "_skin_rec", None) is not None
              and env_get("TM_DETERMINISTIC") in (None, "", "0"))
    # SM80 keeps the FP32 search table. Rebuild every edge and image as usual.
    table_only = (portable and 2048 <= n <= 65536 and getattr(model, "_sm80_fp32_skin", False)
                  and env_get("TM_SM80_AUTO_SKIN") != "0" and getattr(model, "_skin_rec", None) is not None)
    if ((n > 1024 and not (motion or table_only)) or old["cinv"] is None or old["cinv"] is False
            or td is None or td[0] != old["version"]
            or not atoms.pbc.all() or not _same_flags(atoms.pbc, old["pbc"])
            or not _same_flags(atoms.numbers, old["numbers"]) or not _device_lists_on()):
        return None
    index = model._cuda_index()
    if td[1].device.index != index or torch.cuda.current_device() != index:
        return None

    # Only the search table and the all-zero system vector survive. The
    # search key also includes the cutoff, so changing skin rebuilds bins.
    current = np.asarray(atoms.positions)
    if motion or (table_only and nl.skin in _SM80_MD_LEADS and anchor is None and radii is None):
        anchor = _md_anchor(model, nl, old, current, td)
    prep = old.get("search_prep", {}).copy()
    large = table_only and n > 8192 and env_get("TM_SM80_REBUILD") != "0"
    if large:
        prep["sm80_rebuild"] = True
    else:
        prep.pop("sm80_rebuild", None)
    pos = current.copy(order="C") if anchor is None else anchor
    dev = td[1].device
    xyz = torch.from_numpy(pos).to(dev, non_blocking=True)
    if "system" not in prep:
        prep["system"] = torch.zeros(n, dtype=torch.int64, device=dev)
    try:
        edges = _cuda_nl_core(xyz, old["cell"][None], old["pbc"][None], nl.cutoff + nl.skin,
                              prep["system"], trusted_system=True, prep=prep)
    except RuntimeError as exc:
        if anchor is None or not _retry_search(exc):
            raise
        return None  # The caller can still build at the actual coordinates.
    if radii is not None:
        # Preserve edge order and integer images. Compact the temporary
        # copies once without initialising additional torch CUDA kernels.
        host = [x.cpu().numpy() for x in edges]
        kept = _core._skin_compact(pos, old["cell"], radii, nl.cutoff, *host)
        edges = tuple(torch.from_numpy(x[:kept]).to(dev) for x in host)
    if not len(edges[0]):
        return None
    version = next_graph_version()
    ref = _SkinRecord(n=n, numbers=old["numbers"], pbc=old["pbc"], cell=old["cell"],
                      cinv=old["cinv"], pos=pos,
                      species=old["species"], system=old["system"], dev=edges,
                      version=version, search_prep=prep, radius=nl.cutoff + nl.skin,
                      condition=old["condition"], roundoff=old["roundoff"],
                      position_scale=np.max(np.abs(pos), initial=0.0))
    if large:
        ref["lazy_frac"] = True
    else:
        ref["frac"] = pos @ old["cinv"]
    if radii is not None:
        ref["radii2"] = radii * radii
    nl._ref = ref
    nl.n_builds = 1
    nl.version = next_graph_version()
    return _direct(model, td, ref, atoms, current, stress, model._auto_volume, index)


def _direct(model, td, ref, atoms, pos, stress, volume, index):
    """Submit fresh edges with the unchanged device species and system rows."""
    from .neighbors import next_graph_version

    # A later change of layout can promote this same list to an engine-
    # owned graph. Its preparation must never alias the direct version.
    ref["direct"] = next_graph_version()
    model._list_radius(ref["direct"], ref.get("radius", 0.0))
    model._prepared = None
    model._prepared_counts = False
    model._graph_cache.clear()
    model._topo_dev = (ref["version"], td[1], td[2])
    result = _prepared(model, ref, pos, ref["cell"], stress, volume, index)
    if result is None:
        result = model._compute_skin_cuda(atoms, ref, ref["cell"], ref["pbc"], pos, stress, False, {}, volume)
    return result


def _recentre(model, nl, atoms, stress):
    """Try one tighter search around the observed range of a long-lived wide list."""
    ref, pos = nl._ref, np.asarray(atoms.positions)
    if "dev" not in ref:
        return None
    if model._auto_hits == 1:
        # A shorter list can lose a faster sparse convolution schedule.
        if ref.n_edges() < 128 * len(atoms) or not atoms.pbc.all() or "roundoff" not in ref:
            return None
        ref["bounds"] = ref["pos"].copy(), ref["pos"].copy()
    bounds = ref.get("bounds")
    if bounds is None:
        return None
    lo, hi = bounds
    np.minimum(lo, pos, out=lo)
    np.maximum(hi, pos, out=hi)
    if model._auto_hits < 32:
        return None
    del ref["bounds"]
    # The box diagonal predicts a useful width. Only the ordinary all-atom
    # check admits the current frame, and every later call checks again.
    width = .48
    span = hi - lo
    if np.max(np.einsum("ij,ij->i", span, span)) >= width * width:
        return None
    anchor = lo + .5 * span
    scale = np.max(np.abs(anchor), initial=0.)
    limit = width - ref["roundoff"] * (nl.cutoff + 2 * width + scale)
    if not _core._skin_fixed_motion(pos, anchor, limit):
        return None
    tight = SkinGraphBuilder(model.r_max, _skin_species(model), skin=width, backend="cuda")
    tight.device_lists = len(atoms)
    radii = None
    if (512 <= len(pos) <= 1024 and scale < 1e4
            and anchor.flags.c_contiguous and ref["cell"].flags.c_contiguous):
        cell = ref["cell"]
        trial = .5 * np.linalg.norm(span, axis=1) + .006
        if (trial.mean() < .15 and (np.diag(cell) > 1.).all() and (np.diag(cell) < 1e4).all()
                and np.array_equal(cell, np.diag(np.diag(cell)))):
            radii = trial
    result = _rebuild(model, tight, ref, atoms, stress, portable=True, anchor=anchor, radii=radii)
    if result is not None:
        model._auto_nl = tight
        model._auto_hits = 0
    return result


def _strain_bound(nl, pos, stamp):
    """A sufficient condition for the existing singular-value test after a cell change."""
    ref = nl._ref
    cell = np.frombuffer(stamp, dtype=np.float64).reshape(3, 3)
    if (not isinstance(ref["cinv"], np.ndarray) or not ref["pbc"].all()
            or not 0 < ref["condition"] <= 1.e3 or not ref["position_scale"] <= 1.e4
            or not np.abs(cell).max() <= 1.e4 or not 0 < ref["roundoff"] < 1.e-9):
        return False
    dm = ref["cinv"] @ (cell - ref["cell"])
    if not (dm * dm).sum() <= .25**2:
        return False
    try:
        large, _, stretch = np.linalg.svd(ref["cinv"] @ cell, compute_uv=False)
    except np.linalg.LinAlgError:
        return False
    if not .7 <= stretch <= large <= 1.3:
        return False
    # The search and engine use every coordinate, even under a NumPy mask.
    # Strip array subclasses before computing residuals and their mean.
    anchor = np.asarray(pos).copy(order="C")
    delta = anchor - ref["frac"] @ cell
    if not np.abs(delta).max() <= 1.:
        return False
    # Moving each site by at most M changes each centred residual by at
    # most 2M. The sum of the two largest is then at most spent + 4M.
    delta -= delta.mean(axis=0)
    spent = 2 * np.sqrt(np.einsum("ij,ij->i", delta, delta).max())
    radius = nl.cutoff + nl.skin
    # reusable() has eps <= .25 and u2 <= 2*(sqrt(3)+.25) < 4. Reserve
    # a further margin for centring, summation and strict comparisons.
    guard = ref["roundoff"] * ((radius + ref["position_scale"]) * 1.25 + 4.) + 1.e-7
    room = stretch * radius - nl.cutoff - spent - guard
    if not room > 0.:
        return False
    return anchor, min(.5, .5 * room), stress_volume(cell, ref["pbc"])


def _strain_reuse(nl, atoms, pos, stamp):
    """Prove a hit against the original list, including after a temporary strain is reversed."""
    ref = nl._ref
    key = stamp, ref["version"], nl.skin
    # One extra slot lets a relaxation alternate between two cells without
    # retaining the entire history. Rebuilding the list drops both anchors.
    recent = ref.get("strain")
    if recent is None:
        recent = ref["strain"] = {}
    if key not in recent:
        if not nl.reusable(atoms):
            return False, None
        if len(recent) == 2:
            del recent[next(iter(recent))]
        recent[key] = None
        return True, None

    bound = recent[key]
    if bound is None:
        # Avoid the SVD and the private copy on one-off cells. The bound
        # also checks the current frame, including the first anchored hit.
        bound = recent[key] = _strain_bound(nl, pos, stamp)
    if (bound and _same_flags(atoms.numbers, ref["numbers"])
            and _same_flags(atoms.pbc, ref["pbc"])
            and _core._skin_fixed_motion(pos, bound[0], bound[1])):
        return True, bound[2]
    return nl.reusable(atoms), None


def _large_list_room(model, n, old):
    """Budget the additional SM80 FP32 search from the last observed graph."""
    if old is not None:
        edges = old.n_edges()
    else:
        # The first call takes the tight path. Reject unrelated atom counts,
        # batches and regenerated graphs as estimates for a new list.
        graph = model._prepared
        if graph is None or graph[1] != n or graph[3] != 1 or model._prepared_counts:
            return False
        edges = graph[2]
    # Same headroom as ASE widening for edge arrays, scratch and the engine.
    # This is a screening estimate. An unexpectedly dense search can still
    # take the ordinary OOM fallback. A successful hit never queries memory.
    return (0 < edges <= 1 << 22
            and torch.cuda.mem_get_info(model._cuda_index())[0] >= (512 << 20) + 128 * edges)


def _run(model, atoms, stress, portable):
    nl = getattr(model, "_auto_nl", None)
    pos, cell, pbc = atoms.positions, atoms.cell.array, atoms.pbc
    if nl is not None:
        ref = nl._ref
        stamp = cell.tobytes()
        fixed = stamp == ref["cell"].tobytes()
        # Automatic builders keep a single width for each reference. Use
        # the same allowance for unwrapped coordinates as the full check,
        # including when the test and submission share a native call.
        limit = ref.get("auto_limit")
        if limit is None:
            limit = nl.skin
            if "roundoff" in ref:
                limit = (float(nl._ase_limit(ref, nl.skin))
                         if ref["condition"] * np.sqrt(np.finfo(float).eps) < 1 else 0.)
            ref["auto_limit"] = limit
        # Fast hits keep the checks, including a fresh stream query. Fall
        # through on strain, expiry or any change to the prepared buffers.
        rec = getattr(model, "_skin_rec", None)
        # Compare the values consumed by species_of, including under a mask.
        numbers = np.asarray(atoms.numbers)
        # A wide portable list can need the host-side bounds update on
        # its first 32 hits. After that the native check suffices again.
        tracking = nl.skin == .8 and portable and model._auto_hits < 32
        hit = rec.get("fixed") if rec is not None and fixed and not tracking else None
        if (hit is not None and hit[0] == ref["version"] and hit[1] == model._prepared
                and rec["auto"][0] is model._topo_dev and rec["key"] == (len(pos), stress)
                and rec["auto"][1] == (ref.get("direct") if model._prepared is None else None)
                and rec["index"] == model._cuda_index() == torch.cuda.current_device()
                and rec["in_host"] is model._cuda_io._in_host and rec["out_host"] is model._cuda_io._out_host
                and pos.flags.c_contiguous and numbers.dtype == ref["numbers"].dtype
                and (numbers.nbytes == len(hit[2]) and hit[2].startswith(numbers)
                     if len(pos) >= 16384 and numbers.flags.c_contiguous
                     else numbers.tobytes() == hit[2])
                and pbc.tobytes() == hit[3]
                and (env_get("TM_CG_LEAN") or "").strip() != "0"):
            try:
                if hit[4](model.engine, pos, limit, _raw_stream(torch, rec["index"]),
                          (env_get("TM_STATIC_IO") or "").strip() != "0"):
                    model._auto_hits += 1
                    return _result(model, rec, stress, model._auto_volume)
            except Exception:
                model._discard_cuda_graph()
                raise
        # The same sufficient fixed-cell test as SkinGraphBuilder. It
        # checks every coordinate. Use the complete strain test otherwise.
        matched = (fixed and pos.flags.c_contiguous and _same_flags(numbers, ref["numbers"])
                   and _same_flags(pbc, ref["pbc"]))
        small = matched and _core._skin_fixed_motion(pos, ref["pos"], limit)
        volume = None
        if "radii2" in ref:
            reuse = small and _core._skin_radii_motion(pos, ref["pos"], ref["radii2"])
        elif not small and matched and 2048 <= len(pos) <= 65536 and limit > 0. and "roundoff" in ref:
            state = _core._skin_centred(pos, ref["pos"], nl.skin, limit, ref["roundoff"])
            reuse = state > 0 or (state == 0 and nl.reusable(atoms))
        elif (not fixed and 128 <= len(pos) <= 8192 and model.precision == "mixed"
              and nl.cutoff == 6. and 0 < nl.skin <= .32 and pos.flags.c_contiguous
              and pos.shape == ref["pos"].shape and cell.dtype == np.float64
              and cell.shape == (3, 3) and cell.flags.c_contiguous):
            reuse, volume = _strain_reuse(nl, atoms, pos, stamp)
        else:
            reuse = small or nl.reusable(atoms)
        if reuse:
            model._auto_hits += 1
            if portable and nl.skin == .8 and model._auto_hits <= 32:
                if small:
                    result = _recentre(model, nl, atoms, stress)
                    if result is not None:
                        return result
                else:
                    ref.pop("bounds", None)
            if fixed:
                volume = model._auto_volume
            elif stress and volume is None:
                volume = stress_volume(cell, pbc, model.is_polar)
            index = model._cuda_index()
            if torch.cuda.current_device() == index:
                if getattr(model, "_skin_rec", None) is not None:
                    out = _prepared(model, ref, pos, cell, stress, volume, index)
                    if out is not None:
                        return out
                return model._compute_skin_cuda(atoms, ref, cell, pbc, pos, stress, False, {}, volume)
            with torch.cuda.device(index):
                return model._compute_skin_cuda(atoms, ref, cell, pbc, pos, stress, False, {}, volume)
        # A small sample sets the width, but reuse checks all atoms. After two consecutive lists expire
        # without a hit, skip padded builds for 1, 2, 4, ... 32 calls. A reused list resets the count.
        if model._auto_hits:
            model._auto_backoff = 0
        else:
            misses = model._auto_backoff = getattr(model, "_auto_backoff", 0) + 1
            if misses > 1:
                model._auto_skip = min(32, 1 << (misses - 2))
        model._auto_nl = None

    width = _build_width(model, atoms, nl, portable)
    if width is None:
        # (below 64 atoms the engine's own search is faster than this one, except on the portable path)
        return _fresh_small(model, atoms, stress) if (8 if portable else 64) <= len(atoms) < 128 else None
    old = ref if nl is not None else None
    if portable and len(atoms) > 32768 and not _large_list_room(model, len(atoms), old):
        return None
    # Drop expired edge storage before allocating its replacement. Retain
    # only the metadata needed for a new search, without mutating a caller's
    # reference to the old record. A different version guards direct IO.
    device = old is not None and "dev" in old
    if device and len(atoms) >= 2048:
        old = old.copy()
        del old["dev"], ref
    nl = SkinGraphBuilder(model.r_max, _skin_species(model), skin=width, backend="cuda")
    nl.device_lists = len(atoms)
    if device and fixed:
        result = _rebuild(model, nl, old, atoms, stress, portable=portable)
        if result is not None:
            model._auto_hits = 0
            model._auto_nl = nl
            return result
    index = model._cuda_index()
    with torch.cuda.device(index):
        topology = nl.topology(atoms)
        volume = stress_volume(cell, pbc)
        # A changed cell needs fresh search metadata and image offsets.
        # Only per-atom labels survive, after checking every row.
        td = getattr(model, "_topo_dev", None)
        fresh = topology[0]
        result = None
        if (old is not None and td is not None and td[0] == old["version"] and td[1].device.index == index
                and "dev" in fresh and fresh.n_edges() and getattr(model, "_skin_rec", None) is not None
                and _same_flags(fresh["numbers"], old["numbers"]) and _same_flags(pbc, old["pbc"])):
            result = _direct(model, td, fresh, atoms, pos, stress, volume, index)
        else:
            result = model._compute_skin_cuda(atoms, *topology, stress, False, {}, volume)
    if result is not None:
        model._auto_hits = 0
        model._auto_volume = volume
        model._auto_nl = nl
    return result


def evaluate(model, atoms, stress, single):
    """Return None for a fresh evaluation on ineligible inputs or a cache miss."""
    if not isinstance(atoms, _Atoms):
        return None
    n, numbers, pos = len(atoms), atoms.numbers, atoms.positions
    if (numbers.dtype.kind not in "iu" or numbers.shape != (n,)
            or pos.dtype != np.float64 or pos.shape != (n, 3)):
        return None
    supported = getattr(model, "_auto_skin_supported", None)
    if supported is None:
        ops = " ".join(op.op for op in model.program.ops)
        supported = (model._sm100_repeated() and ops in (_MP, _MPA),
                     ops in (_MP, _MPA) and model.precision == "fp32" and model.radial == "spline")
        model._sm80_fp32_skin = (not supported[0] and supported[1]
                                 and torch.cuda.get_device_capability(model._cuda_index()) == (8, 0))
        model._sm80_mixed_skin = (not supported[0] and ops in (_MP, _MPA)
                                  and model.precision == "mixed" and model.radial == "spline"
                                  and torch.cuda.get_device_capability(model._cuda_index()) == (8, 0))
        model._auto_skin_supported = supported
    # Only model properties are stable. Recheck the call shape and size even on a hit.
    sm100, portable = supported
    # A batch of one has the same topology checks as a bare structure.
    # Keep the existing fp32 sequence policy where it applies. The caller
    # restores the batch dimensions after the checked single-system call.
    use_portable = portable and 8 <= n <= 32768 and (not single or not sm100 or n < 64)
    if (portable and single and 32768 < n <= 65536 and getattr(model, "_sm80_fp32_skin", False)
            and env_get("TM_SM80_AUTO_SKIN") != "0" and atoms.pbc.all() and _device_lists_on()):
        use_portable = True
    # Mixed precision changes the contractions, not the neighbour geometry.
    # Reuse the existing fully checked fp32 policy for either call shape.
    if (not sm100 and not portable and 64 <= n <= 32768
            and getattr(model, "_sm80_mixed_skin", False) and env_get("TM_SM80_AUTO_SKIN") != "0"):
        use_portable = True
    if not use_portable and not (sm100 and 8 <= n <= 131072):
        return None
    try:
        return _run(model, atoms, stress, use_portable)
    except RuntimeError as exc:
        if not _is_device_oom("cuda", exc):
            raise
    # Drop the padded list before retrying the ordinary tight cutoff.
    model._auto_nl = model._auto_probe = None
    model._auto_skip = model._auto_backoff = 0
    torch.cuda.empty_cache()
    return None
