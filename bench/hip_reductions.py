"""HIP launch checks for short-range energy, ZBL and force/virial reductions."""

MARKER = "TM_BENCH_HIP_REDUCTIONS"
MODES = {
    # Disable readout composition on both sides so CEnergy actually runs.
    "energy-split": {"TM_FUSE": "6", "TM_ENERGY_FUSE": "0"},
    "energy-fused": {"TM_FUSE": "6", "TM_ENERGY_FUSE": "3"},
    "fold-off": {"TM_TAIL_FOLD": "0"},
    "fold-on": {"TM_TAIL_FOLD": "1"},
}
for _name, _small, _warp, _fuse in (
        ("auto", "-1", "1", "-1"), ("separate", "0", "0", "0"), ("small", "1", "0", "0"),
        ("warp", "0", "1", "0"), ("fused", "0", "1", "1")):
    MODES["tail-" + _name] = {
        "TM_TAIL_SMALL": _small, "TM_FORCES_WARP": _warp, "TM_TAIL_FUSE": _fuse,
        "TM_DVEC_VIR": _warp, "TM_DVEC_DEFER": "0", "TM_TAIL_FOLD": "1", "TM_CONV_BWD_FUSE": "0",
    }
for _name, _block, _forward, _backward in (
        ("auto", "-1", "1", "1"), ("warp", "0", "0", "0"), ("block", "1", "0", "0"),
        ("forward", "0", "1", "0"), ("pair", "0", "1", "1")):
    MODES["zbl-" + _name] = {
        "TM_ZBL_BLOCK": _block, "TM_ZBL_ES": _forward, "TM_ZBL_BWD_ES": _backward,
        "TM_EDGE_SUM2": "1", "TM_ZBL_DV": "1", "TM_ZBL_DV_WARP": "1",
    }
TRACKED = tuple(sorted({MARKER, "TM_ZBL_TABLE", "TM_ZBL_SKIP", "TM_ZBL_FAST", "TM_ZBL_F32",
                       "TM_DETERMINISTIC", *(k for switches in MODES.values() for k in switches)}))


def switches(mode, replay):
    return {MARKER: mode, "TM_HIP_EXPERIMENTAL_GRAPH": "1" if replay else "0", **MODES[mode]}


def check(case, env):
    mode = env[MARKER]
    replay = env.get("TM_BENCH_HIP_REPLAY")
    if (mode not in MODES or not case["device"].startswith("hip") or case["outputs"] != "efs"
            or case["scope"] not in ("graph", "resident") or not case["cache"]
            or case.get("validate", "oracle") != "oracle"
            or (case["batch"] != 1 and mode in ("tail-warp", "tail-fused"))
            or any(env.get(k) != v for k, v in switches(mode, replay).items())):
        raise ValueError("invalid HIP reduction benchmark case or switches")
    return mode


# Counts for a single evaluation. A comparison must exercise the requested
# path even if the hardware or model would otherwise permit a silent fallback.
_TAIL = {
    "tail-separate": {"dvec": 1, "forces": 1, "virial_part": 1},
    "tail-small": {"dvec": 1, "forces_virial": 1},
    "tail-warp": {"dvec_vir": 1, "forces_warp": 1},
    "tail-fused": {"dvec_vir_forces": 1},
}
_ZBL = {
    "zbl-block": {"zbl_block": 2}, "zbl-warp": {"zbl_warp": 2},
    "zbl-forward": {"density_zbl_fwd": 1, "zbl_warp": 1},
    "zbl-pair": {"density_zbl_fwd": 1, "density_zbl_bwd": 1},
}


def _matches(mode, counts, atoms, systems):
    if mode == "tail-auto":
        if systems == 1:
            mode = "tail-fused" if atoms <= 1280 else "tail-warp"
        else:
            mode = "tail-small" if atoms <= 1280 else "tail-separate"
    if mode == "zbl-auto":
        mode = "zbl-block" if atoms <= 4096 else "zbl-pair" if counts["density_zbl_fwd"] else "zbl-warp"
    if mode in _TAIL or mode in _ZBL:
        group = _TAIL if mode in _TAIL else _ZBL
        keys = {k for route in group.values() for k in route}
        if group is _TAIL:
            keys.update(("dvec_rows", "forces_dvec_fin", "pair_tail", "virial_fin"))
        return {k: counts[k] for k in keys if counts[k]} == group[mode]
    if mode.startswith("fold-"):
        return counts["zero_multi"] > 0 and counts["sys_energy"] == counts["seed"] == int(mode == "fold-off")
    fused = int(mode == "energy-fused")
    return (counts["energy_fwd"] == counts["energy_bwd"] == fused and counts["energy_final"] == 1 - fused
            and bool(counts["energy_axpy_ow"]) == bool(counts["energy_axpy"]) == (not fused))


def timed(mode, before, after, calls, replay, atoms, systems):
    """Validate eager submissions or the unchanged capture used by every replay."""
    if (mode not in MODES or any(type(n) is not int or n < 1 for n in (calls, atoms, systems))
            or after.get("tile_rows_active") != 0):
        raise ValueError("expected untiled HIP reductions")
    pre = {}
    counts = {}
    for key, end in after.items():
        if not key.startswith("hip_reduction/"):
            continue
        name = key.split("/")[1]
        start = before.get(key)
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f"invalid HIP reduction counter {key}")
        pre[key] = start
        if replay:
            captured = "hip_graph_reduction/" + name
            value = before.get(captured)
            if (type(value) is not int or type(after.get(captured)) is not int or value < 0
                    or value != after[captured] or start != end):
                raise ValueError(f"changed HIP reduction capture {name}")
            pre[captured] = value
            counts[name] = value
        else:
            counts[name], remainder = divmod(end - start, calls)
            if remainder:
                raise ValueError(f"inconsistent HIP launch count for {name}")
    try:
        matches = _matches(mode, counts, atoms, systems)
    except KeyError as exc:
        raise ValueError(f"missing HIP reduction counter {exc}") from exc
    if not matches:
        raise ValueError(f"expected HIP {mode} launches, got {counts}")
    return {"mode": mode, "calls": calls, "replay": replay, "before": pre,
            "kernels_per_call": {k: v for k, v in counts.items() if v}, "selected_launches_per_call": sum(counts.values())}


def comparable(left, right, valid_replay):
    modes = []
    try:
        for row in (left, right):
            case, memory, runtime = row["case"], row["memory"], row["provenance"]["runtime"]
            env = runtime["hip_switches"]
            replay = env.get("TM_BENCH_HIP_REPLAY")
            mode = check(case, env)
            saved = memory["hip_timed_reductions"]
            if (not runtime["hip_extension_sha256"] or row["accuracy"]["repeat_bitwise_equal"] is not True
                    or row["systems"] != case["batch"] or (replay and not valid_replay(row, replay))
                    or saved != timed(mode, saved["before"], memory["hip_engine_memory_report"],
                                      case["samples"] * case["iterations"], replay, row["atoms"], row["systems"])):
                return False
            modes.append(mode)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return modes[0] != modes[1] and modes[0].split("-")[0] == modes[1].split("-")[0]
