"""Compare saved independent-box Eco and Trotter water sweeps (#373).

Run this on the host. No checkpoint or accelerator is needed. Pair by
starting box within each sweep and use independent boxes for uncertainty.
The high-bead reference estimates bias. The lower reference is the timing
control. A resumed high-bead reference does not erase the other timings.

    python examples/pimd/eco_efficiency.py --beads 32 sweep-{18,19,20,21}.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import f


ENERGIES = ("potential", "kinetic_cv")
CASES = ("reference", "check", "trotter", "eco")


def samples(values):
    """Mean, standard error across independent boxes and a two-SEM absolute bound."""
    mean = float(np.mean(values))
    sem = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "sem": sem, "bound": abs(mean) + 2 * sem}


def walls(rows):
    """Full trajectory time in seconds for each sweep, with setup reported separately."""
    times = [None if r.get("resumed_trajectory") else r["wall_s"] for r in rows]
    if not all(t is None or np.isfinite(t) and t > 0 for t in times):
        raise ValueError("expected finite positive wall times or a missing time")
    result = {"wall_s": times, "setup_s": [r.get("setup_s") for r in rows],
              "propagation_s": [r.get("propagation_s") for r in rows],
              "torch_peak_bytes": [r.get("torch_peak_bytes") for r in rows],
              "process_peak_rss_bytes": [r.get("process_peak_rss_bytes") for r in rows],
              "mean_s": None, "spread": None}
    if None not in times:
        result.update(mean_s=float(np.mean(times)), spread=float(np.ptp(times) / np.mean(times)))
    return result


def efficiency(eco, check, wall_ratio):
    """Variance per independent box times mean wall cost, with two uncertainty estimates."""
    ve, vt = np.var(eco, ddof=1), np.var(check, ddof=1)
    if min(ve, vt) <= 0 or wall_ratio is None:
        return None
    gain = float(wall_ratio * vt / ve)
    # The F interval assumes independent normal populations. Also resample
    # the paired means together so the common initial box stays paired.
    df = len(eco) - 1
    factor = float(f.ppf(.975, df, df))
    rng = np.random.default_rng(373)
    ratios = []
    for _ in range(32):
        idx = rng.integers(len(eco), size=(128, len(eco)))
        a, b = np.var(eco[idx], axis=1), np.var(check[idx], axis=1)
        valid = (a > 0) & (b > 0)
        ratios.extend(wall_ratio * b[valid] / a[valid])
    interval = np.quantile(ratios, [.025, .975]).tolist() if len(ratios) >= 4000 else None
    return {"gain": gain, "variance_ratio_eco_over_check": float(ve / vt),
            "independent_f95": [gain / factor, gain * factor], "paired_bootstrap95": interval}


def cases(report, beads):
    rows = {"reference": report["reference"], "check": report["reference_check"]}
    if (any(r["scheme"] != "trotter" for r in rows.values())
            or not 1 < beads < rows["check"]["beads"] < rows["reference"]["beads"]):
        raise ValueError("need two increasing Trotter references above the candidate bead count")
    for name in ("eco", "trotter"):
        found = [r for r in report["runs"] if r["scheme"] == name and r["beads"] == beads]
        if len(found) != 1:
            raise ValueError(f"need exactly one {name} result at P={beads} per sweep")
        rows[name] = found[0]
    return rows


def check_inputs(reports, beads):
    """Check matched settings and reject repeated starting boxes or random streams."""
    first = reports[0]
    settings = {k: v for k, v in first["settings"].items() if k != "seed_base"}
    if not settings.get("independent_boxes"):
        raise ValueError("generate a different starting box per walker with --independent-boxes")
    rows = {k: [] for k in CASES}
    seen_boxes, seen_seeds = set(), set()
    for report in reports:
        if (settings != {k: v for k, v in report["settings"].items() if k != "seed_base"}
                or any(report[k] != first[k] for k in ("model_sha256", "discard_fs", "walkers", "r", "precision"))):
            raise ValueError("sweep settings, model, grids or precision differ")
        if len(report["generated_boxes"]) != settings["walkers"] or report["walkers"] != settings["walkers"]:
            raise ValueError("missing starting boxes")
        for box in report["generated_boxes"]:
            key = json.dumps(box["positions"], allow_nan=False)
            if key in seen_boxes:
                raise ValueError("repeated starting box")
            seen_boxes.add(key)
        for name, row in cases(report, beads).items():
            if row["seed"] in seen_seeds:
                raise ValueError("repeated case seed")
            seen_seeds.add(row["seed"])
            if rows[name] and rows[name][0]["beads"] != row["beads"]:
                raise ValueError("inconsistent bead counts")
            rows[name].append(row)
    return rows


def structure(rows):
    """Compare the H radius of gyration and peak-normalised OH and HH RDF errors."""
    radii = {k: np.array([r["rgyr_H"][0] for r in group]) for k, group in rows.items()}
    if any(not np.isfinite(v).all() or np.any(v <= 0) for v in radii.values()):
        raise ValueError("expected positive finite H radii")
    ref_radius = radii["reference"].mean()
    out = {k: {"relative_rgyr_H": float(v.mean() / ref_radius - 1)} for k, v in radii.items()}
    for label in ("OH", "HH"):
        data = {k: np.asarray([r["rdf"][label] for r in group], float) for k, group in rows.items()}
        ref = data["reference"].mean(0)
        peak = ref.max()
        if peak <= 0 or any(a.ndim != 2 or a.shape != data["reference"].shape
                            or not np.isfinite(a).all() for a in data.values()):
            raise ValueError(f"invalid {label} histograms")
        first, second = np.split(data["reference"], 2)
        noise = float(np.max(np.abs(first.mean(0) - second.mean(0))) / peak)
        for k, values in data.items():
            error = float(np.max(np.abs(values.mean(0) - ref)) / peak)
            out[k][label] = {"error": error, "noise": noise, "limit": max(.02, 1.5 * noise)}
    return out


def reference_fit(values, counts):
    """Fit X(P) - X(Pmax) against 1/P² - 1/Pmax² for each paired set of boxes."""
    scale = 1 / counts["reference"]**2
    x = np.array([1 / counts[k]**2 - scale for k in ("trotter", "check")])
    y = np.stack([values[k] - values["reference"] for k in ("trotter", "check")])
    slope = samples(y[0] / x[0] - y[1] / x[1])
    residual = samples(scale * (x @ y) / (x @ x))
    return {"slope_difference": slope, "reference_minus_limit": residual,
            "consistent": abs(slope["mean"]) <= 2 * slope["sem"]}


def assess(reports, beads):
    if len(reports) < 2 or len(reports) % 2:
        raise ValueError("use an even number of sweeps to split the reference for the RDF noise check")
    reports = sorted(reports, key=lambda r: r["settings"].get("seed_base", 11))
    seeds = [r["settings"].get("seed_base", 11) for r in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("repeated seed base")
    rows = check_inputs(reports, beads)
    walkers = reports[0]["walkers"]
    settings = reports[0]["settings"]
    if walkers < 1:
        raise ValueError("expected a positive walker count")
    counts = {name: group[0]["beads"] for name, group in rows.items()}
    timing = {k: walls(group) for k, group in rows.items()}
    shapes = structure(rows)
    reasons = []
    if settings["reference"] != [counts["check"], counts["reference"]]:
        raise ValueError("bead counts differ from sweep settings")
    if any(len(r["rdf"][k]) != len(reports[0]["r"]) for group in rows.values()
           for r in group for k in ("OH", "HH")):
        raise ValueError("RDF grid length differs from the saved histograms")
    grids = {(r.get("samples"), r.get("sample_interval")) for group in rows.values() for r in group}
    discard = reports[0]["discard_fs"]
    if len(grids) != 1 or any(not n or n < 2 or not interval or interval < 1 for n, interval in grids):
        reasons.append("missing or incompatible trajectory grids")
    else:
        n, interval = next(iter(grids))
        start = int(np.ceil(discard / (interval * settings["timestep"])))
        if settings["steps"] // interval - start + 1 != n:
            reasons.append("sample count disagrees with the regular trajectory grid")
    if discard < 8000 or settings["steps"] * settings["timestep"] - discard < 7000:
        reasons.append("less than 8 ps equilibration or 7 ps production")
    if settings["temperature"] != 250 or (beads, counts["check"], counts["reference"]) != (32, 128, 256):
        reasons.append("outside the 250 K liquid comparison at P = 32, 128 and 256")
    if len(seeds) < 4 or len(seeds) * walkers < 32:
        reasons.append("fewer than four sweeps or 32 independent boxes in the liquid check")
    if not reports[0]["model_sha256"]:
        reasons.append("no trained model digest")
    identity = rows["eco"][0].get("timing_identity") or {}
    build = identity.get("build", {})
    if (not identity.get("device_uuid") or not identity.get("driver_sha256") or
            not build.get("commit") or str(build.get("dirty")).lower() != "false"):
        reasons.append("unverified device or native build")
    if any(r.get("timing_identity") != identity for group in rows.values() for r in group):
        reasons.append("inconsistent case provenance")
    for k in ("eco", "check"):
        spread = timing[k]["spread"]
        if spread is None or spread > .05:
            reasons.append(f"{k} time missing or spread above 5%")
        s = shapes[k]
        if abs(s["relative_rgyr_H"]) > .005 or any(s[a]["error"] > s[a]["limit"] for a in ("OH", "HH")):
            reasons.append(f"{k} outside structural tolerance")
    ratio = None
    if timing["eco"]["mean_s"] and timing["check"]["mean_s"]:
        ratio = timing["check"]["mean_s"] / timing["eco"]["mean_s"]

    def vector(group, field):
        v = np.asarray([r[field] for r in group], dtype=float)
        if v.shape != (len(seeds), walkers) or not np.isfinite(v).all():
            raise ValueError(f"need one finite {field} per walker")
        return v.ravel()

    results = {}
    for name in ENERGIES:
        data = {k: vector(group, name + "_walker_means") for k, group in rows.items()}
        drift = {}
        for k, group in rows.items():
            field = name + "_walker_drift"
            if any(field not in r for r in group):
                reasons.append(f"{k} missing {name} half differences")
                continue
            change = samples(vector(group, field))
            drift[k] = change
            if abs(change["mean"]) > 2 * change["sem"]:
                reasons.append(f"{k} {name} drift")
        errors = {k: samples(v - data["reference"]) for k, v in data.items() if k != "reference"}
        if any(errors[k]["bound"] > 5 for k in ("eco", "check")):
            reasons.append(f"{name} outside 5 meV/molecule")
        fit = reference_fit(data, counts)
        diff = samples(data["eco"] - data["check"])
        if name == "kinetic_cv":
            if not fit["consistent"] or fit["reference_minus_limit"]["bound"] > .5:
                reasons.append("kinetic reference convergence unresolved")
            if abs(diff["mean"]) > 1:
                reasons.append("kinetic energies differ by more than 1 meV/molecule")
        elif abs(diff["mean"]) > 2 * diff["sem"]:
            reasons.append("potential energies differ by more than two standard errors")
        gain = efficiency(data["eco"], data["check"], ratio)
        if gain is None or gain["paired_bootstrap95"] is None:
            reasons.append(f"{name} efficiency interval unavailable")
        results[name] = {"drift": drift, "minus_reference": errors, "eco_minus_check": diff,
                         "reference_fit": fit, "efficiency": gain}

    useful = None
    if not reasons:
        useful = all(g["gain"] >= 2 and min(g["independent_f95"][0], g["paired_bootstrap95"][0]) > 1
                     for g in (result["efficiency"] for result in results.values()))
    return {"seeds": seeds, "beads": counts, "boxes": walkers * len(seeds), "timing": timing,
            "settings": {k: v for k, v in settings.items() if k != "seed_base"}, "discard_fs": reports[0]["discard_fs"],
            "timing_identity": identity, "model_sha256": reports[0]["model_sha256"], "structure": shapes,
            "wall_ratio": ratio, "energies_meV_per_molecule": results, "not_assessed": reasons, "useful_gain": useful}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--beads", type=int, default=32)
    parser.add_argument("sweeps", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = [p.read_bytes() for p in args.sweeps]
        result = assess([json.loads(raw) for raw in inputs], args.beads)
        result["source_sha256"] = {str(p): hashlib.sha256(raw).hexdigest()
                                   for p, raw in zip(args.sweeps, inputs, strict=True)}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        parser.error(f"cannot compare water sweeps ({exc})")


if __name__ == "__main__":
    main()
