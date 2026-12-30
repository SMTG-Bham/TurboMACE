"""Apply the short water and aluminium NVE rejection checks from #1021 to a saved liquid-mts sweep."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import ks_2samp


LIMITS = dict(drift_mev_atom_ps=.5, temperature_relative=.05,
              spectrum_tv=.15, distance_ks=.05, msd_relative=.5, msd_A2=.2)


def _protocol(numbers):
    if (numbers == 13).all():
        return "aluminium", dict(**LIMITS, bin_width_per_fs=.01, excursion_mev_atom=5.)
    h = np.count_nonzero(numbers == 1)
    if h == 2 * np.count_nonzero(numbers == 8) and 3 * h == 2 * len(numbers):
        return "water", dict(**LIMITS, bin_width_per_fs=.025, excursion_mev_atom=2.)
    raise ValueError("these thresholds cover only water and aluminium")


def _spectrum(v, dt, width, weight=None):
    """One-sided, Hann-windowed velocity power grouped into fixed frequency bins, with ``weight(frequency)``."""
    n = len(v)
    centered = v - v.mean(axis=0)
    z = np.fft.rfft(centered * np.hanning(n)[:, None, None], axis=0)
    power = (np.abs(z)**2).sum(axis=(1, 2))
    power[1:] *= 2.
    if n % 2 == 0:
        power[-1] *= .5
    if weight is not None:
        power *= weight(np.fft.rfftfreq(n, dt))
    # Empty high-frequency bins cancel at matched sample times.
    bins = np.floor(np.fft.rfftfreq(n, dt) / width + 1.e-10)
    grouped = np.bincount(np.unique(bins, return_inverse=True)[1].ravel(), weights=power)
    total = grouped.sum()
    if not 0 < total < np.inf:
        raise ValueError("need a finite nonzero velocity spectrum")
    return grouped / total


def _distance_cdf_samples(x, lengths):
    i, j = np.triu_indices(x.shape[1], 1)
    d = x[:, i] - x[:, j]
    d -= lengths * np.rint(d / lengths)
    return np.linalg.norm(d, axis=-1).ravel()


def _load(path, mode, k, q, duration):
    with np.load(path, allow_pickle=False) as data:
        x, v, e, mass, numbers, cell = (data[key] for key in
                                       ("positions", "velocities", "total_ev", "mass", "numbers", "cell"))
        dt, m = data["inner_fs"].item(), data["m"].item()
        plan = data["study_json"].item() if "study_json" in data else None
        unsafe = data["unsafe_water_step"].item() if "unsafe_water_step" in data else None
        if plan is not None and not isinstance(plan, str):
            raise ValueError(f"{path} has an invalid study record")
        if plan is not None and (data["mode"].item(), data["start"].item(), data["ratio"].item()) != (mode, k, q):
            raise ValueError(f"{path} disagrees with its saved trial label")
    if (type(dt) not in (int, float) or not 0 < dt < np.inf
            or type(m) is not int or m != (q if mode == "split" else 1)):
        raise ValueError(f"{path} has an invalid timestep or ratio")
    expected = duration / (dt * m)
    if expected < 3 or not np.isfinite(expected) or abs(expected - round(expected)) > 1.e-9:
        raise ValueError("need at least three complete outer intervals and an integral step count")
    if (numbers.ndim != 1 or numbers.dtype.kind not in "iu" or len(numbers) < 2
            or mass.shape != numbers.shape or not np.isfinite(mass).all() or not (mass > 0).all()
            or cell.shape != (3, 3) or not np.isfinite(cell).all() or not (np.diag(cell) > 0).all()
            or not np.array_equal(cell, np.diag(np.diag(cell)))):
        raise ValueError(f"{path} needs valid atoms, masses and a diagonal cell")
    n = len(numbers)
    if (e.ndim != 1 or not (1 if unsafe is not None else 2) <= len(e) <= round(expected) + 1
            or x.shape != (1 + m * (len(e) - 1), n, 3)
            or v.shape != (len(e), n, 3)):
        raise ValueError(f"{path} has inconsistent endpoint or inner samples")
    if unsafe is not None and (mode != "split" or type(unsafe) is not int or plan is None
                               or json.loads(plan).get("water") is not True
                               or list(numbers) != [8, 1, 1] * (len(numbers) // 3)
                               or not len(x) <= unsafe < len(x) + m or unsafe > round(expected) * m):
        raise ValueError(f"{path} has an inconsistent water guard step")
    if not all(a.dtype.kind in "iuf" and np.isfinite(a).all() for a in (x, v, e, mass, cell)):
        raise ValueError(f"{path} needs finite real trajectories")
    return dict(x=x.astype(float, copy=False), v=v.astype(float, copy=False), energy=e.astype(float, copy=False),
                numbers=numbers, mass=mass, cell=cell, dt=dt, m=m, plan=plan,
                unsafe=unsafe, complete=len(e) == round(expected) + 1)


def _compare(ref, run, mode, q, limits):
    width = limits["bin_width_per_fs"]
    dt = run["dt"] * run["m"]
    if not np.isclose(dt, ref["dt"] * q, rtol=1.e-12, atol=0):
        raise ValueError("timestep does not match the reference and ratio")
    for key in ("x", "v", "energy"):
        if not np.array_equal(ref[key][0], run[key][0]):
            raise ValueError(f"different initial {key} in matched trials")
    n = len(ref["numbers"])
    delta = (run["energy"] - run["energy"][0]) * 1000 / n
    result = dict(outer_fs=dt, outer_steps=len(delta) - 1, excursion_mev_atom=float(np.max(np.abs(delta))))
    if run["unsafe"] is not None:
        return dict(**result, unsafe_water_step=run["unsafe"], failures=["water geometry"], passed=False)
    if not run["complete"] or result["excursion_mev_atom"] >= 20.:
        return dict(**result, failures=["aborted"], passed=False)

    # Compare at identical physical times. For split runs, also compare
    # the full bandwidth of the inner position increments.
    v, v0 = run["v"], ref["v"][::q]
    x, x0 = run["x"][::run["m"]], ref["x"][::q]
    mass = ref["mass"][:, None]
    kinetic = (mass * v0**2).sum()
    if not 0 < kinetic < np.inf:
        raise ValueError("expected positive reference kinetic energy")
    result["temperature_relative"] = float(abs((mass * v**2).sum() / kinetic - 1.))
    result["drift_mev_atom_ps"] = float(np.polyfit(np.arange(len(delta)) * dt * .001, delta, 1)[0])
    result["endpoint_tv"] = float(.5 * np.abs(_spectrum(v, dt, width) - _spectrum(v0, dt, width)).sum())
    if mode == "split":
        fast, baseline = [_spectrum(np.diff(s["x"], axis=0), ref["dt"], width) for s in (run, ref)]
        result["inner_tv"] = float(.5 * np.abs(fast - baseline).sum())
    distances = [_distance_cdf_samples(y, np.diag(ref["cell"])) for y in (x, x0)]
    result["distance_ks"] = float(ks_2samp(*distances, method="asymp").statistic)

    def msd(y):
        disp = y[len(y) * 3 // 4:] - y[0]
        return float(np.mean((disp[:, ref["numbers"] != 1]**2).sum(axis=-1)))

    a, b = msd(x), msd(x0)
    result.update(heavy_msd_A2=a, reference_msd_A2=b)
    failed = dict(excursion=result["excursion_mev_atom"] > limits["excursion_mev_atom"],
                  drift=abs(result["drift_mev_atom_ps"]) > limits["drift_mev_atom_ps"],
                  temperature=result["temperature_relative"] > limits["temperature_relative"],
                  spectrum=max(result["endpoint_tv"], result.get("inner_tv", 0.)) > limits["spectrum_tv"],
                  distances=result["distance_ks"] > limits["distance_ks"],
                  msd=abs(a - b) > max(limits["msd_A2"], limits["msd_relative"] * b))
    return dict(**result, failures=[key for key, fail in failed.items() if fail], passed=not any(failed.values()))


def _grid(root, starts):
    arms = {}
    for path in root.glob("*.npz"):
        if not path.name.startswith(("full-", "split-")):
            continue
        match = re.fullmatch(r"(full|split)-(0|[1-9]\d*)-([1-9]\d*)\.npz", path.name)
        if not match or int(match[2]) >= starts:
            raise ValueError(f"unexpected trial {path.name}")
        arms.setdefault(int(match[2]), set()).add((match[1], int(match[3])))
    if ("full", 1) not in arms.get(0, ()) or not any(mode == "split" for mode, _ in arms[0]):
        raise ValueError("need full-0-1.npz and at least one split ratio")
    if len(arms) != starts or any(group != arms[0] for group in arms.values()):
        raise ValueError("need the same trial grid for every start")
    return sorted(arms[0])


def _check_plan(first, grid, starts, duration):
    if first["plan"] is None:
        return None  # Old files can only be checked against the observed grid.
    plan = json.loads(first["plan"])
    expected = {("full", q) for q in plan["full_ratios"]} | {("split", q) for q in plan["ratios"]}
    if (len(plan["test_sha256"]) != starts or plan["duration_fs"] != duration
            or plan["inner_fs"] != first["dt"] or expected != set(grid)):
        raise ValueError("saved plan disagrees with the starts, duration, reference step or trial grid")
    return hashlib.sha256(first["plan"].encode()).hexdigest()


def assess(root, starts, duration):
    """Evaluate every start with one mass-matched reference and the published short-run thresholds."""
    if type(starts) is not int or starts < 2 or not 0 < duration < np.inf:
        raise ValueError("need at least two starts and a finite positive duration")
    grid = _grid(root, starts)
    first = _load(root / "full-0-1.npz", "full", 0, 1, duration)
    study = _check_plan(first, grid, starts, duration)
    name, limits = _protocol(first["numbers"])
    seen, rows = set(), []
    for k in range(starts):
        ref = first if k == 0 else _load(root / f"full-{k}-1.npz", "full", k, 1, duration)
        if not ref["complete"] or ref["dt"] != first["dt"]:
            raise ValueError("need complete direct references with one common timestep")
        initial = (ref["x"][0].tobytes(), ref["v"][0].tobytes())
        if initial in seen:
            raise ValueError("duplicate starting state")
        seen.add(initial)
        for mode, q in grid:
            run = ref if (mode, q) == ("full", 1) else _load(root / f"{mode}-{k}-{q}.npz", mode, k, q, duration)
            if run["plan"] != first["plan"]:
                raise ValueError("mixed study inputs")
            if not all(np.array_equal(run[key], first[key]) for key in ("numbers", "mass", "cell")):
                raise ValueError("different atoms, masses or cell")
            result = _compare(ref, run, mode, q, limits)
            rows.append(dict(mode=mode, ratio=q, start=k, **result))

    # A bad small-step control makes relative comparisons inconclusive.
    valid = all(r["passed"] for r in rows if (r["mode"], r["ratio"]) == ("full", 1))
    passed = {mode: [q for method, q in grid if method == mode and valid
                     and all(r["passed"] for r in rows if r["mode"] == mode and r["ratio"] == q)]
              for mode in ("full", "split")}
    best = {mode: max(ratios) * first["dt"] if ratios else None for mode, ratios in passed.items()}
    return dict(system=name, atoms=len(first["numbers"]), starts=starts, duration_fs=duration, inner_fs=first["dt"],
                study_sha256=study, masses_u=first["mass"].tolist(), valid_control=valid,
                limits=limits, passing_ratios=passed, largest_passing_fs=best, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, help="one saved NVE sweep")
    ap.add_argument("--starts", type=int, required=True, help="number of independent test trajectories")
    ap.add_argument("--duration-fs", type=float, required=True, help="intended physical time per trial")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.output.suffix != ".json" or (args.output.exists() and
                any(args.output.samefile(path) for path in args.directory.glob("*.npz"))):
            raise ValueError("use a separate .json output")
        report = assess(args.directory, args.starts, args.duration_fs)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        ap.error(str(exc))
    if report["study_sha256"] is None:
        print("Legacy files. Only the observed trial grid can be checked. Input hashes are unavailable.")
    print("Largest outer steps passing on all starts in fs", report["largest_passing_fs"])
    return 0 if report["passing_ratios"]["split"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
