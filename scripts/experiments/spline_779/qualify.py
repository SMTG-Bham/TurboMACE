"""Render paired accuracy and throughput from probe.py artifacts, separate from timings."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def row(*items):
    print("| " + " | ".join(str(x) for x in items) + " |")


def header(*labels):
    print()
    row(*labels)
    print("|---|" + "---:|" * (len(labels) - 1))


def read(directory, tag, key):
    frames = list(map(json.loads, (directory / f"{tag}.jsonl").read_text().splitlines()))
    data, = [f for f in frames if f["case"] == key]
    assert data["tracked"] and data["tag"] == tag
    return data


def compare(directory, tag, ref_dir, reference, case):
    with np.load(directory / f"{tag}-{case}.npz") as x, np.load(ref_dir / f"{reference}-{case}.npz") as y:
        n = len(y["forces"])
        assert float(x["volume"]) == float(y["volume"])
        cols = [("energy", n), ("node_energy", 1), ("forces", 1), ("dE_dstrain", float(y["volume"])), ("fd", 1)]
        if not all(x[k].shape == y[k].shape for k, _ in cols):
            raise ValueError("inconsistent output shapes")
        errors = [np.max(abs(x[k] - y[k])) / scale for k, scale in cols]
        assert np.isfinite(errors).all()
        return errors


def summary(root, reverse=None):
    times, numbers, nve, fp32 = [], [], [], []
    modes = [(root, "fp32", "2"), (root, "mixed", "2")]
    if reverse:
        modes.append((reverse, "fp32", "1"))
    for directory, prec, compact in modes:
        for model, cells in [("mpa0", ["si4", "si8", "oxide", "contact", "cutoff"]),
                             ("omat", ["alloy", "contact", "cutoff"])]:
            for case in cells:
                ids = [f"{model}-{prec}-{suffix}" for suffix in ("0a", compact+"a", compact+"b", "0b")]
                base, trial, repeat, back = [read(directory, tag, case) for tag in ids]
                assert base["edges"] == trial["edges"] == repeat["edges"] == back["edges"]
                label = f"{model} {case} {prec} {compact}"
                if "us" in base:
                    values = {}
                    for k in ("us", "first_ms", "resident", "peak", "peak_rss_kib", "md_steps_s"):
                        if k not in base:
                            continue
                        op = max if k.startswith("peak") else mean
                        values[k] = [op((base[k], back[k])), op((trial[k], repeat[k]))]
                    a, b = values["us"]
                    def show(k, scale=1, decimals=1):
                        return " → ".join(f"{v/scale:,.{decimals}f}" for v in values[k]) if k in values else "–"
                    times.append([label, f"{a:,.2f}", f"{b:,.2f}", f"{100*(b/a-1):+.2f}%",
                                  " → ".join(f"{1.e6*base['n']/v:,.0f}" for v in (a, b)),
                                  show("md_steps_s"), show("first_ms"), show("resident", 2**20),
                                  show("peak", 2**20), show("peak_rss_kib", 1024, 0)])
                exact = model + "-exact-0a"
                checks = []
                for j in (1, 2):
                    checks.append([*compare(directory, ids[j], root, exact, case),
                                   *compare(directory, ids[j], directory, ids[0 if j == 1 else 3], case),
                                   max(trial["fd_error"], repeat["fd_error"])])
                numbers.append([label] + [f"{v:.3g}" for v in np.max(checks, axis=0)])
                if prec == "mixed":
                    diffs = [compare(directory, ids[j], root, model+"-fp32-"+suffix, case)
                             for j, suffix in [(1, "0a"), (2, "0b")]]
                    fp32.append([label] + [f"{v:.3g}" for v in np.max(diffs, axis=0)])
                if "drift" in base:
                    exact_dir = reverse if case == "oxide" and reverse else root
                    ref = read(exact_dir, exact, case)
                    show_drift = lambda k: " → ".join(f"{x[k]:.3g}" if k in x else "–" for x in (ref, base, trial))
                    nve.append([label, show_drift("drift"), show_drift("span")])
    print("## Tracked allocations and paired timings")
    header("Model, case, precision, mode", "Full µs", "Packed µs", "Change", "Atom-steps/s", "MD steps/s",
           "First ms", "Resident MiB", "Peak MiB", "Peak RSS MiB")
    for r in times:
        row(*r)
    print("\n## Maximum absolute differences")
    header("Model, case, precision, mode", "E exact", "Site exact", "F exact", "Stress exact", "FD exact",
           "E full", "Site full", "F full", "Stress full", "FD full", "Own FD")
    for r in numbers:
        row(*r)
    print("\n## Mixed with forward packing against ordinary fp32")
    header("Model, case, precision, mode", "Energy", "Site", "Force", "Stress", "FD")
    for r in fp32:
        row(*r)
    print("\n## Conserved energy per atom")
    header("Model, case, precision, mode", "Drift, exact → full → packed", "Range, exact → full → packed")
    for r in nve:
        row(*r)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("forward", type=Path)
    cli.add_argument("--receivers", type=Path)
    args = cli.parse_args()
    summary(args.forward, args.receivers)
