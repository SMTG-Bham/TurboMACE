"""Check the archived comparisons with the Python standard library."""

import csv
import re
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median


def load(name):
    with Path(__file__).with_name(name + ".csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_rates(row, other):
    n = int(re.match(r"(?:si|sto)([0-9]+)", row["case"])[1])
    for kind in ("baseline", other):
        ms = float(row[kind + "_ms"])
        assert isclose(float(row[kind + "_atom_steps_s"]), n * 1000 / ms, rel_tol=6e-5, abs_tol=1)
    change = 100 * (float(row[other + "_ms"]) / float(row["baseline_ms"]) - 1)
    assert abs(change - float(row["change_pct"])) < .01


def main():
    builds = {(r["gpu"], r["extension"][:16]): r for r in load("builds")}
    assert len(builds) == len(load("builds"))
    for row in load("cache"):
        gpu = row["gpu"].removeprefix("NVIDIA ").removeprefix("GeForce ")
        assert (gpu, row["extension"]) in builds
        assert builds[gpu, row["extension"]]["native_revision"] == row["old_revision"]
        assert re.fullmatch("[0-9a-f]{40}", row["new_revision"])
        for phase in ("first", "warm"):
            assert all(float(row[k + "_" + phase + "_ms"]) > 0 for k in ("old", "new"))
    cases = defaultdict(list)
    for row in load("paired"):
        check_rates(row, "candidate")
        for kind in ("baseline", "candidate"):
            assert (row["gpu"], row[kind + "_extension"]) in builds
            assert re.fullmatch("[0-9a-f]{40}", row[kind + "_revision"])
            assert float(row[kind + "_peak_rss_mib"]) > 0
        diff = float(row["change_pct"])
        if abs(diff - 3.) > .001:
            assert row["gate"] == ("pass" if diff < 3 else "regression")
        group = row["job"], row["phase"].rstrip("0123456789"), row["variant"], row["case"]
        cases[group].append(diff)
    print("Groups with at least one slowdown above 3%")
    for group, changes in sorted(cases.items()):
        if max(changes) > 3:
            print(*group, "median %.2f%%" % median(changes), changes)

    for row in load("oracle"):
        assert (row['gpu'], row['extension']) in builds
        assert re.fullmatch('[0-9a-f]{40}', row['revision'])

    for row in load("replay"):
        check_rates(row, "tuned")
        assert (row["gpu"], row["extension"]) in builds
        for name, tag in (("default", "baseline"), ("tuned", "tuned")):
            value = median(float(row[f"{name}{i}_ms"]) for i in range(1, 5))
            assert abs(value - float(row[tag + "_ms"])) < 2e-6
        total = float(row["tuned_ms"]) * int(row["steps"]) / 1000 + float(row["search_s"])
        assert abs(total - float(row["tuned_including_search_s"])) < 2e-5
        expected = 100 * (total / float(row["default_s"]) - 1)
        assert abs(float(row["including_search_pct"]) - expected) < .01
        if row["break_even_steps"]:
            steps = int(row["steps"])
            saving = float(row["default_s"]) - float(row["tuned_including_search_s"]) + float(row["search_s"])
            assert saving > 0
            # Input durations are rounded to microseconds.
            assert abs(saving * int(row["break_even_steps"]) / steps - float(row["search_s"])) < (
                saving / steps + 2e-6 * int(row["break_even_steps"]) / steps + 1e-6
            )
        assert sum(int(pair.split("=")[1]) for pair in row["actual"].split()) == int(row["steps"])

    pairs = defaultdict(list)
    for row in load("pruning"):
        assert (row["gpu"], row["extension"]) in builds
        assert re.fullmatch("[0-9a-f]{40}", row["revision"])
        partial = [int(x.split("=")[1]) for x in row["partial"].split()]
        assert all(17 <= n < 32 for n in partial)
        assert sum(32 - n for n in partial) == int(row["omitted_calls"])
        assert (int(row["screen_calls"]) + int(row["omitted_calls"])) % 32 == 0
        assert not partial or row["version"] == "bounded"
        pairs[row["job"], row["case"], row["pair"]].append(row)
    for (_, _, index), rows in pairs.items():
        assert [r["order"] for r in rows] == ["0", "1"]
        assert [r["version"] for r in rows] == ["full", "bounded"][::(-1) ** int(index)]
    for row in load("shared"):
        assert re.fullmatch("[0-9a-f]{40}", row["revision"])
        assert (row["gpu"], row["extension"]) in builds
        if row["status"] == "launch_failed":
            assert row["gpu"] == "RTX 3060" and row["J"] == "4"
            continue
        fallback = row["J"] == "4" and int(row["limit_bytes"]) < 122880
        assert (row["one_warp_fallback"] == "True") == fallback
        assert isclose(64000 / float(row["ms"]), float(row["atom_steps_s"]), abs_tol=1)
        assert max(float(row[k]) for k in ("energy_eV", "force_eV_A", "stress_eV_A3")) < 1e-10
    for row in load("alternating") + load("rotation") + load("crossover"):
        check_rates(row, "candidate")
        for variant in ("baseline", "candidate"):
            assert (row["gpu"], row[variant + "_extension"]) in builds
            assert re.fullmatch("[0-9a-f]{40}", row[variant + "_revision"])

    orders = defaultdict(list)
    for row in load("rotation"):
        orders[row["job"], row["case"]].append(row["order"])
        check_rates({**row, "change_pct": row["plain_change_pct"]}, "plain")
    for seq in orders.values():
        assert len(set(seq)) == 6 and all(seq.count(p) == 3 for p in seq)

    cross = defaultdict(list)
    for row in load("crossover"):
        cross[row["job"], row["case"]].append(row["order"].split())
        check_rates({**row, "change_pct": row["plain_change_pct"]}, "plain")
        for worker, group in (("base", "baseline"), ("plain", "plain"), ("tuned", "candidate")):
            avg = (float(row[worker + "1_ms"]) + float(row[worker + "2_ms"])) / 2
            assert abs(avg - float(row[group + "_ms"])) < 2e-6
    for windows in cross.values():
        assert len(windows) == 12
        for column in zip(*windows):
            assert len(set(column)) == 6 and all(column.count(k) == 2 for k in column)
        adjacent = [pair for row in windows for pair in zip(row, row[1:])]
        assert len(set(adjacent)) == 30 and all(adjacent.count(pair) == 2 for pair in adjacent)

    compiles = load("compiles")
    binaries = defaultdict(list)
    for row in compiles:
        arch = int(row["arch"])
        assert row["form"] == ("paired" if arch == 100 else "scalar")
        assert all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("source", "header", "cubin"))
        assert 0 < int(row["REG"]) <= 255
        binaries[arch, row["model"]].append(row)
    assert len(binaries) == 24 and len(compiles) == 120
    for (arch, model), kernels in binaries.items():
        assert {k["kernel"] for k in kernels} == {"grid", "slab", "reuse", "pair", "four"}
        assert len({k["cubin"] for k in kernels}) == 1
        assert {k["source"] for k in kernels} == {k["source"] for k in binaries[arch, "si"]}

    silicon = {r["tm_export"] for r in load("comparison") if r["case"].startswith("si")}
    assert len(silicon) == 1
    for name, count, gpu in (("comparison", 10, "RTX 3060"),
                             ("b200", 8, "B200"), ("long-b200", 2, "B200")):
        comparisons = load(name)
        assert len({r["case"] for r in comparisons}) == len(comparisons) == count
        peers = ("std", "xl") if gpu == "RTX 3060" else ("std",)
        for row in comparisons:
            n = int(row["n"])
            assert row["base_export"] == row["tm_export"]
            assert int(row["timed_frames"]) == (32768 if name == "long-b200" else 192)
            assert float(row["cache_hit_s"]) > 0 and float(row["calibration_s"]) > 0
            if row["case"].startswith("si"):
                assert row["tm_export"] in silicon
            assert (gpu, row["extension"][:16]) in builds
            assert re.fullmatch("[0-9a-f]{40}", row["revision"])
            for tag in ("tm", "base", *peers):
                ms = float(row[tag + "_ms"])
                average = sum(float(row[f"{tag}_round{i}"]) for i in (1, 2)) / 2
                assert abs(ms - average) < 2e-6 and ms > 0
                # Each mean is rounded independently to a nanosecond
                # and each throughput to a whole atom-step per second.
                rate = float(row[tag + "_atom_steps_s"])
                assert n * 1000 / (ms + 5e-7) - .5 <= rate <= n * 1000 / (ms - 5e-7) + .5
                if tag != "tm":
                    assert abs(ms / float(row["tm_ms"]) - float(row["tm_over_" + tag])) < 1e-5
                    for key, limit in (("e_atom_eV", 1e-5), ("f_eV_A", 1e-5), ("s_eV_A3", 1e-6)):
                        assert 0 <= float(row[tag + "_" + key]) <= limit
        for tag in peers:
            ratios = [float(row["tm_over_" + tag]) for row in comparisons]
            print(name, tag, "speed ratio", min(ratios), max(ratios))

    for row in load("stability"):
        d = [float(row[f"pair{i}_pct"]) for i in range(1, 9)]
        assert abs(median(d) - float(row["median_change_pct"])) < .002
    for name in ("oracle", "moving", "replay"):
        rows = load(name)
        energy = "energy_atom_eV" if name == "moving" else "energy_eV_atom"
        for key, limit in ((energy, 1e-5), ("force_eV_A", 1e-5), ("stress_eV_A3", 1e-6)):
            peak = max(float(row[key]) for row in rows)
            print(name, key, peak)
            assert peak <= limit


if __name__ == "__main__":
    main()
