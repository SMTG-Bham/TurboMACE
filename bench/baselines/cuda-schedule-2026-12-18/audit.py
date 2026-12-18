"""Verify the pilot data before publishing decisions. Usage: python audit.py"""
import csv
import json
import math
from pathlib import Path

def read(name):
    with Path(name + ".csv").open(newline="") as stream:
        return list(csv.DictReader(stream))

def index(rows):
    records = {(r["device"], r["case"]): r for r in rows}
    assert len(rows) == len(records)
    return records

def decide(row, confirmation):
    if row["decision"] == "stock":
        return "stock"
    if confirmation is None or confirmation["mode"] != row["decision"]:
        return "stock"
    gains = [row["calibration_gain_pct"], row["first_pct"], row["second_pct"], confirmation["gain_pct"]]
    if not all(math.isfinite(float(x)) and float(x) >= 3 for x in gains):
        return "stock"
    return row["decision"]

def main():
    trials = read("training")
    scored = index(read("validation"))
    checked = index(read("confirmation"))
    assert len(scored) == 18 and len(checked) == 12
    assert checked.keys() <= scored.keys()
    assert len(trials) == 180
    keep = []
    for key, row in scored.items():
        candidates = [r for r in trials if (r["device"], r["case"]) == key]
        assert len(candidates) == 10
        assert {r["mode"] for r in candidates} == {f"{f}{r}" for f in range(5) for r in range(2)}
        assert all(r["confirmed"] == "True" and float(r["ms"]) > 0 for r in candidates)
        best = min(candidates, key=lambda r: float(r["ms"]))
        assert row["winner"] == best["mode"] and best["chosen"] == "True"
        assert sum(r["chosen"] == "True" for r in candidates) == 1
        expected = row["winner"] if min(float(row[k]) for k in ("calibration_gain_pct", "first_pct")) >= 3 else "stock"
        assert row["decision"] == expected
        for k, tol in [("energy_per_atom", 1e-5), ("force", 1e-5), ("stress", 1e-6)]:
            assert 0 <= float(row[k]) <= tol
        check = checked.get(key)
        if check:
            assert row["decision"] == check["mode"]
            speed = float(check["base_ms"]) / float(check["policy_ms"])
            assert abs((speed - 1) * 100 - float(check["gain_pct"])) < 0.01
            assert 1 / speed <= 1.03
        pick = decide(row, check)
        if pick != "stock":
            keep.append(dict(device=key[0], case=key[1], mode=pick, gain_pct=check["gain_pct"]))
    print(json.dumps(keep, indent=2))
    print(f"{len(trials)} schedules, {len(scored)} selections, {len(checked)} confirmations, {len(keep)} retained")

if __name__ == "__main__":
    main()
