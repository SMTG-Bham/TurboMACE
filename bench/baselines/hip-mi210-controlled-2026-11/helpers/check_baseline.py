from pathlib import Path
import json
import sys

path = Path(sys.argv[1])
report = json.loads(path.read_text())
rows = report["results"]
assert report["status"] == "pass", report["status"]
assert len(rows) == len(report["expected_case_ids"]) == 116
assert len({row["case_id"] for row in rows}) == 116
for row in rows:
    assert row["status"] == "success", row
    assert row["accuracy"]["passed"], row["case_id"]
    assert row["accuracy"]["repeat_bitwise_equal"], row["case_id"]
    assert "mace-torch fp64 public model API" in row["accuracy"]["oracle"], row["case_id"]
    assert "falling back to the exact radial MLP" not in row.get("stderr_tail", ""), row["case_id"]
summary = {
    "cases": len(rows), "accuracy_passed": len(rows), "repeat_bitwise_passed": len(rows),
    "independent_mace_oracle": len(rows), "source_metadata": report["metadata"],
    "timings": [{"name": row["case"]["name"], "atoms": row["atoms"],
                 "timing": row["timing"], "memory": row["memory"]} for row in rows],
}
path.with_name("baseline-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("BASELINE_ACCEPTED", len(rows), "accuracy, independent oracle and bitwise repeat checks")
