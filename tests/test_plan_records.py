"""Append order, strict parsing and rerun selection are reporting contracts."""

import json

import pytest

from bench.plan.records import latest, read_jsonl, row_files


def test_row_files_and_records_preserve_filename_then_append_order(tmp_path):
    (tmp_path / "P1-z.jsonl").write_text('{"v": 3}\n')
    (tmp_path / "P1-a.jsonl").write_text('{"v": 1}\n\n{"v": 2}\n')
    (tmp_path / "P2-a.jsonl").write_text('{"v": 4}\n')
    files = row_files(tmp_path, "P1")
    assert [p.name for p in files] == ["P1-a.jsonl", "P1-z.jsonl"]
    assert [r["v"] for path in files for r in read_jsonl(path)] == [1, 2, 3]
    assert row_files(tmp_path, "missing") == []


def test_json_errors_and_explicit_blank_policy_are_retained(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"v": 1}\n\n')
    with pytest.raises(json.JSONDecodeError):
        list(read_jsonl(path, skip_blank=False))
    path.write_text('{"v": 1}\nmalformed\n')
    with pytest.raises(json.JSONDecodeError):
        list(read_jsonl(path))
    with pytest.raises(FileNotFoundError):
        list(read_jsonl(tmp_path / "missing.jsonl"))


def test_latest_keeps_last_value_and_first_key_position():
    records = [{"key": "b", "value": 1}, {"key": "a", "value": 2}, {"key": "b", "value": 3}]
    assert latest(records, lambda row: row["key"]) == [records[2], records[1]]
