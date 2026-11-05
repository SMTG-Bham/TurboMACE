"""JSONL ingestion for plan reports; callers retain file and record selection policies."""

import json
from pathlib import Path


def row_files(directory, row):
    return sorted(Path(directory).glob(f"{row}-*.jsonl"))


def read_jsonl(path, *, skip_blank=True):
    """Read in append order, preserving JSON errors and the caller's blank-line policy."""
    with open(path) as stream:
        for line in stream:
            if not skip_blank or line.strip():
                yield json.loads(line)


def latest(records, key):
    """Last record wins; retain each key's first insertion position."""
    chosen = {}
    for record in records:
        chosen[key(record)] = record
    return list(chosen.values())
