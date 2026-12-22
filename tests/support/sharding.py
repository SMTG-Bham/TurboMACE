"""Split the suite over CI jobs by test file (``--shard K/N`` in tests/conftest.py)."""

import json
import platform
from collections import Counter
from pathlib import Path

SECONDS = Path(__file__).resolve().parents[1] / "data" / "shard_seconds.json"


def parse(text):
    """``"2/3"`` -> ``(2, 3)``."""
    k, _, n = text.partition("/")
    if not (k.isdecimal() and n.isdecimal() and 1 <= int(k) <= int(n)):
        raise ValueError(f"--shard takes K/N with 1 <= K <= N, not {text!r}")
    return int(k), int(n)


def recorded_seconds():
    """``{file: test seconds}`` last recorded on this system (``--file-seconds``), summed over the file's tests."""
    return json.loads(SECONDS.read_text()).get(platform.system(), {})


def assign(counts, seconds, n):
    """``{file: shard}`` (1 to ``n``) for ``counts`` (``{file: tests}``): the longest file first, to the shard with the
    least work. Files stay whole, so module fixtures and per-process caches are still shared. A file without a
    recorded time counts as many average tests as it has."""
    known = [f for f in counts if f in seconds]
    tests = sum(counts[f] for f in known)
    average = sum(seconds[f] for f in known) / tests if tests else 1.0
    work = {f: seconds.get(f, average * count) for f, count in counts.items()}
    load, shards = [0.0] * n, {}
    for f in sorted(work, key=lambda f: (-work[f], f)):
        k = min(range(n), key=lambda i: (load[i], i))
        load[k] += work[f]
        shards[f] = k + 1
    return shards


def select(files, shard):
    """Whether each test of ``files`` (its file, one entry per test) belongs to ``shard`` ``(k, n)``."""
    k, n = shard
    shards = assign(Counter(files), recorded_seconds(), n)
    return [shards[f] == k for f in files]
