"""The CI split of the suite (support.sharding): every test file runs in exactly one shard."""

from collections import Counter

import pytest

from support import sharding


def test_every_file_has_one_shard_and_the_work_is_balanced():
    seconds = {f"known_{i}.py": 10.0 * (i + 1) for i in range(20)}
    counts = {**{f: 5 for f in seconds}, **{f"new_{i}.py": 3 for i in range(7)}}
    for n in (1, 2, 3, 5):
        shards = sharding.assign(counts, seconds, n)
        assert shards.keys() == counts.keys() and set(shards.values()) == set(range(1, n + 1))
        assert shards == sharding.assign(dict(reversed(counts.items())), seconds, n)  # not the collection order
        load = Counter()
        for f, k in shards.items():
            load[k] += seconds.get(f, 63.0)  # 3 tests of the known files' average 21 s
        assert max(load.values()) - min(load.values()) <= 200


def test_selection_is_a_partition():
    files = ["a.py"] * 3 + ["b.py"] + ["c.py"] * 2
    picked = [sharding.select(files, (k, 3)) for k in (1, 2, 3)]
    assert [sum(column) for column in zip(*picked)] == [1] * len(files)


def test_recorded_files_exist():
    root = sharding.SECONDS.parents[2]
    import json

    for system, files in json.loads(sharding.SECONDS.read_text()).items():
        assert system in ("Linux", "Darwin") and not [f for f in files if not (root / f).is_file()]


@pytest.mark.parametrize("text", ["0/2", "3/2", "1", "a/b", "1/0", "-1/2"])
def test_bad_shards_are_refused(text):
    with pytest.raises(ValueError, match="--shard"):
        sharding.parse(text)
    assert sharding.parse("2/3") == (2, 3)
