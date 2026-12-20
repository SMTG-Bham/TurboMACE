"""The CUDA spline-table study's parsing, element sets and case lists (no GPU needed; #970-#972, #1024)."""

import argparse
from collections import Counter

import pytest

from bench.cuda_spline_tables import BIG, SETS, cases, cell, parse_profile, single

# Lines as cuda_radial.cu and cuda_table_device.cuh print them under TM_PROFILE.
PROFILE = """\
spline tables (device): 28 pairs (21 reused, 7 built)
spline tables (device): 28 pair(s), 1309 intervals, 1794 columns: colmax 3.2 ms, search 41.5 ms, fill 12.0 ms, 64 rows per batch
CUDA radial: quintic, 503316480 coefficient bytes
spline tables: direct fp32 upload 88.1 ms (480 MB)
"""


def test_profile_lines_give_the_choice_bytes_reuse_and_timings():
    p = parse_profile(PROFILE)
    assert (p["radial"], p["bytes"]) == ("quintic", 503316480)
    assert (p["pairs"], p["reused"], p["built"]) == (28, 21, 7)
    assert p["search_ms"] == [41.5] and p["fill_ms"] == [12.0] and p["colmax_ms"] == [3.2]
    assert p["intervals"] == 1309 and p["device_build"]
    assert p["upload"] == [{"kind": "direct fp32 upload", "ms": 88.1, "MB": 480}]


def test_the_last_preparation_wins_and_every_one_is_kept():
    p = parse_profile("CUDA radial: cubic, 100 coefficient bytes\nCUDA radial: exact, 0 coefficient bytes\n")
    assert p["radial"] == "exact" and [t["radial"] for t in p["tables"]] == ["cubic", "exact"]
    assert not p["device_build"] and "pairs" not in p


def test_element_sets_are_nested_and_distinct():
    for n, z in SETS.items():
        assert len(z) == n == len(set(z))
    assert set(SETS[8]) < set(SETS[12]) < set(SETS[30])


def test_every_element_of_the_set_is_in_the_cell():
    at = cell(SETS[30], 1536)
    counts = Counter(at.numbers.tolist())
    assert len(at) == 1536 and set(counts) == set(SETS[30])
    assert max(counts.values()) - min(counts.values()) <= 1  # assigned evenly, then shuffled
    assert (cell(SETS[8], 256).numbers == cell(SETS[8], 256).numbers).all()  # seeded


def _args(**kw):
    return argparse.Namespace(**{"model": "m.tmace", "atoms": 1536, "warmup": 3, "calls": 20, "budget": None,
                                 "add": None, **kw})


def test_select_forces_each_table_with_a_budget_both_fit():
    got = {label: (spec, env) for label, spec, env in cases("select", [8], ["fp32"], _args())}
    assert set(got) == {"fp32 8 auto", "fp32 8 cubic", "fp32 8 quintic", "fp32 8 exact"}
    assert got["fp32 8 auto"][1] == {} and "budget" not in got["fp32 8 auto"][0]  # the default budget
    assert got["fp32 8 cubic"] == ({**got["fp32 8 cubic"][0], "budget": BIG}, {"TM_CUDA_QUINTIC": 0})
    assert got["fp32 8 quintic"][1] == {"TM_CUDA_QUINTIC": 1}
    assert got["fp32 8 exact"][0]["exact"]


def test_grow_and_host_prepare_all_but_the_last_element():
    for study, key in (("grow", "TM_TABLE_INCR"), ("host", "TM_TABLE_DEVICE")):
        for label, spec, env in cases(study, [12], ["fp64"], _args()):
            if "->" in label:
                assert tuple(spec["prepare"]) == SETS[12][:-1] and key in env
            else:
                assert "prepare" not in spec


def test_an_added_element_replaces_the_last_of_the_set():
    got = {label: spec for label, spec, _ in cases("grow", [8], ["fp32"], _args(add=3))}
    assert got["fp32 7->8 incr=1"]["numbers"] == SETS[8][:-1] + (3,)
    assert tuple(got["fp32 7->8 incr=1"]["prepare"]) == SETS[8][:-1]
    assert got["fp32 8 fresh"]["numbers"] == SETS[8][:-1] + (3,)


def test_single_element_crystals_have_the_named_size():
    for name, symbol in (("si216", "Si"), ("al108", "Al"), ("c512", "C")):
        at = single(name)
        assert len(at) == int(name.lstrip("acils")) and set(at.get_chemical_symbols()) == {symbol}
    with pytest.raises(ValueError):
        single("si100")


def test_grid_cases_alternate_the_fixed_grid_in_abba_order():
    got = list(cases("grid", [], ["mixed"], _args(structures=["si64"])))
    assert [label for label, _, _ in got] == ["mixed si64 default", "mixed si64 steps=3", "mixed si64 steps=3",
                                              "mixed si64 default"]
    assert [env for _, _, env in got] == [{}, {"TM_GRID_STEPS": 3}, {"TM_GRID_STEPS": 3}, {}]
    assert all(spec["structure"] == "si64" for _, spec, _ in got)
