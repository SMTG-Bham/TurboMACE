"""Small deterministic checks for the separate PLUMED timing and trace passes."""

import sqlite3
from types import SimpleNamespace

import pytest


def test_trace_merges_overlapping_kernels(tmp_path):
    from bench.plumed_trace import analyse

    path = tmp_path / "trace.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, 8000), (3000, 9000), (11000, 12000);
            CREATE TABLE NVTX_EVENTS (text TEXT, start INT, end INT);
            INSERT INTO NVTX_EVENTS VALUES ('PLUMED calculate', 2000, 12000), ('PLUMED wait', 8500, 10000);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (copyKind INT, bytes INT);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1, 50), (2, 100), (1, 128), (8, 42);
        """)
    result = analyse(path)
    assert result == dict(steps=1, calculate_us=10, wait_us=1.5, kernel_intersection_us=8,
                          fraction_overlapped=.8, h2d_bytes=178, d2h_bytes=100)


def test_fixed_histories(tmp_path):
    from bench.plumed import histories
    from turbomace._plumed import plumed_kernel

    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("needs PLUMED_KERNEL")
    rows = histories(tmp_path, SimpleNamespace(history=[5, 12], steps=4, repeat=2))
    assert [(r["hills"], r["bins"]) for r in rows] == [(n, b) for n in [5, 12] for b in [0, 120, 240]]
    for r in rows:
        assert r["restart_ms"] > 0 and r["evaluation_us"] > 0
        assert 0 <= r["edge_error_ev_a"] <= r["max_error_ev_a"] < .01
        assert (r["max_error_ev"] == 0) == (r["bins"] == 0)
