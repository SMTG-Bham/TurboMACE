"""Shared bench helpers (#F32/F33): one peak-RSS rule, one OOM rule and one perovskite/MgO builder."""

import types

import pytest

from bench import suite


@pytest.mark.parametrize("platform,maxrss,expected", [("linux", 1536, 1536 * 1024), ("darwin", 1536, 1536)])
def test_peak_rss_is_bytes_on_linux_and_macos(monkeypatch, platform, maxrss, expected):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(suite.sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=maxrss))
    assert suite._peak_rss_bytes() == expected and type(suite._peak_rss_bytes()) is int


def test_dispersion_rss_keeps_its_mib_unit(monkeypatch):
    from bench import dispersion_cpu

    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: 3 * 2**20)
    assert dispersion_cpu._maxrss_mb() == 3.0
    monkeypatch.setattr(dispersion_cpu, "_peak_rss_bytes", lambda: None)
    assert dispersion_cpu._maxrss_mb() != dispersion_cpu._maxrss_mb()  # NaN without the resource module
