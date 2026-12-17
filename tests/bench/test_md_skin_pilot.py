"""Verify pilot selection and its inclusive cost without CUDA."""

import json
import sys
from types import SimpleNamespace

import pytest

from bench import md_skin_pilot as pilot


def test_noisy_pilot_keeps_default():
    assert pilot.choose({"auto": 1., .25: .98, .5: .97, 1.: 1.2}) == "auto"
    assert pilot.choose({"auto": 1., .5: .91, .25: .95}) == .5


def test_pilot_cannot_see_long_runs(monkeypatch, capsys):
    clock = 0.

    def timed(model, atoms, temp, dt, ensemble, seed, steps, skin):
        nonlocal clock
        # The faster pilot is the slower long run.
        seconds = (1. if skin == .5 else 2.) if steps == 128 else (4. if skin == .5 else 3.)
        clock += seconds
        return {"seconds": seconds}, SimpleNamespace(atoms=atoms)

    monkeypatch.setattr(sys, "argv", ["pilot", "example.tmace", "--case", "si512", "--repeats", "1"])
    monkeypatch.setattr(pilot, "_measure", timed)
    monkeypatch.setattr(pilot, "_accuracy", lambda *a: [0., 0., 0.])
    monkeypatch.setattr(pilot, "load", lambda *a, **kw: None)
    monkeypatch.setattr(pilot, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(pilot.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(pilot.torch.cuda, "get_device_name", lambda: "mock")
    pilot.main()
    rows = json.loads(capsys.readouterr().out)["records"]
    assert rows["policy"]["choice"] == .5
    assert rows["policy"]["inclusive"] == 11.
    assert rows["policy"]["atom_steps_s"] == 512 * 2048 / 11.
    assert rows["auto"]["inclusive"] == 3.


@pytest.mark.parametrize("values", [["1", "1"], ["nan"], ["0"]])
def test_invalid_pilot_widths(monkeypatch, values):
    monkeypatch.setattr(sys, "argv", ["pilot", "unused", "--case", "water", "--widths", *values])
    with pytest.raises(SystemExit) as exc:
        pilot.main()
    assert exc.value.code == 2
