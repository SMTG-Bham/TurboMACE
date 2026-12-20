"""Exercise ASE calibration on CPU CI with a simulated CUDA schedule and clock."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from turbomace import _cuda_tune as tune
from turbomace import ase
from turbomace.ase import TurboMACECalculator


@pytest.fixture
def calibration(monkeypatch, tmp_path):
    atoms = Atoms("Si2", positions=[[0, 0, 0], [2, 0, 0]])
    pair = tune._MODES.index("pair")

    class Engine:
        mixed = tf32 = auto_tile = False
        tile_rows = conv_ghbuf = 0
        edges = 20
        mode = 0
        elapsed = 0
        energy = 1.
        reject_pair = False
        no_edges = False
        fail_pair = False

        def _set_forward_schedule(self, mode, retain=False):
            self.mode = mode
            self.retained = retain

        def _forward_schedule_info(self):
            return dict(atoms=len(atoms), edges=self.edges, applied=self.mode)

    engine = Engine()
    model = SimpleNamespace(is_cuda=True, precision="fp32", radial="spline", dispersion=None,
                            takes_system_inputs=False, engine=engine, spline_tol=1e-7,
                            spline_mem_budget=128, program=SimpleNamespace(meta={}, ops=[], tensors={}))
    calculator = SimpleNamespace(model=model, neighbors=SimpleNamespace(_auto=True, backend="auto", _ref=None))

    class Probe:
        def __init__(self, model, skin, neighbor_backend):
            self.neighbors = SimpleNamespace(_auto=skin == "auto", skin=.5, backend=neighbor_backend, _ref=None)

        def calculate(self, sample, properties):
            assert sample is not atoms and sample == atoms
            ref = self.neighbors._ref
            if ref is None:
                self.neighbors._ref = dict(inner=0, inner_delay=15)
            elif ref["inner"] == 15:
                ref["inner"] = {}
            inner = isinstance(self.neighbors._ref["inner"], dict)
            engine.edges = 0 if engine.no_edges else (10 if inner else 20)
            if engine.fail_pair and engine.mode == pair:
                raise RuntimeError("probe failed")
            # Pair wins only on the original list. Make other schedules
            # lose by a wide margin without depending on the real clock.
            fast = engine.mode == (0 if inner else pair)
            engine.elapsed += 1_000_000 if fast else 2_000_000
            error = float(engine.reject_pair and engine.mode == pair)
            self.results = dict(energy=engine.energy + error, forces=np.zeros((2, 3)), stress=np.zeros(6))

    monkeypatch.setattr(ase, "TurboMACECalculator", Probe)
    monkeypatch.setattr(tune.time, "perf_counter_ns", lambda: engine.elapsed)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def run(refresh=False):
        report = TurboMACECalculator.autotune(calculator, atoms, refresh=refresh)
        assert calculator.neighbors._ref is None
        return report

    return run, engine, atoms


def test_two_lists_and_stale_choice(calibration, tmp_path):
    run, engine, _ = calibration
    report = run()
    assert not report["cached"] and report["schedule"] == "pair"
    assert report["inner"]["schedule"] == "auto"
    assert report["inner"]["first_call"] == 16
    assert engine.retained and engine.mode == tune._MODES.index("pair")
    assert len(list((tmp_path / "turbomace" / "forward").glob("*.json"))) == 2

    hit = run()
    assert hit["cached"] and hit["inner"]["cached"]
    assert not hit["timings_ms"] and not hit["inner"]["timings_ms"]
    engine.reject_pair = True
    changed = run()
    assert not changed["cached"] and changed["inner"]["cached"]
    assert changed["schedule"] == "auto" and engine.mode == 0
    assert "pair" not in changed["timings_ms"]
    assert run()["cached"]
    engine.reject_pair = False
    assert run(refresh=True)["schedule"] == "pair"


def test_calibration_resets_on_error(calibration):
    run, engine, atoms = calibration
    engine.fail_pair = True
    with pytest.raises(RuntimeError, match="probe failed"):
        run()
    assert engine.mode == 0 and not engine.retained
    engine.fail_pair = False
    engine.energy = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        run()
    assert engine.mode == 0 and not engine.retained
    del atoms[:]
    with pytest.raises(ValueError, match="nonempty"):
        run()


def test_calibration_without_edges(calibration, tmp_path):
    run, engine, _ = calibration
    engine.no_edges = True
    report = run()
    assert report["schedule"] == "auto" and not report["timings_ms"]
    assert report["inner"]["schedule"] == "auto" and not report["inner"]["timings_ms"]
    assert not list(tmp_path.rglob("*.json"))
