"""Shared fixtures and the results table for the qualification set.

Every check calls ``qual.check(item, case, achieved, tol)``, which records the achieved error next
to its criterion and asserts it. At the end of the session the table is written to
``build/qualification/results.md`` and ``results.json``, so a shrinking margin is visible even
while the tests still pass.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support.helpers import make_model, sample_structures  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402

_ROWS = []
OUT = Path(os.environ.get("TM_QUAL_DIR", Path(__file__).resolve().parents[2] / "build" / "qualification"))


class Qual:
    def check(self, item, case, achieved, tol, unit=""):
        achieved = float(achieved)
        ok = bool(achieved <= tol)
        _ROWS.append({"item": item, "case": case, "criterion": float(tol), "achieved": achieved,
                      "unit": unit, "pass": ok})
        assert ok, f"{item} {case}: {achieved:.3e} {unit} exceeds {tol:.3e}"

    def note(self, item, case, value, unit=""):
        _ROWS.append({"item": item, "case": case, "criterion": None, "achieved": float(value),
                      "unit": unit, "pass": True})


@pytest.fixture(scope="session")
def qual():
    return Qual()


@pytest.fixture(scope="session")
def program():
    return export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))


@pytest.fixture(scope="session")
def exact(program):
    return load(program, radial="exact")


@pytest.fixture(scope="session")
def spline(program):
    return load(program, radial="spline", spline_tol=1e-10)


@pytest.fixture(scope="session")
def metal(program):
    """The same model on the Apple GPU in float32; skips without a Metal device."""
    from support.devices import metal_available

    if not metal_available():
        pytest.skip("needs a Metal device")
    return load(program, device="metal", precision="fp32")


@pytest.fixture(scope="session")
def bulk_atoms():
    """Periodic, rattled, triclinic-ish cell with a few atoms; fixed seed."""
    return sample_structures(seed=5)[0]


def pytest_sessionfinish(session, exitstatus):
    if not _ROWS:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(_ROWS, indent=1))
    lines = ["| item | case | criterion | achieved | margin | unit |", "|---|---|---:|---:|---:|---|"]
    for r in _ROWS:
        crit = "-" if r["criterion"] is None else f"{r['criterion']:.2e}"
        margin = "-" if not r["criterion"] else f"{r['criterion'] / max(r['achieved'], 1e-16):.1f}x"
        # Absolute values such as |drift| must stay inside the case column.
        item, case, unit = (str(r[key]).replace("|", "&#124;") for key in ("item", "case", "unit"))
        lines.append(f"| {item} | {case} | {crit} | {r['achieved']:.2e} | {margin} | {unit} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
