"""``turbomace bench <name>``: the registry covers every benchmark module and dispatches to the checkout's bench/."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from turbomace_doctor import benchmarks
from turbomace_doctor.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _module(path):
    rel = path.relative_to(ROOT).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def test_every_bench_module_is_a_benchmark_or_shared_code():
    found = {_module(p) for p in (ROOT / "bench").rglob("*.py") if "baselines" not in p.parts}
    registered = set(benchmarks.modules())
    assert not registered - found, f"registered but missing: {sorted(registered - found)}"
    unclassified = found - registered - benchmarks.LIBRARIES
    assert not unclassified, f"add these to the registry or to LIBRARIES: {sorted(unclassified)}"
    assert not registered & benchmarks.LIBRARIES


@pytest.mark.parametrize("name", [
    "hip-neighbors",
    "hip-simulation",
    "hip-halo",
    "hip-domains",
    "hip-radial",
    "hip-regen",
    "hip-tiles",
    "hip-dispersion",
    "collective-variables", "cuda-history", "cuda-simulation", "cuda-workloads", "cuda-sender",
    "bond-md", "domain-staggered", "skin-stretch", "skin-stretch-driver", "umbrella-md", "liquid-mts", "fast-model-md", "materials-transfer",
])
def test_simulation_and_committee_commands_dispatch_to_drivers(name):
    assert benchmarks.resolve(name, ["--help"], ROOT) == ("bench." + name.replace("-", "_"), ["--help"])


def test_listing_imports_nothing_heavy():
    code = ("import sys\nfrom turbomace_doctor.cli import main\nassert main(['bench', '--list']) == 0\n"
            "heavy = [m for m in ('turbomace', 'bench', 'torch', 'numpy') if m in sys.modules]\n"
            "assert not heavy, heavy\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    for name in benchmarks.BENCHMARKS:
        assert f"  {name} " in r.stdout


def test_unknown_names_and_the_old_engine_form_fail_with_a_hint(capsys):
    assert main(["bench", "no-such-benchmark"]) == 2
    assert "--list" in capsys.readouterr().err
    assert main(["bench", "model.tmace"]) == 2
    assert "turbomace bench engine MODEL.tmace" in capsys.readouterr().err


def test_selectors_and_shortcuts_resolve_to_the_right_driver():
    resolve = benchmarks.resolve
    args = ["a.tmace", "b.tmace"]
    assert resolve("split-radial", args, ROOT) == ("bench.split_radial", args)
    assert resolve("md", ["--model", "m", "--sweep"], ROOT) == ("bench.sweep_md", ["--model", "m"])
    assert resolve("md", ["--model", "m"], ROOT) == ("bench.compare_md", ["--model", "m"])
    assert resolve("pimd", ["--schedule", "--device", "cuda"], ROOT) == ("bench.pimd_schedule", ["--device", "cuda"])
    assert resolve("pimd", ["--products", "--device", "cpu"], ROOT) == ("bench.pimd_products", ["--device", "cpu"])
    assert resolve("pimd", ["--dispersion"], ROOT)[0] == "bench.pimd_dispersion"
    water = ["--piglet-xml", "fit.xml", "--output", "study.json"]
    assert resolve("pimd-water", water, ROOT) == ("bench.pimd_water", water)
    assert resolve("domain", ["--scaling", "x.jsonl"], ROOT) == ("bench.domain.scaling", ["x.jsonl"])
    assert resolve("domain", ["--check", "x.jsonl"], ROOT) == ("bench.domain.check_energies", ["x.jsonl"])
    module, args = resolve("suite", ["run", "--config", "cpu", "--output", "o.json"], ROOT)
    assert module == "bench.suite" and args[2] == str(ROOT / "bench" / "configs" / "cpu.json")
    assert resolve("suite", ["hip", "--list"], ROOT) == ("bench.hip", ["--list"])
    module, args = resolve("smoke", [], ROOT)
    assert args[:3] == ["run", "--config", str(ROOT / "bench" / "configs" / "smoke.json")] and "--output" in args
    assert resolve("smoke", ["--output", "s.json"], ROOT)[1][-2:] == ["--output", "s.json"]


def test_checkout_comes_from_the_environment_or_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("TURBOMACE_BENCH_ROOT", str(ROOT))
    assert benchmarks.find_checkout() == ROOT.resolve()
    monkeypatch.delenv("TURBOMACE_BENCH_ROOT")
    monkeypatch.setattr(benchmarks, "find_spec", lambda name: None)
    monkeypatch.chdir(tmp_path)
    assert benchmarks.find_checkout() is None
    assert benchmarks.run("report", ["--help"]) == 2
    monkeypatch.chdir(ROOT)
    assert benchmarks.find_checkout() == ROOT.resolve()


def test_arguments_after_the_name_reach_the_driver():
    env = {**os.environ, "TURBOMACE_BENCH_ROOT": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "turbomace_doctor", "bench", "report", "--help"], capture_output=True,
                       text=True, cwd=ROOT, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "--cpu-set" in r.stdout and "bench.report" in r.stderr
    r = subprocess.run([sys.executable, "-m", "turbomace_doctor", "bench", "suite", "list", "--config", "smoke"],
                       capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("code", [0, 3])
def test_exit_status_of_the_driver_is_the_command_status(code, tmp_path, monkeypatch):
    package = tmp_path / "bench"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "suite.py").write_text("")
    (package / "probe_exit.py").write_text(f"import sys\nsys.exit({code})\n")
    (tmp_path / "python" / "turbomace").mkdir(parents=True)
    monkeypatch.setenv("TURBOMACE_BENCH_ROOT", str(tmp_path))
    monkeypatch.setitem(benchmarks.BENCHMARKS, "probe-exit", benchmarks.Benchmark("bench.probe_exit", benchmarks.TOOL, "test"))
    for name in [m for m in sys.modules if m == "bench" or m.startswith("bench.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    try:
        assert benchmarks.run("probe-exit", []) == code
    finally:
        # If bench was absent on entry, monkeypatch has no deletion to undo.
        # find_spec imports the temporary package even when the driver exits.
        sys.modules.pop("bench", None)
