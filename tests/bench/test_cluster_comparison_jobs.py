"""Run the actual A100 comparison jobs with lightweight stand-ins for the batch-system tools."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from bench.repeat_stats import summarize


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "cluster"


@pytest.fixture
def cluster(tmp_path):
    helpers = tmp_path / "scripts" / "cluster"
    helpers.mkdir(parents=True)
    for name in ("comparison_repeats.sh", "fetch_model.sh"):
        (helpers / name).symlink_to(SCRIPTS / name)
    build = tmp_path / "build_tools" / "build.sh"
    build.parent.mkdir()
    build.write_text("echo build >> setup.log\n")

    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    for command in ("module", "nvidia-smi", "git"):
        exe = env_bin / command
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    python = env_bin / "python"
    python.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if "-c" in args:
    stage = "fetch"
elif "-m" in args:
    stage = args[args.index("-m") + 1]
else:
    stage = "diagnose"
with Path("calls.jsonl").open("a") as log:
    print(json.dumps(dict(stage=stage, args=args, pid=os.getpid())), file=log)
if os.environ.get("FAIL_STAGE") == stage:
    sys.exit(17)
if stage == "fetch":
    Path(args[-1]).write_text("model")
if "--output" in args:
    output = Path(args[args.index("--output") + 1])
    output.write_text(json.dumps({"args": {"precision": args[args.index("--precision") + 1],
                                           "command": args[:-2], "output": str(output)},
                                  "environment": {"gpu": "stub"}, "rows": [{"tool": "turbomace", "wall_s": 1.}]}))
''')
    python.chmod(0o755)
    env = {**os.environ, "PATH": f"{env_bin}:{os.environ['PATH']}", "TM_ENV": str(env_bin.parent),
           "EBROOTOPENBLAS": str(tmp_path), "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "123"}
    for key in ("TM_MODEL_DIR", "TM_QUAL_CHECKPOINT", "TM_BENCH_MODEL", "MD_STAGES", "STAGES", "TM_BENCH_REPEATS"):
        env.pop(key, None)
    # Lmod defines `module` as a shell function, exported (BASH_FUNC_module%%) and again from BASH_ENV in every
    # non-interactive bash; bash prefers it to the stub on PATH, and the real one has no `bluebear` module.
    for key in [k for k in env if k.startswith("BASH_FUNC_") or k == "BASH_ENV"]:
        env.pop(key)

    def run(script, **overrides):
        return subprocess.run(["bash", str(SCRIPTS / script)], cwd=tmp_path, env={**env, **overrides},
                              capture_output=True, text=True)
    return run


def calls(tmp_path):
    return [json.loads(s) for s in (tmp_path / "calls.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("script,workloads", [("relax_gpu.slurm", 2), ("relax_sweep.slurm", 7),
                                               ("md_gpu.slurm", 5)])
def test_repeats_start_fresh_drivers_after_one_setup(cluster, tmp_path, script, workloads):
    result = cluster(script, TM_BENCH_REPEATS="2")
    assert result.returncode == 0, result.stderr
    invocations = calls(tmp_path)
    stages = [call["stage"] for call in invocations]
    assert stages.count("fetch") == 2 and stages.count("pytest") == 1
    if script == "relax_gpu.slurm":
        assert "diagnose" not in stages and (tmp_path / "setup.log").read_text() == "build\n"
    results = tmp_path / "bench" / "results"
    directories = sorted(results.iterdir())
    assert len(directories) == workloads
    for directory in directories:
        assert directory.name.endswith("-123")
        first, second = sorted(directory.iterdir())
        assert [f.name for f in (first, second)] == [f"{directory.name}-r{n}.json" for n in (1, 2)]
        pair = [c for c in invocations if Path(c["args"][-1]).name in (first.name, second.name)]
        assert len(pair) == 2 and pair[0]["pid"] != pair[1]["pid"]
        files = [first.name, second.name]
        entry = dict(kind=pair[0]["stage"], hardware="gpu", commit="test")
        manifest = dict(hardware={"gpu": "stub"}, model="test model", files=dict.fromkeys(files, entry))
        (directory / "manifest.json").write_text(json.dumps(manifest))
        stats = summarize(directory, files)
        assert stats["rows"][0]["complete"] == 2 and stats["rows"][0]["median"] == 1.


@pytest.mark.parametrize("stage", ["pytest", "bench.compare_md", "fetch"])
def test_stage_failure_stops_the_job(cluster, tmp_path, stage):
    result = cluster("md_gpu.slurm", TM_BENCH_REPEATS="2", FAIL_STAGE=stage)
    assert result.returncode == 17, result.stderr
    stages = [call["stage"] for call in calls(tmp_path)]
    assert stages[-1] == stage and stages.count(stage) == 1
    assert not list(tmp_path.glob("bench/results/**/*.json"))


def test_single_run_keeps_filename_and_existing_repeats_survive_retry(cluster, tmp_path):
    env = {"MD_STAGES": "variants", "TM_QUAL_CHECKPOINT": "supplied test.model",
           "TM_BENCH_MODEL": "supplied bench.model"}
    result = cluster("md_gpu.slurm", **env)
    assert result.returncode == 0, result.stderr
    assert [c["stage"] for c in calls(tmp_path)] == ["bench.sweep_md"]
    output = tmp_path / "bench" / "results"
    assert (output / "md-sweep-variants-fp32-123.json").is_file()

    env["TM_BENCH_REPEATS"] = "2"
    result = cluster("md_gpu.slurm", **env)
    assert result.returncode == 0, result.stderr
    before = {path: path.read_bytes() for path in output.rglob("*.json")}
    result = cluster("md_gpu.slurm", **env)
    assert result.returncode != 0 and {path: path.read_bytes() for path in output.rglob("*.json")} == before
    assert len(calls(tmp_path)) == 3


def test_invalid_repeat_count_fails_before_setup(cluster, tmp_path):
    result = cluster("relax_gpu.slurm", TM_BENCH_REPEATS="-1")
    assert result.returncode != 0 and "TM_BENCH_REPEATS" in result.stderr
    assert not (tmp_path / "calls.jsonl").exists() and not (tmp_path / "setup.log").exists()
