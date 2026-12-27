"""Validate rank accounting independently of LAMMPS and the HIP runtime."""
from types import SimpleNamespace

import pytest

from bench import lammps_md as bench


def record(rank):
    return (f"[turbomace lammps profile] hip-fp32 rank {rank} device 0 calls 12 builds 3 owned {3 + rank} "
            "ghosts 10 edges 42 peak_device_buffer_bytes 1700 pinned_bytes 32 mpi_staged_bytes 200 peak_rss_bytes 8888\n")


@pytest.mark.parametrize("text", [record(0), record(0) * 2, record(1) + record(2), record(0) + "partial"])
def test_rank_coverage(text):
    with pytest.raises(ValueError, match="missing or duplicate"):
        bench.hip_rank_profiles(text, 2, "fp32")
    with pytest.raises(ValueError, match="fp64"):
        bench.hip_rank_profiles(text, 2, "fp64")


@pytest.mark.parametrize("variant", ["hip", "kk_hip"])
def test_staged_hip_measurement(tmp_path, monkeypatch, variant):
    plugin = tmp_path / "turbomaceplugin.so"
    plugin.touch()
    args = SimpleNamespace(plugin=None, run=None, model="test.tmace", threads=1, timeout=90,
                           precision="fp32", steps=10, warmup=2)
    prefix = f"TM_LAMMPS_{variant.upper()}"
    kk = variant == "kk_hip"
    monkeypatch.setenv(prefix + "_PLUGIN", str(plugin))
    monkeypatch.setenv(prefix + "_RUN", "mpirun -n {n} lmp" + (" -sf kk -pk kokkos" if kk else ""))
    atoms = 7
    suffix = ["-sf", "kk", "-pk", "kokkos", "gpu/aware", "off"] if kk else []
    actual = kk
    profiles = record(1) + record(0)

    def run(cmd, cwd, env, **kwargs):
        assert cmd == ["mpirun", "-n", "2", "lmp", *suffix, "-in", "in.lmp"]
        assert env["TM_LAMMPS_PROFILE"] == "1" and env["OMP_NUM_THREADS"] == "1"
        assert "precision fp32 device hip" in (cwd / "in.lmp").read_text()
        output = ("1 by 2 by 1 MPI processor grid\n"
                  f"Loop time of 1 on 2 procs for 2 steps with {atoms} atoms\n"
                  f"Loop time of 2 on 2 procs for 10 steps with {atoms} atoms\n")
        output += "TurboMACE: test.tmace (fp32), cutoff 5 A, 3 elements, HIP device 0 on rank 0, "
        output += ("KOKKOS " if actual else "") + "host-staged MPI exchange\n"
        return SimpleNamespace(returncode=0, stdout=output, stderr=profiles)

    monkeypatch.setattr(bench.subprocess, "run", run)
    row = bench.run_case(args, variant, 2, tmp_path, atoms)
    assert row["atom_steps_per_s"] == 35
    assert [p["owned"] for p in row["rank_profiles"]] == [3, 4]
    p = row["rank_profiles"][0]
    assert p["peak_rss_bytes"] == 8888 and p["peak_device_buffer_bytes"] == 1700
    assert p["mpi_staged_bytes"] == 200 and p["pinned_bytes"] == 32
    actual = not kk
    with pytest.raises(ValueError, match="pair style"):
        bench.run_case(args, variant, 2, tmp_path, atoms)
    actual = kk
    for old, new in [("calls 12", "calls 11"), ("calls 12", "calls 13"), ("builds 3", "builds 0"),
                     ("builds 3", "builds 13")]:
        profiles = record(1).replace(old, new) + record(0)
        with pytest.raises(ValueError, match="counts"):
            bench.run_case(args, variant, 2, tmp_path, atoms)
    profiles = record(1) + record(0)
    atoms = 8
    with pytest.raises(ValueError, match="ownership"):
        bench.run_case(args, variant, 2, tmp_path, atoms)


def example(grid=(1, 1, 2), threads=2, warmup=1):
    layout = " by ".join(map(str, grid)) + " MPI processor grid\n"
    nprocs = 2 * (threads or 1)
    cpu = f"99.0% CPU use with 2 MPI tasks x {threads or 'no'} OpenMP threads\n"
    return (layout + f"Loop time of {0.1 * warmup} on {nprocs} procs for {warmup} steps with 5 atoms\n" + cpu
            + f"Loop time of 1.5e-2 on {nprocs} procs for 3 steps with 5 atoms\n" + cpu)


@pytest.mark.parametrize("threads", [None, 1, 2, 4])
@pytest.mark.parametrize("warmup", [0, 1])
def test_observed_layout(threads, warmup):
    result = bench.loop_summary(example(threads=threads, warmup=warmup), 2, warmup, 3, 5)
    assert result["mpi_grid"] == (1, 1, 2)
    assert result["lammps_threads"] == (threads or 1)
    assert result["lammps_procs"] == 2 * (threads or 1)
    assert result["steps"] == 3 and result["atoms"] == 5
    assert result["atom_steps_per_s"] == pytest.approx(1000.)
    assert result["ms_per_step"] == pytest.approx(5.)
    assert result["warmup_loop_s"] == 0.1 * warmup


@pytest.mark.parametrize("old,new,reason", [
    ("1 by 1 by 2", "1 by 1 by 1", "MPI"),
    ("1 by 1 by 2", "1 by 0 by 2", "MPI"),
    ("MPI processor grid", "", "MPI"),
    ("MPI processor grid", "MPI processor grid\n1 by 1 by 2 MPI processor grid", "MPI"),
    ("2 MPI tasks x 2", "1 MPI tasks x 4", "MPI"),
    ("2 MPI tasks x 2", "2 MPI tasks x ?", "MPI"),
    ("2 MPI tasks x 2", "removed", "MPI"),
    ("2 OpenMP threads", "4 OpenMP threads", "threads"),
    ("1 steps", "2 steps", "steps"),
    ("3 steps", "0 steps", "steps"),
    ("1 steps with 5", "1 steps with 6", "atoms"),
    ("3 steps with 5", "3 steps with 6", "atoms"),
    ("4 procs", "2 procs", "procs"),
    ("0.1 on", "0 on", "time"),
    ("0.1 on", "-1 on", "time"),
    ("1.5e-2 on", "0 on", "time"),
    ("1.5e-2 on", "1e999 on", "time"),
    ("1.5e-2 on", "1e-321 on", "rate"),
    ("1.5e-2 on", "nan on", "time"),
    ("1.5e-2 on", "1.2.3 on", "time"),
    ("Loop time of", "Missing", "loop"),
    ("Loop time of", "Loop time of bad\nLoop time of", "loop"),
])
def test_reject_inconsistent_loop(old, new, reason):
    assert old in example()
    with pytest.raises(ValueError, match=reason):
        bench.loop_summary(example().replace(old, new, 1), 2, 1, 3, 5)


def test_thread_count_cannot_substitute_for_rank_count():
    # This run has two LAMMPS procs, but both are on the same MPI rank.
    output = example(grid=(1, 1, 1), threads=1).replace("2 MPI tasks x 1", "1 MPI tasks x 2")
    with pytest.raises(ValueError, match="MPI"):
        bench.loop_summary(output, 2, 1, 3, 5)


@pytest.mark.parametrize("option,value", [
    ("--ranks", "1,0"), ("--ranks", "1,invalid"), ("--ranks", "-1"), ("--steps", "0"),
    ("--cells", "0"), ("--warmup", "-1"), ("--threads", "0"), ("--timeout", "nan"),
    ("--timeout", "inf"), ("--timeout", "-1"),
])
def test_invalid_arguments_before_first_case(option, value, monkeypatch):
    monkeypatch.setattr(bench, "write_data", lambda *a: pytest.fail("started benchmark"))
    with pytest.raises(SystemExit) as exc:
        bench.main(["--model", "model.tmace", option, value])
    assert exc.value.code == 2


@pytest.mark.parametrize("variant,backend", [
    ("cpu", "on the CPU (-march=native engine)"),
    ("metal", "on the Metal GPU (one rank)"),
    ("metal", "on the Metal GPU (2 ranks, host-staged MPI exchange)"),
    ("plain", "CUDA device 1 on rank 0, GPU-aware MPI exchange"),
    ("staged", "CUDA device 0 on rank 0, host-staged MPI exchange"),
    ("kk", "CUDA device 1 on rank 0, KOKKOS GPU-aware MPI exchange"),
    ("kk_staged", "CUDA device 1 on rank 0, KOKKOS host-staged MPI exchange"),
    ("hip", "HIP device 1 on rank 0, host-staged MPI exchange"),
    ("kk_hip", "HIP device 1 on rank 0, KOKKOS host-staged MPI exchange"),
])
def test_logged_pair_style(variant, backend):
    report = f"TurboMACE: /a.tmace (fp32), cutoff 5.5 A, 3 elements, {backend}\n"
    assert bench.check_pair_style(report, variant, "fp32") == backend
    with pytest.raises(ValueError, match="fp64"):
        bench.check_pair_style(report, variant, "fp64")
    with pytest.raises(ValueError, match="pair style"):
        bench.check_pair_style(report * 2, variant, "fp32")
    with pytest.raises(ValueError, match="pair style"):
        bench.check_pair_style(report, "cpu" if variant != "cpu" else "staged", "fp32")


@pytest.mark.parametrize("variant", ["plain", "staged", "kk", "kk_staged"])
def test_cuda_benchmark_rejects_cpu_fallback(tmp_path, monkeypatch, variant):
    from support.lammps_helpers import VARIANTS

    extra = VARIANTS[variant][1]
    assert "device cuda" in extra and bench.VARIANTS[variant][2] == extra
    plugin = tmp_path / "plugin.so"
    plugin.touch()
    dest = tmp_path / "record.json"

    def run(cmd, cwd, **kwargs):
        report = "TurboMACE: test.tmace (fp32), cutoff 5 A, 3 elements, on the CPU\n"
        return SimpleNamespace(returncode=0, stdout=example() + report, stderr="")

    monkeypatch.setattr(bench.subprocess, "run", run)
    with pytest.raises(ValueError, match="pair style"):
        bench.main(["--model", "test.tmace", "--variant", variant, "--ranks", "2", "--cells", "1", "--warmup", "1",
                    "--steps", "3", "--plugin", str(plugin), "--run", "mpirun -np {n} lmp", "--output", str(dest)])
    assert not dest.exists()


@pytest.mark.parametrize("variant", ["plain", "staged", "kk", "kk_staged"])
def test_cuda_exchange_path_must_match(variant):
    prefix = "KOKKOS " if variant.startswith("kk") else ""
    wrong = "GPU-aware" if "staged" in variant else "host-staged"
    report = f"TurboMACE: m (fp64), cutoff 6 A, 89 elements, CUDA device 0 on rank 0, {prefix}{wrong} MPI exchange"
    with pytest.raises(ValueError, match="pair style"):
        bench.check_pair_style(report, variant, "fp64")
    with pytest.raises(ValueError, match="pair style"):
        bench.check_pair_style(report.replace(prefix + wrong + " MPI", "KOKKOS gpu/aware"), variant, "fp64")


@pytest.mark.parametrize("n", [1, 2])
def test_reference_launches_check_all_grids(tmp_path, monkeypatch, n):
    from support import lammps_helpers as lmp

    line = "1 by 2 by 1 MPI processor grid\n"
    run = SimpleNamespace(returncode=0, stdout=example() + line, stderr="")
    monkeypatch.setattr(lmp.subprocess, "run", lambda *args, **kw: run)
    if n == 2:
        assert lmp.run_lammps(tmp_path, n, "run 0", "lmp") == run.stdout
        run.stdout += "1 by 1 by 1 MPI processor grid\n"
    with pytest.raises(ValueError, match="MPI processor grid"):
        lmp.run_lammps(tmp_path, n, "run 0", "lmp")
