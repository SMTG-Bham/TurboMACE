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

    def run(cmd, cwd, env, **kwargs):
        assert cmd == ["mpirun", "-n", "2", "lmp", *suffix, "-in", "in.lmp"]
        assert env["TM_LAMMPS_PROFILE"] == "1" and env["OMP_NUM_THREADS"] == "1"
        assert "precision fp32 device hip" in (cwd / "in.lmp").read_text()
        output = ("Loop time of 1 on 2 procs for 2 steps with 7 atoms\n"
                  f"Loop time of 2 on 2 procs for 10 steps with {atoms} atoms\n")
        if actual:
            output += "KOKKOS host-staged MPI exchange\n"
        return SimpleNamespace(returncode=0, stdout=output, stderr=record(1) + record(0))

    monkeypatch.setattr(bench.subprocess, "run", run)
    row = bench.run_case(args, variant, 2, tmp_path)
    assert row["atom_steps_per_s"] == 35
    assert [p["owned"] for p in row["rank_profiles"]] == [3, 4]
    p = row["rank_profiles"][0]
    assert p["peak_rss_bytes"] == 8888 and p["peak_device_buffer_bytes"] == 1700
    assert p["mpi_staged_bytes"] == 200 and p["pinned_bytes"] == 32
    actual = not kk
    with pytest.raises(ValueError, match="pair style"):
        bench.run_case(args, variant, 2, tmp_path)
    actual = kk
    atoms = 8
    with pytest.raises(ValueError, match="ownership"):
        bench.run_case(args, variant, 2, tmp_path)
