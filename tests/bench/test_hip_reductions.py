"""Submission evidence for both eager and replayed HIP reductions, without a GPU."""
import pytest

from bench import hip, hip_reductions as hr
from build_tools.hip_reduction_adapter import KEYS


def counters(launches, replay=False):
    before = {"hip_reduction/" + key: 10 for key in KEYS}
    after = {**before, "tile_rows_active": 0}
    if replay:
        for name in KEYS:
            before["hip_graph_reduction/" + name] = after["hip_graph_reduction/" + name] = launches.get(name, 0)
    else:
        for name, n in launches.items():
            after["hip_reduction/" + name] += 6 * n
    return before, after


@pytest.mark.parametrize("mode,atoms,systems,launches", [
    ("energy-fused", 1, 1, dict(energy_fwd=1, energy_bwd=1)),
    ("energy-split", 8, 1, dict(energy_axpy=2, energy_axpy_ow=3, energy_final=1, energy_add=1)),
    ("fold-off", 8, 1, dict(sys_energy=1, seed=1, zero_multi=2)),
    ("fold-on", 8, 2, dict(zero_multi=1)),
    ("tail-auto", 1280, 1, dict(dvec_vir_forces=1)),
    ("tail-auto", 1281, 1, dict(dvec_vir=1, forces_warp=1)),
    ("tail-auto", 1280, 2, dict(dvec=1, forces_virial=1)),
    ("tail-auto", 1281, 2, dict(dvec=1, forces=1, virial_part=1)),
    ("tail-small", 2048, 1, dict(dvec=1, forces_virial=1)),
    ("tail-separate", 8, 2, dict(dvec=1, forces=1, virial_part=1)),
    ("tail-warp", 8, 1, dict(dvec_vir=1, forces_warp=1)),
    ("tail-fused", 8, 1, dict(dvec_vir_forces=1)),
    ("zbl-auto", 4096, 2, dict(zbl_block=2)),
    ("zbl-auto", 4097, 1, dict(zbl_warp=2)),
    ("zbl-auto", 4097, 2, dict(density_zbl_fwd=1, density_zbl_bwd=1)),
    ("zbl-block", 8192, 1, dict(zbl_block=2, density_pair=2)),
    ("zbl-warp", 1, 1, dict(zbl_warp=2)),
    ("zbl-forward", 64, 1, dict(density_zbl_fwd=1, zbl_warp=1, density_pair=1)),
    ("zbl-pair", 64, 2, dict(density_zbl_fwd=1, density_zbl_bwd=1)),
])
@pytest.mark.parametrize("replay", [None, "direct"])
def test_reduction_schedules(mode, atoms, systems, launches, replay):
    before, after = counters(launches, replay)
    env = hr.switches(mode, replay)
    if replay:
        env["TM_BENCH_HIP_REPLAY"] = replay
    case = dict(device="hip:0", batch=systems, scope="resident", cache=True, outputs="efs")
    assert hr.check(case, env) == mode
    stats = hr.timed(mode, before, after, 6, replay, atoms, systems)
    assert stats["kernels_per_call"] == launches
    assert stats["selected_launches_per_call"] == sum(launches.values())
    with pytest.raises(ValueError, match="benchmark case"):
        hr.check(case, {**env, next(iter(hr.MODES[mode])): "bad"})
    with pytest.raises(ValueError, match="expected HIP"):
        hr.timed(mode, *counters({}, replay), 6, replay, atoms, systems)


def test_reduction_counter_integrity():
    before, after = counters({"forces_warp": 1, "dvec_vir": 1})
    for key, end in (("tile_rows_active", 8), ("hip_reduction/forces", 11),
                     ("hip_reduction/forces", 9), ("hip_reduction/forces", 10.0),
                     ("hip_reduction/dvec", 16)):
        with pytest.raises(ValueError):
            hr.timed("tail-warp", before, {**after, key: end}, 6, None, 8, 1)
    with pytest.raises(ValueError, match="missing HIP reduction"):
        hr.timed("tail-warp", {}, {"tile_rows_active": 0}, 6, None, 8, 1)
    before, after = counters({"dvec_vir_forces": 1}, replay=True)
    for key in ("hip_graph_reduction/dvec_vir_forces", "hip_reduction/forces"):
        with pytest.raises(ValueError, match="changed HIP"):
            hr.timed("tail-fused", before, {**after, key: 12}, 6, "staged", 8, 1)


@pytest.mark.parametrize("bad", [["--device", "cuda", "--scopes", "resident"], ["--no-cache"],
                                 ["--batch", "2"], ["--scopes", "ase"], ["--sender-chunk-rows", "3"],
                                 ["--linear-rows", "1"], ["--conv", "generic"]])
def test_reject_other_workloads(bad):
    with pytest.raises(SystemExit):
        hip.main(["--reductions", "tail-fused", "--list", *bad])


def test_reduction_options_reach_fresh_worker(monkeypatch):
    workers = []
    monkeypatch.setattr(hip.suite, "run_suite", lambda config, path, timeout, **kw:
                        kw["case_runner"](config["cases"][0], {}, timeout))
    monkeypatch.setattr(hip.suite, "run_worker", lambda case, env, timeout: workers.append((case, env)))
    hip.main(["--reductions", "zbl-pair", "--variants", "density_zbl", "--structure", "triclinic",
              "--scopes", "resident", "--replay", "direct", "--output", "unused"])
    (case, env), = workers
    assert case["structure"]["kind"] == "triclinic" and case["model"]["variant"] == "density_zbl"
    assert env["TM_BENCH_HIP_REPLAY"] == "direct" and env["TM_ZBL_BLOCK"] == "0"
    assert hr.check(case, env) == "zbl-pair"
