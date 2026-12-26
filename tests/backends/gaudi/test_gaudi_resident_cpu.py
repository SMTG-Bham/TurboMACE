"""Host-side parts of the Gaudi2 resident integrators (#168). No runtime or device required."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms, units

from turbomace.gaudi import GaudiModel, md_device
from turbomace.md import integrators


@pytest.mark.parametrize("counts", [[4], [2, 4, 1]])
@pytest.mark.parametrize("fix_com", [False, True])
def test_batched_thermostats_match_md_counters(counts, fix_com):
    system = np.repeat(np.arange(len(counts)), counts)
    n = len(system)
    s = torch.from_numpy(system)
    keys = torch.cat([integrators.atom_keys(i, torch.arange(m)) for i, m in enumerate(counts)])
    flat_index = torch.cat([torch.arange(m) for m in counts])
    n_atoms = torch.tensor(counts)
    dof = 3 * n_atoms - 3 * fix_com
    seed, temperature = 7, 600.
    kt = torch.full((len(counts),), units.kB * temperature, dtype=torch.float64)
    c = torch.full_like(kt, .93)
    masses = np.linspace(1., 12., n)
    k = torch.linspace(.03, .3, len(counts), dtype=kt.dtype)
    noise = md_device._Noise(n, masses, temperature, seed, fix_com, "bussi", system)
    noise.c = noise.c1 = float(c[0])
    try:
        for step in (1, 31, 32, 63, 64, 1_000_003):
            chi, r1 = integrators.bussi_hash_terms(keys, flat_index, n_atoms[s], dof[s], step, seed,
                                                   torch.arange(len(counts)))
            total = torch.zeros_like(k).index_add_(0, s, chi)
            ref = integrators.bussi_alpha(k, dof, kt, c, total, r1)
            np.testing.assert_allclose(noise.bussi_alphas(k.numpy(), step), ref, rtol=2.e-13)
            draw = integrators.hashed_normals(keys, step, integrators.langevin_stream(seed)).numpy()
            eta = np.sqrt((1 - noise.c1**2) * kt[0].item() / masses)[:, None] * draw
            if fix_com:
                for i in range(len(counts)):
                    mask = system == i
                    eta[mask] -= np.average(eta[mask], weights=masses[mask], axis=0)
            np.testing.assert_allclose(noise.langevin(step), eta, rtol=0, atol=1.e-13)
    finally:
        noise.close()


def test_empty_batch_member_is_rejected_before_any_upload():
    model = SimpleNamespace(dispersion=None, node_inputs=None, host_ops=None, edge_sums=None,
                            species_of=np.asarray)
    with pytest.raises(ValueError, match="empty structure"):
        md_device._Resident(model, [Atoms("H"), Atoms()], .5, "md_nvt")


def _resident():
    model = SimpleNamespace(dispersion=None, node_inputs=None, host_ops=None, edge_sums=None,
                            species_of=np.asarray, rt=None, r_max=2., resident_fast_replay=False,
                            buf=SimpleNamespace(get=lambda *a: 0), resident_async_rebuild=True)
    obj = md_device._Resident(model, Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]]), .5, "test")
    obj.host_geometry = True
    obj.perm, obj.x0 = np.array([1, 0]), np.zeros((2, 3))
    obj.rebuilds = 1
    return obj


@pytest.mark.parametrize("during_swap", [False, True])
def test_pending_rebuild_failure_is_reported_once_and_closes_worker(during_swap):
    obj = _resident()

    def fail(pos, pure):
        raise ValueError("bad geometry")

    obj.prepare = fail
    obj.start(obj.x0)
    pool = obj._pool
    with pytest.raises(ValueError, match="bad geometry"):
        if during_swap:
            obj.step_list(np.ones((2, 3)), .5)
        else:
            obj.close()
    obj.close()
    assert obj._pool is obj.pending is None
    with pytest.raises(RuntimeError):
        pool.submit(lambda: 1)


def test_close_waits_for_thermostat_and_releases_prefetched_blocks():
    noise = md_device._Noise(7, np.ones(7), 300., 7, False, "langevin")
    noise.c1 = .99
    try:
        expected = noise.langevin(32)
        assert len(noise._blk) == 2
    finally:
        noise.close()
    assert not noise._blk and noise._pool is None
    try:
        np.testing.assert_array_equal(noise.langevin(32), expected)
    finally:
        noise.close()


class _Runtime:
    """Execute the actual generated integrator kernels with the test suite's CPU intrinsics."""

    def __init__(self, directory):
        from support.tpc_kernels import Kernels

        sources = dict(kick=md_device.generate_kick(False)[0], drift=md_device.generate_kick(True)[0],
                       langevin=md_device.generate_kick_langevin()[0], scale=md_device.generate_kick_scaled()[0],
                       batch=md_device.generate_kick_scaled(True)[0])
        self.names = {source: name for name, source in sources.items()}
        self.compiled = Kernels(directory, sources)
        self.launches = self.downloads = 0

    def kernel(self, source):
        return self.names[source]

    def node(self, kernel, space, scalars, types, count):
        return kernel, space[0], scalars, types

    def launch(self, node, buffers):
        kernel, space, scalars, types = node
        tensors, params = self.compiled.signatures[kernel]
        assert len(tensors) == len(buffers) == len(types) and len(params) == len(scalars)
        args = {k: a.reshape(shape[::-1]) for k, a, (shape, _) in zip(tensors, buffers, types)}
        self.compiled.run(kernel, space, **args, **dict(zip(params, scalars)))
        self.launches += 1

    def h2d(self, src, dst):
        dst[:] = src.ravel()

    def d2h(self, src, dst):
        self.downloads += 1
        dst[:] = src.reshape(dst.shape)
        return dst


class _Buffers(dict):
    def get(self, key, size):
        if key not in self or self[key].nbytes != size:
            self[key] = np.empty(size // 4, dtype=np.float32)
        return self[key]


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    return _Runtime(tmp_path_factory.mktemp("resident"))


def _potential(runtime):
    """A harmonic test potential with element-sorted host geometry and float32 force buffers."""
    from support.pimd_helpers import HarmonicTrap

    class Model(HarmonicTrap):
        dispersion = node_inputs = host_ops = edge_sums = None
        _try_resident_md = GaudiModel._try_resident_md
        resident_md = resident_fast_replay = device_geometry = False
        resident_async_rebuild = True
        DGEO_MAX_EDGES = 1 << 17
        _replay_last = None
        replays = evaluations = 0
        r_max = 2.

        def group_skin_list(self, pos, species, *args):
            perm = np.argsort(species, kind="stable")
            return dict(perm=perm, species=species[perm], E=len(args[0]))

        def _graph_edges_host(self, pos, species, *args, **kw):
            if self.device_geometry:
                perm = np.argsort(species, kind="stable")
                return perm, species[perm], (dict(x0=pos[perm]),)
            perm = self._topo["perm"]
            return perm, species[perm], pos[perm]

        def _replay_resident(self, up, species):
            if self._replay_last is None or self._replay_last[0] is not up:
                return None
            self.replays += 1
            return self._step(up, species, True)

        def _step(self, pos, species, need_grad):
            assert need_grad
            self.evaluations += 1
            if self.device_geometry:
                assert self._dg_resident
                self._replay_last = pos, self.evaluations
                pos = pos[0]["x0"] + self.buf["dg_ures"].reshape(-1, 4)[:, :3]
            f = self.buf.get("F", 12 * len(pos)).reshape(-1, 3)
            f[:] = -self.k0 * pos
            e = .5 * self.k0 * (pos * pos).sum(1)
            w = -f[:, :, None] * pos[:, None, :]
            return e, f, w[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].astype(np.float32)

    model = Model(.2)
    model.rt, model.buf = runtime, _Buffers()
    return model


def _parts():
    rng = np.random.default_rng(11)
    result = [Atoms("OH2"), Atoms("HON2")]
    for a in result:
        a.positions = rng.uniform(.5, 2., (len(a), 3))
        a.set_velocities(rng.normal(0, .12, a.positions.shape))
    return result


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("kind", ["nve", "langevin", "bussi"])
def test_resident_kernels_through_rebuilds(runtime, kind, count):
    from turbomace.md import MD, NVE, NVT, Bussi, Langevin

    model = _potential(runtime)
    structures = _parts()[:max(1, count)]
    direct = [a.copy() for a in structures]
    arg = direct if count else direct[0]
    bath = {"langevin": Langevin(friction=.05), "bussi": Bussi(tau=20.), "nve": None}[kind]
    kw = dict(steps=36, timestep=.5, skin=.1, log_interval=8)
    if bath is None:
        logs = md_device.nve(model, arg, **kw)
    else:
        logs = md_device.nvt(model, arg, thermostat=bath, temperature_K=500., seed=5, fix_com=False, **kw)
    if not count:
        logs = [logs]
    assert model.last_resident_stats["async_swaps"] > 0
    ref = MD(model, ensemble=NVE() if bath is None else NVT(bath), seed=5, timestep=.5, fix_com=False,
             noise="hash", skin=.1, log_interval=8).run(structures, steps=36, temperature=500.)
    for a, log, result in zip(direct, logs, ref):
        np.testing.assert_allclose(a.positions, result.atoms.positions, rtol=0, atol=3.e-6)
        np.testing.assert_allclose(a.get_velocities(), result.atoms.get_velocities(), rtol=0, atol=3.e-6)
        np.testing.assert_allclose(log, np.stack([result.log[key][1:] for key in ("step", "energy", "kinetic")], 1),
                                   rtol=0, atol=5.e-6)


@pytest.mark.parametrize("kind", ["nve", "langevin", "bussi"])
@pytest.mark.parametrize("max_systems", [None, 1])
def test_md_driver_matches_host_outputs_and_ids(runtime, kind, max_systems):
    from turbomace.md import Bussi, Langevin, MD, NVE, NVT

    model = _potential(runtime)
    structures = _parts()
    structures[1].cell, structures[1].pbc = [6., 7., 8.], True
    original = [a.copy() for a in structures]
    ensemble = {"nve": NVE(), "langevin": NVT(Langevin(.025)), "bussi": NVT(Bussi(15.))}[kind]
    driver = MD(model, ensemble=ensemble, timestep=.4, log_interval=5, trajectory_interval=7, noise="hash",
                seed=13, fix_com=False, log_stress=True, max_systems=max_systems, skin=.12)
    kw = dict(steps=39, first_step=11, structure_ids=[37, 5], temperature=500., return_stats=True)
    expected, reference = driver.run(structures, **kw)
    before = runtime.launches
    model.resident_md = True
    results, stats = driver.run(structures, **kw)
    assert runtime.launches - before == 2 * 39 * reference.batches
    assert model.evaluations == 39 * reference.batches  # reuse MD's initial force evaluation
    assert stats.steps == reference.steps and stats.atom_steps == reference.atom_steps
    assert stats.batches == reference.batches and stats.rebuilds >= stats.batches
    for start, untouched, out, ref in zip(structures, original, results, expected):
        np.testing.assert_array_equal(start.positions, untouched.positions)
        np.testing.assert_array_equal(start.get_velocities(), untouched.get_velocities())
        assert out.steps == ref.steps == 50 and not out.failed
        np.testing.assert_array_equal(out.trajectory_steps, ref.trajectory_steps)
        np.testing.assert_allclose(out.trajectory, ref.trajectory, atol=3.e-6, rtol=0)
        np.testing.assert_allclose(out.atoms.positions, ref.atoms.positions, atol=3.e-6, rtol=0)
        np.testing.assert_allclose(out.atoms.get_velocities(), ref.atoms.get_velocities(), atol=3.e-6, rtol=0)
        np.testing.assert_allclose(out.atoms.get_forces(), ref.atoms.get_forces(), atol=3.e-6, rtol=0)
        if start.pbc.all():
            np.testing.assert_allclose(out.atoms.get_stress(), ref.atoms.get_stress(), atol=2.e-7, rtol=0)
        for name in ref.log.dtype.names:
            np.testing.assert_allclose(out.log[name], ref.log[name], atol=.002 if name == "temperature" else 5.e-6,
                                       rtol=0, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("option", ["torch", "auto", "no_skin", "ramp", "different_t", "callback", "charge",
                                    "host", "heat", "constraint", "other_bath", "zero_steps"])
def test_md_driver_keeps_unsupported_batches_on_host(runtime, option):
    from turbomace.md import Andersen, FixAtoms, Langevin, MD, NVT, Ramp

    model = _potential(runtime)
    model.resident_md = True
    if option == "charge":
        model.node_inputs = ["charge"]
    if option == "host":
        model.host_ops = ["ZBL"]
    bath = Andersen(.01) if option == "other_bath" else Langevin(.02, track_heat=option == "heat")
    calls = []
    driver = MD(model, ensemble=NVT(bath), noise=option if option in ("torch", "auto") else "hash",
                log_interval=2, skin=0. if option == "no_skin" else .3,
                constraints=[FixAtoms([0])] if option == "constraint" else None)
    temp = {"ramp": Ramp(300., 500.), "different_t": [300., 500.]}.get(option, 500.)
    before = runtime.launches
    result = driver.run(_parts(), temperature=temp, steps=0 if option == "zero_steps" else 3,
                        callback=calls.append if option == "callback" else None)
    assert runtime.launches == before and not any(r.failed for r in result)
    if option == "callback":
        assert [frame.step for frame in calls] == [0, 2, 3]


@pytest.mark.parametrize("failure", ["energy", "force", "stress", "runaway"])
def test_md_driver_discards_partial_logs_and_frames_before_retry(runtime, failure):
    from turbomace.md import Langevin, MD, NVT

    model = _potential(runtime)
    structures = _parts()
    structures[1].cell, structures[1].pbc = [6., 7., 8.], True
    driver = MD(model, ensemble=NVT(Langevin(.025)), seed=9, noise="hash", log_interval=2,
                trajectory_interval=3, timestep=.5, skin=.12, log_stress=True)
    kw = dict(steps=19, temperature=300., return_stats=True)
    reference, expected = driver.run(structures, **kw)
    step = model._step
    calls = 0

    def unstable(*args):
        nonlocal calls
        calls += 1
        e, f, w = step(*args)
        if calls >= 9:
            if failure == "runaway":
                f[1, 1] = 1.e8
            else:
                {"energy": e, "force": f, "stress": w}[failure].flat[0] = np.nan
        return e, f, w

    model._step = unstable
    model.resident_md = True
    results, actual = driver.run(structures, **kw)
    assert 9 <= calls <= 10
    assert expected.steps == actual.steps and expected.atom_steps == actual.atom_steps
    for ref, result in zip(reference, results):
        assert result.steps == 19 and not result.failed
        for name in ref.log.dtype.names:
            np.testing.assert_array_equal(result.log[name], ref.log[name])
        np.testing.assert_array_equal(result.trajectory_steps, ref.trajectory_steps)
        np.testing.assert_array_equal(result.trajectory, ref.trajectory)
        np.testing.assert_array_equal(result.atoms.positions, ref.atoms.positions)
        np.testing.assert_array_equal(result.atoms.get_velocities(), ref.atoms.get_velocities())
        np.testing.assert_array_equal(result.atoms.get_forces(), ref.atoms.get_forces())


@pytest.mark.parametrize("operation", ["nve", "bussi", "langevin", "fire", "batch_fire"])
def test_no_extra_downloads_for_host_geometry_or_repeated_logs(runtime, operation):
    from turbomace.md import Bussi, Langevin

    expected = None
    for device in (False, True):
        model = _potential(runtime)
        model.device_geometry = model.resident_fast_replay = device
        parts = _parts()
        kw = dict(steps=36, skin=.1)
        reads = runtime.downloads
        if operation.endswith("fire"):
            if operation == "fire":
                parts = parts[:1]
                info = [md_device.fire(model, parts[0], **kw)]
            else:
                info = md_device.fire(model, parts, **kw)
            logs = [[x["energy"], x["fmax"], x["steps"]] for x in info]
            assert runtime.downloads == reads  # force evaluations return their own pinned rows
        else:
            kw.update(timestep=.5, log_interval=6)
            if operation == "nve":
                logs = md_device.nve(model, parts, **kw)
            else:
                bath = Bussi(20.) if operation == "bussi" else Langevin(.02)
                logs = md_device.nvt(model, parts, thermostat=bath, temperature_K=500.,
                                     seed=5, fix_com=False, **kw)
            # Skin displacement every step, velocities every log (Bussi needs them every step).
            assert runtime.downloads - reads == 36 + (36 if operation == "bussi" else 6)
        assert model.last_resident_stats["rebuilds"] > 0
        if device:
            assert model.replays > 0
        out = [np.array(logs)] + [x for a in parts for x in (a.positions, a.get_velocities())]
        if expected is None:
            expected = out
        else:
            for x, y in zip(out, expected):
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("first", [0, 17])
@pytest.mark.parametrize("kind", ["bussi", "langevin"])
def test_resident_thermostat_com_and_restart(runtime, first, kind):
    """A continued run starts with nonzero momentum. The trap also exerts a net force."""
    from turbomace.md import Bussi, Langevin, MD, NVT

    model = _potential(runtime)
    original = _parts()
    bath = Bussi(20.) if kind == "bussi" else Langevin(.01)
    kwargs = dict(steps=32, timestep=.5, skin=.2, log_interval=8)
    driver = MD(model, ensemble=NVT(bath), timestep=.5, noise="hash", fix_com=True, log_interval=8,
                seed=5, skin=.2)
    args = dict(steps=32, temperature=500., first_step=first)
    ref = driver.run(original, **args)
    model.resident_md = True
    results = driver.run(original, **args)
    for group in (original[:1], original):
        direct = [a.copy() for a in group]
        md_device.nvt(model, direct if len(group) > 1 else direct[0], thermostat=bath, temperature_K=500.,
                      seed=5, fix_com=True, step0=first, **kwargs)
        for a, r, expected in zip(direct, results, ref):
            for final in (a, r.atoms):
                np.testing.assert_allclose(final.positions, expected.atoms.positions, rtol=0, atol=3.e-6)
                np.testing.assert_allclose(final.get_velocities(), expected.atoms.get_velocities(), rtol=0, atol=3.e-6)
