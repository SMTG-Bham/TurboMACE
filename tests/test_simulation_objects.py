"""Configuration reuse, recovery and distributed orchestration without CUDA."""

import json
import platform
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms, units

from support.devices import requires_metal
from support.relax_helpers import LJModel, argon_cluster
from turbomace.md import MD, NVE, NVT, Langevin
from turbomace.relax import FIRE, NoCell, Relaxation


@pytest.mark.parametrize("kind", [MD, Relaxation])
def test_hpu_host_tensor_model_uses_its_batch_budget(kind):
    """Gaudi dispatch stays on host tensors after the simulation-object API migration."""
    atoms = argon_cluster()

    class HostTensorModel(LJModel):
        device = "hpu"
        default_max_atoms = len(atoms)

        def compute_torch(self, positions, *args, **kwargs):
            assert positions.device.type == "cpu"
            assert len(positions) <= self.default_max_atoms
            return super().compute_torch(positions, *args, **kwargs)

    host = HostTensorModel()
    options = {"ensemble": NVE(), "seed": 37} if kind is MD else {"cell": NoCell()}
    expected = kind(LJModel(), max_atoms=len(atoms), **options).run([atoms, atoms.copy()], steps=5)
    actual = kind(host, **options).run([atoms, atoms.copy()], steps=5)
    assert host.calls > 0
    for reference, result in zip(expected, actual):
        np.testing.assert_array_equal(result.atoms.positions, reference.atoms.positions)
        assert result.energy == reference.energy and result.steps == reference.steps


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=[pytest.mark.metal, requires_metal])])
@pytest.mark.parametrize("driver", [MD, Relaxation])
def test_native_simulation_object_reuse(device, driver, record_property):
    """Reusing a native model after a different batch must reproduce a fresh run on the same backend."""
    from turbomace import load

    data = files("turbomace_doctor") / "data"
    case = json.loads((data / "doctor.json").read_text())
    crystal = Atoms(numbers=case["numbers"], positions=case["positions"], cell=case["cell"], pbc=case["pbc"])
    subset = crystal[[0, 2, 4]]
    structures = [crystal, subset]
    path = str(data / "doctor.tmace")
    precision = "fp32" if device == "metal" else "fp64"
    settings = dict(device=device, precision=precision, radial="exact", max_atoms=16, max_systems=2, skin=0.5)
    run_options = dict(temperature=120) if driver is MD else dict(fmax=1e-5)
    if driver is MD:
        settings.update(ensemble=NVE(), seed=37, timestep=0.5, log_interval=1, trajectory_interval=1)
    else:
        settings.update(optimizer=FIRE(), cell=NoCell(), batching="batched")

    fresh, reference_stats = driver(path, **settings).run(structures, steps=3, return_stats=True, **run_options)
    reused = driver(path, **settings)
    warm = reused.run(subset, steps=1, **run_options)
    assert not warm.failed and warm.steps == 1
    actual, stats = reused.run(structures, steps=3, return_stats=True, **run_options)
    assert stats.oom_retries == 0 and stats.batch_atoms == [len(crystal) + len(subset)]
    for key in ("steps", "rebuilds", "host_syncs", "oom_retries", "batch_atoms"):
        assert getattr(stats, key) == getattr(reference_stats, key)
        record_property(key, str(getattr(stats, key)))
    record_property("device", device)
    record_property("precision", precision)
    record_property("platform", platform.platform())
    record_property("torch", str(torch.__version__))
    # Independent force evaluations use fresh graphs on the final coordinates and fp64 on both hosts.
    cpu = load(path, device="cpu", precision="fp64", radial="exact")
    tol = 3e-5 if device == "metal" else 1e-10
    assert len(actual) == len(fresh) == len(structures)
    for result, expected, initial in zip(actual, fresh, structures):
        assert not result.failed and not expected.failed and result.steps == expected.steps == 3
        np.testing.assert_array_equal(result.atoms.numbers, initial.numbers)
        np.testing.assert_allclose(result.atoms.positions, expected.atoms.positions, rtol=0, atol=tol)
        np.testing.assert_allclose(result.energy, expected.energy, rtol=0, atol=tol)
        np.testing.assert_allclose(result.atoms.get_forces(), expected.atoms.get_forces(), rtol=0, atol=tol)
        ref = cpu.compute(result.atoms, stress=False)
        np.testing.assert_allclose(result.energy, ref["energy"], rtol=0, atol=tol)
        np.testing.assert_allclose(result.atoms.get_forces(), ref["forces"], rtol=0, atol=tol)
        if driver is MD:
            np.testing.assert_array_equal(result.trajectory_steps, [1, 2, 3])
            np.testing.assert_array_equal(result.log["step"], [0, 1, 2, 3])
            np.testing.assert_allclose(result.trajectory, expected.trajectory, rtol=0, atol=tol)
            np.testing.assert_allclose(result.atoms.get_velocities(), expected.atoms.get_velocities(), rtol=0, atol=tol)
            np.testing.assert_allclose(result.log["energy"], expected.log["energy"], rtol=0, atol=tol)


def test_md_configuration_starts_independent_runs():
    atoms = argon_cluster()
    original = atoms.positions.copy()
    simulation = MD(LJModel(), ensemble=NVT(Langevin(0.02)), seed=37, log_interval=2, trajectory_interval=2)
    first, stats = simulation.run(atoms, steps=4, return_stats=True)
    first.log[0]["energy"] = 123.0
    second, next_stats = simulation.run(atoms, steps=4, return_stats=True)
    assert stats is not next_stats and stats.steps == next_stats.steps == 4
    assert second.log[0]["energy"] != 123.0
    np.testing.assert_array_equal(first.atoms.positions, second.atoms.positions)
    np.testing.assert_array_equal(first.atoms.get_velocities(), second.atoms.get_velocities())
    np.testing.assert_array_equal(first.trajectory, second.trajectory)
    np.testing.assert_array_equal(atoms.positions, original)
    assert not atoms.has("momenta")


def test_relaxation_configuration_does_not_retain_history():
    atoms = argon_cluster()
    relaxation = Relaxation(LJModel(), optimizer=FIRE(), cell=NoCell())
    first, stats = relaxation.run(atoms, steps=5, return_stats=True)
    relaxation.run(argon_cluster(), steps=2)
    second, next_stats = relaxation.run(atoms, steps=5, return_stats=True)
    np.testing.assert_array_equal(first.atoms.positions, second.atoms.positions)
    assert first.energy == second.energy and first.steps == second.steps
    assert stats is not next_stats and stats.batch_atoms == next_stats.batch_atoms


@pytest.mark.parametrize("kind", [MD, Relaxation])
def test_reused_configuration_clears_engine_reservation_after_success_and_error(monkeypatch, kind):
    from turbomace import _driver_graph, model as model_module

    # Exercise the real reservation bookkeeping with a CPU potential and deterministic pool size.
    original_init = _driver_graph.EngineReserve.__init__

    def enable_reserve(self, tm, device):
        original_init(self, tm, device)
        self.on = True

    monkeypatch.setattr(_driver_graph.EngineReserve, "__init__", enable_reserve)
    monkeypatch.setattr(model_module, "_CUDA_RELEASE_CACHE_ATOMS", 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setenv("TM_MD_SYNC", "4")
    monkeypatch.setenv("TM_MD_RESERVE_STEPS", "4")
    model = LJModel()
    model.engine.reserve_external = 0
    compute = model.compute_torch
    fail = False
    reservations = []

    def evaluate(*args, **kwargs):
        reservations.append(model.engine.reserve_external)
        if fail:
            raise RuntimeError("injected evaluation failure")
        return compute(*args, **kwargs)

    monkeypatch.setattr(model, "compute_torch", evaluate)
    config = (MD(model, ensemble=NVE()) if kind is MD
              else Relaxation(model, optimizer=FIRE(), cell=NoCell()))
    atoms = argon_cluster()
    first = config.run(atoms, steps=3)
    assert model.engine.reserve_external == 0
    fail = True
    with pytest.raises(RuntimeError, match="injected evaluation failure"):
        config.run(atoms, steps=3)
    assert model.engine.reserve_external == 0
    fail = False
    repeated = config.run(atoms, steps=3)
    assert model.engine.reserve_external == 0 and all(n > 0 for n in reservations)
    np.testing.assert_array_equal(first.atoms.positions, repeated.atoms.positions)


def test_configuration_resolves_path_once_and_is_read_only(monkeypatch):
    calls = []

    def resolve(path):
        calls.append(path)
        return LJModel()

    monkeypatch.setattr("turbomace.model.as_model", resolve)
    config = MD("potential.tmace", ensemble=NVE())
    assert calls == [] and config.model == "potential.tmace"
    with pytest.raises(AttributeError, match="read-only"):
        config.skin = 1.0
    for _ in range(2):
        config.run(argon_cluster(), steps=1)
    assert calls == ["potential.tmace"]


def test_distributed_controls_fail_before_loading_a_model(monkeypatch):
    from turbomace.relax import PreconLBFGS

    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid controls must fail before loading the potential")

    monkeypatch.setattr("turbomace.domain_decomposition.execution._model", unexpected_load)
    atoms = argon_cluster()
    with pytest.raises(ValueError, match="temperature"):
        MD("missing.tmace", domains="auto").run(atoms, temperature=-1)
    with pytest.raises(NotImplementedError, match="domains"):
        Relaxation("missing.tmace", optimizer=PreconLBFGS(), domains="auto").run(atoms)


def test_distributed_grid_metadata_is_independent_of_each_run():
    from turbomace.domain_decomposition.execution import _grid
    from turbomace.domain_decomposition.grid import Grid

    cell = np.eye(3) * 100
    supplied = Grid(cell, 2, 1.0, dims=(2, 1, 1))
    config = MD(LJModel(), domains=supplied)
    first = _grid(config.domains, cell, 2, 1.0)
    first.set_cell(cell * 1.01)
    first.cuts[0][1] = 0.6
    second = _grid(config.domains, cell, 2, 1.0)
    assert first is not second and config.domains is not supplied
    np.testing.assert_array_equal(second.cell, cell)
    np.testing.assert_array_equal(config.domains.cell, cell)
    np.testing.assert_array_equal(supplied.cell, cell)
    np.testing.assert_array_equal(second.cuts[0], config.domains.cuts[0])


def test_relaxation_recovers_from_rebuild_oom(monkeypatch):
    from turbomace import _evaluation

    build = _evaluation.build_graph
    sizes = []

    def limited(model, positions, *args, **kwargs):
        sizes.append(len(positions))
        if len(positions) > 13:
            raise torch.cuda.OutOfMemoryError("test graph allocation")
        return build(model, positions, *args, **kwargs)

    monkeypatch.setattr(_evaluation, "build_graph", limited)
    monkeypatch.setattr(
        "turbomace.relax.driver._is_device_oom", lambda kind, exc: isinstance(exc, torch.cuda.OutOfMemoryError)
    )
    results, stats = Relaxation(LJModel(), cell=NoCell()).run(
        [argon_cluster(), argon_cluster()], steps=2, return_stats=True
    )
    assert stats.oom_retries == 1 and sizes == [26, 13, 13]
    assert all(not result.failed for result in results)


def test_multigpu_object_dispatch_preserves_temperatures_and_ids(monkeypatch):
    from turbomace import MultiGPU
    from turbomace.multi_gpu import split_by_work

    models = [LJModel(), LJModel()]
    for index, model in enumerate(models):
        model.device = f"cuda:{index}"
    multi = MultiGPU(models)

    def sequential(self, fn, items, work):
        groups = split_by_work(work, len(self.models))
        return groups, {
            d: fn(self.models[d], [items[i] for i in indices], indices)
            for d, indices in enumerate(groups)
            if indices
        }

    monkeypatch.setattr(MultiGPU, "_run", sequential)
    atoms = [argon_cluster() for _ in range(3)]
    temperatures, ids = [100.0, 200.0, 300.0], [7, 3, 19]
    expected = MD(LJModel(), ensemble=NVE(), seed=3).run(
        atoms, temperature=temperatures, structure_ids=ids, steps=3
    )
    config = MD(multi, ensemble=NVE(), seed=3)
    actual, stats = config.run(atoms, temperature=temperatures, structure_ids=ids, steps=3, return_stats=True)
    convenience = multi.md(
        atoms, ensemble=NVE(), seed=3, temperature=temperatures, structure_ids=ids, steps=3
    )
    assert set(stats) == {"cuda:0", "cuda:1"}
    for reference, result, other in zip(expected, actual, convenience):
        np.testing.assert_array_equal(reference.atoms.positions, result.atoms.positions)
        np.testing.assert_array_equal(result.atoms.positions, other.atoms.positions)
    relaxed = Relaxation(multi, cell=NoCell()).run(atoms, steps=2)
    convenience = multi.relax(atoms, cell=NoCell(), steps=2)
    for result, other in zip(relaxed, convenience):
        np.testing.assert_array_equal(result.atoms.positions, other.atoms.positions)


class _TaggedOutputs:
    """compute() with every per-atom and per-structure output of a polar MACELES model, valued by global atom and
    structure index (``atoms.arrays["gid"]``, ``atoms.info["sid"]``), so misplaced rows show."""

    def __init__(self, device):
        self.device = device

    def compute(self, atoms_list, forces=True, stress=True, node_energy=False, max_atoms=None):
        gid = np.concatenate([a.arrays["gid"] for a in atoms_list]).astype(float)
        sid = np.array([a.info["sid"] for a in atoms_list], dtype=float)
        out = {"energy": sid, "stress": sid[:, None, None] * np.ones((3, 3)), "dipole": np.outer(sid, [1, 2, 3]),
               "les_energy": -sid, "forces": np.outer(gid, [1, 2, 3]), "charges": gid,
               "dipoles": np.outer(gid, [3, 2, 1]), "spins": -gid,
               "spin_charge_density": gid[:, None, None] * np.ones((2, 4)), "latent_charges": 2 * gid}
        if node_energy:
            out.update(node_energy=gid / 2, les_node_energy=gid / 3)
        return out


def test_multigpu_compute_returns_every_per_atom_output_in_input_order(monkeypatch):
    """Polar (spins, spin_charge_density) and MACELES (latent_charges, les_node_energy) outputs are per atom too."""
    from turbomace import MultiGPU
    from turbomace.multi_gpu import split_by_work

    def sequential(self, fn, items, work):
        groups = split_by_work(work, len(self.models))
        return groups, {d: fn(self.models[d], [items[i] for i in g], g) for d, g in enumerate(groups) if g}

    monkeypatch.setattr(MultiGPU, "_run", sequential)
    atoms, start = [], 0
    for sid, n in enumerate([3, 5, 2, 4, 1, 6]):  # uneven sizes: each device gets several multi-atom structures
        a = Atoms(f"H{n}", positions=np.arange(3 * n, dtype=float).reshape(n, 3))
        a.arrays["gid"], a.info["sid"] = np.arange(start, start + n), sid
        atoms.append(a)
        start += n
    multi = MultiGPU([_TaggedOutputs("cuda:0"), _TaggedOutputs("cuda:1")])
    expected = _TaggedOutputs("cpu").compute(atoms, node_energy=True)
    actual = multi.compute(atoms, node_energy=True)
    assert set(actual) == set(expected)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value, err_msg=key)


@pytest.mark.parametrize("backend", ["hip", "cuda"])
def test_multigpu_compute_runs_the_devices_in_threads(monkeypatch, backend):
    """The real ``_run``: one thread per busy device, each inside its CUDA device context (HIP models select their
    own device), results put back in input order; a batch that fits one device runs on the calling thread."""
    import contextlib
    import threading

    from turbomace import MultiGPU

    entered, threads = [], set()

    @contextlib.contextmanager
    def device(name):
        entered.append(name)
        yield

    monkeypatch.setattr(torch.cuda, "device", device)

    class Recording(_TaggedOutputs):
        def compute(self, atoms_list, **kw):
            threads.add(threading.current_thread().name)
            return super().compute(atoms_list, **kw)

    atoms, start = [], 0
    for sid, n in enumerate([3, 5, 2, 4, 1, 6]):
        a = Atoms(f"H{n}", positions=np.arange(3 * n, dtype=float).reshape(n, 3))
        a.arrays["gid"], a.info["sid"] = np.arange(start, start + n), sid
        atoms.append(a)
        start += n
    devices = [f"{backend}:0", f"{backend}:1"]
    multi = MultiGPU([Recording(d) for d in devices])
    assert multi.is_hip == (backend == "hip")
    expected = _TaggedOutputs("cpu").compute(atoms, node_energy=True)
    actual = multi.compute(atoms, node_energy=True)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value, err_msg=key)
    assert sorted(entered) == ([] if backend == "hip" else devices)
    assert threads and threading.current_thread().name not in threads  # (an idle pool thread may take both)
    threads.clear()
    one = multi.compute(atoms[:1])  # one busy device: no pool
    np.testing.assert_array_equal(one["energy"], [0.0])
    assert threads == {threading.current_thread().name}
    groups, parts = multi._run(lambda m, sub, idx: idx, [], [])
    assert parts == {} and all(not g for g in groups)


def test_multigpu_needs_gpu_models_of_one_backend(monkeypatch):
    from turbomace import MultiGPU
    import turbomace.model as model_mod

    with pytest.raises(ValueError, match="MultiGPU needs at least one model"):
        MultiGPU([])
    with pytest.raises(ValueError, match="MultiGPU cannot mix HIP and other backends"):
        MultiGPU([_TaggedOutputs("cuda:0"), _TaggedOutputs("hip:1")])
    with pytest.raises(ValueError, match="MultiGPU requires CUDA or HIP models"):
        MultiGPU([_TaggedOutputs("cpu")])
    with pytest.raises(ValueError, match="MultiGPU needs one model per device"):
        MultiGPU([_TaggedOutputs("cuda:0"), _TaggedOutputs("cuda:0")])
    monkeypatch.setattr(model_mod, "load", lambda program, device, **kw: _TaggedOutputs(device))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(ValueError, match="no visible GPU devices"):
        MultiGPU.load("m.tmace")
    assert [m.device for m in MultiGPU.load("m.tmace", devices=["hip:0", "hip:1"]).models] == ["hip:0", "hip:1"]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert [m.device for m in MultiGPU.load("m.tmace").models] == ["cuda:0", "cuda:1"]


class _HarmonicDomain:
    """Two owned atoms and identity reductions: exercise distributed run orchestration."""

    def __init__(self, atoms):
        from turbomace.domain_decomposition.grid import Grid
        from turbomace.domain_decomposition.system import DistributedAtoms

        self.grid = Grid(atoms.cell.array, 1, 1.0)
        self.comm = SimpleNamespace(rank=0, allreduce=lambda values, op=None: None)
        self.atoms = DistributedAtoms.from_replicated(atoms, self.grid, 0, torch.device("cpu"))
        self.atoms.velocities = torch.as_tensor(atoms.get_velocities(), dtype=torch.float64).clone()
        self.skin, self.stats = 10.0, {}

    def build(self):
        pass

    def update_ghosts(self):
        pass

    def compute(self, forces, stress):
        displacement = self.atoms.positions - 1.0
        result = {"energy": float(0.5 * (displacement**2).sum()), "forces": -displacement}
        if stress:
            result["stress"] = torch.zeros((3, 3), dtype=torch.float64)
        return result


@pytest.mark.parametrize("kind", [MD, Relaxation])
def test_public_distributed_objects_run_with_fresh_domain_state(monkeypatch, kind):
    import turbomace.domain_decomposition.execution as execution
    import turbomace.domain_decomposition.md as domain_md

    atoms = Atoms("HHe", positions=[[1.2, 1.0, 1.1], [0.9, 1.3, 1.0]], cell=[100] * 3, pbc=True)
    atoms.set_velocities([[0.2, -0.1, 0.3], [0.1, 0.4, -0.2]])
    domains = []

    def setup(structures, model, *args, **kwargs):
        domain = _HarmonicDomain(structures)
        model = model._resolve_model(torch.device("cpu"))
        domains.append(domain)
        return model, torch.device("cpu"), domain.comm, domain, structures, 2, True, 0

    monkeypatch.setattr(execution, "setup", setup)
    monkeypatch.setattr(domain_md, "setup", setup)
    frames = []
    if kind is MD:
        config = MD(LJModel(), ensemble=NVE(), timestep=0.3, domains="auto", skin=10.0, fix_com=False)
        first = config.run(atoms, steps=3, callback=frames.append)
        assert frames[-1].step == 3
        x, v = atoms.positions.copy(), atoms.get_velocities().copy()
        dt = 0.3 * units.fs
        mass = atoms.get_masses()[:, None]
        for _ in range(3):
            v += 0.5 * dt * (1 - x) / mass
            x += dt * v
            v += 0.5 * dt * (1 - x) / mass
        np.testing.assert_allclose(first.atoms.positions, x, rtol=0, atol=1e-14)
    else:
        config = Relaxation(LJModel(), optimizer=FIRE(), cell=NoCell(), domains="auto", skin=10.0)
        first = config.run(atoms, steps=3)
    second = config.run(atoms, steps=3)
    assert domains[0] is not domains[1] and not first.failed and not second.failed
    np.testing.assert_array_equal(first.atoms.positions, second.atoms.positions)
