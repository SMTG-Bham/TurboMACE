"""Host checks of HIP benchmark dispatch and build records, without an AMD GPU."""

from types import SimpleNamespace

import pytest

from bench import suite
from build_tools import record_build


def test_hip_cache_records_compiler_flags_architecture_and_dependency_paths(tmp_path):
    path = tmp_path / "CMakeCache.txt"
    path.write_text("\n".join([
        "TURBOMACE_HIP:BOOL=ON", "CMAKE_HIP_COMPILER:FILEPATH=/opt/rocm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES:STRING=gfx90a;gfx1100", "CMAKE_HIP_FLAGS:STRING=-O3",
        "hipblas_DIR:PATH=/opt/rocm/lib/cmake/hipblas", "IGNORED:STRING=irrelevant",
        "CMAKE_HIP_COMPILER-ADVANCED:INTERNAL=1",
    ]))
    cache = record_build.read_cache(path)
    assert cache == {
        "TURBOMACE_HIP": "ON", "CMAKE_HIP_COMPILER": "/opt/rocm/bin/clang++",
        "CMAKE_HIP_ARCHITECTURES": "gfx90a;gfx1100", "CMAKE_HIP_FLAGS": "-O3",
        "hipblas_DIR": "/opt/rocm/lib/cmake/hipblas",
    }


def test_hip_library_manifest_hashes_resolved_runtime_and_blas(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4")]
    for path in paths:
        path.write_bytes(path.name.encode())
    output = "\n".join(f"\t{path.name} => {path} (0x123)" for path in paths)
    output += "\n\tlibc.so.6 => /unrelated/libc.so.6 (0x456)"
    monkeypatch.setattr(record_build.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=output))
    assert record_build.hip_library_hashes("extension.so") == {
        str(path.resolve()): record_build.file_hash(path) for path in paths}


@pytest.mark.parametrize("output", ["libhipblas.so.2 => not found", "libc.so.6 => /lib/libc.so.6 (0x123)"])
def test_hip_library_manifest_rejects_missing_dependencies(monkeypatch, output):
    monkeypatch.setattr(record_build.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout=output))
    with pytest.raises(RuntimeError, match="HIP runtime/BLAS"):
        record_build.hip_library_hashes("extension.so")


def test_hip_metadata_reads_native_api_without_torch_cuda(tmp_path, monkeypatch):
    core_path, hip_path = tmp_path / "core.so", tmp_path / "hip.so"
    core_path.write_bytes(b"core")
    hip_path.write_bytes(b"hip")
    core = SimpleNamespace(__file__=str(core_path), has_cuda=False, num_threads=lambda: 1)
    # Deliberately no cuda member: HIP must not query PyTorch's GPU backend.
    torch = SimpleNamespace(get_num_threads=lambda: 1, version=SimpleNamespace(cuda=None))
    hip = SimpleNamespace(__file__=str(hip_path),
                          device_info=lambda index: {"index": index, "architecture": "gfx90a", "wave_size": 64},
                          build_info=lambda: {"compiled_hip_version": 60200000, "architectures": "gfx90a"},
                          runtime_version=lambda: 60200000)
    monkeypatch.setattr(suite, "_command", lambda *args: None)
    runtime = suite._runtime_metadata(torch, core, "hip:2", hip)
    assert runtime["gpu"] == {"backend": "hip", "index": 2, "architecture": "gfx90a", "wave_size": 64}
    assert runtime["hip_runtime_version"] == 60200000
    assert runtime["hip_extension_sha256"] == record_build.file_hash(hip_path)
    assert runtime["hip_build_provenance"]["status"] == "unrecorded"


@pytest.mark.parametrize("scope", ["graph", "e2e", "ase", "resident", "torchsim"])
def test_hip_worker_uses_requested_boundary_and_native_memory(monkeypatch, scope):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from ase import Atoms
    import turbomace
    from turbomace import _hip_backend
    from turbomace.program import Program

    events = []
    # This fake only verifies orchestration. It executes no numerical inference.
    class HostModel:
        r_max = 2.0
        is_polar = False  # bench.suite asks for stress only where the model can give it
        spline_error = {}
        engine = SimpleNamespace(memory_report=lambda: {"node_values": 64, "value 1": 64, "n_nodes": 2},
                                 check_geometry=lambda: events.append("geometry"))

        def compute_torch(self, *tensors, out, **kwargs):
            events.append("run")
            return {key: t.zero_() for key, t in zip(("energy", "forces", "dE_dstrain"), out)}

        def species_of(self, numbers):
            return np.zeros(len(numbers), dtype=np.int32)

        def compute_graph(self, graph, **kwargs):
            return {"energy": np.zeros(graph.n_systems), "forces": np.zeros_like(graph.positions),
                    "dE_dstrain": np.zeros((graph.n_systems, 3, 3))}

        def compute(self, atoms, **kwargs):
            return {"energy": np.zeros(len(atoms)), "forces": np.zeros((sum(map(len, atoms)), 3)),
                    "stress": np.zeros((len(atoms), 3, 3))}

        def _compute_built(self, atoms, graph, cells, pbcs, *args, features=None):
            return {"energy": 0., "forces": np.zeros_like(graph.positions), "stress": np.zeros((3, 3))}

    hip = SimpleNamespace(has_inference=True, HipEngine=HostModel, HipEngineF32=HostModel,
                          device_count=lambda: 1, memory_stats=lambda index: {
                              "current_bytes": 64, "peak_bytes": 96, "scope": "test-owned-allocations"})
    monkeypatch.setattr(_hip_backend, "import_module", lambda name: hip)
    if scope in ("resident", "torchsim"):
        monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
        monkeypatch.setattr(torch, "cuda", SimpleNamespace(
            is_available=lambda: True, set_device=events.append, synchronize=lambda dev: events.append("sync"),
            reset_peak_memory_stats=lambda dev: events.append("reset"), mem_get_info=lambda dev: (100, 400),
            max_memory_allocated=lambda dev: 10, max_memory_reserved=lambda dev: 12))
        prepare = suite._resident_call

        def resident(torch, model, graph, device, *args):
            assert device == "cuda:0"
            return prepare(torch, model, graph, "cpu", *args)

        monkeypatch.setattr(suite, "_resident_call", resident)
    else:
        monkeypatch.setattr(torch, "cuda", SimpleNamespace())
    program = Program(meta={"atomic_numbers": [1]}, ops=[], tensors={})
    HostModel.program, HostModel.dispersion, HostModel.device = program, None, "hip:0"
    monkeypatch.setattr(suite, "_model", lambda case: (program, None, {"synthetic": "test"}))
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[4, 4, 4], pbc=True)
    monkeypatch.setattr(suite, "_structures", lambda case, elements: [atoms])
    selected = []

    def load(program, **kwargs):
        selected.append(kwargs["device"])
        return HostModel()

    monkeypatch.setattr(turbomace, "load", load)
    monkeypatch.setattr(suite, "_runtime_metadata", lambda torch, core, device, backend: {
        "test": backend is hip, "hip_sender": {"sender": "block", "chunk_rows": 0}})
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda threads: None)
    if scope == "ase":
        # Keep the calculator contract under test without requiring isinstance(HostModel, TurboMACE).
        monkeypatch.setattr("turbomace.ase.resolve_potential", lambda model, frontend, **kwargs: model)
        HostModel.is_hip, HostModel.is_cuda, HostModel.is_metal = True, False, False
    if scope == "torchsim":
        import sys

        def state(inputs, device, dtype):
            assert inputs == [atoms] and str(device) == "cuda:0" and dtype == torch.float64
            return inputs

        def adapter(model, compute_forces, compute_stress, skin):
            assert compute_forces and compute_stress and skin == .5

            def forward(inputs):
                events.append("run")
                return model.compute(inputs)
            return forward

        monkeypatch.setenv("TM_HIP_TORCHSIM", "1")
        monkeypatch.setitem(sys.modules, "torch_sim", SimpleNamespace(io=SimpleNamespace(atoms_to_state=state)))
        monkeypatch.setitem(sys.modules, "turbomace.torchsim", SimpleNamespace(TorchSimModel=adapter))
    case = {**suite.DEFAULTS, "device": "hip", "scope": scope, "warmup": 1, "samples": 1, "iterations": 1}
    result = suite._worker(case)
    assert selected == ["hip", "cpu"]  # CPU runs only as the untimed validation oracle.
    assert result["status"] == "success"
    assert result["memory"]["hip_owned_device"]["peak_bytes"] == 96
    assert result["memory"]["hip_engine_memory_report"]["n_nodes"] == 2
    if scope in ("resident", "torchsim"):
        assert events == ["cuda:0", "sync", "sync", "run", "sync", "run", "sync", "reset",
                          "sync", "run", "sync", "geometry", "run", "run"]
        assert result["memory"]["torch_peak_allocated_bytes"] == 10
        assert result["memory"]["torch_peak_reserved_bytes"] == 12
        assert result["memory"]["hip_device_used_after_timing_bytes"] == 300
        assert "HIP synchronized" in result["timing"]["clock"]
    else:
        assert not any("torch_peak" in key or key.startswith("cuda") for key in result["memory"])
        assert "HIP host call waits" in result["timing"]["clock"]
    if scope == "resident":
        with monkeypatch.context() as patch:
            for k, v in suite.hip_reductions.switches("fold-on", None).items():
                patch.setenv(k, v)
            patch.setattr(HostModel.engine, "memory_report",
                          lambda: {"tile_rows_active": 0, "hip_reduction/zero_multi": events.count("run"),
                                   "hip_reduction/seed": 0, "hip_reduction/sys_energy": 0})
            measured = suite._worker(case)["memory"]["hip_timed_reductions"]
            assert measured["kernels_per_call"] == {"zero_multi": 1}
            patch.setenv("TM_PROFILE", "1")
            assert suite._worker(case, hip_events=2)["status"] == "success"
        monkeypatch.setenv("TM_BENCH_HIP_LINEAR", "1")
        monkeypatch.setenv("TM_HIP_LINEAR_ROWS", "32")
        monkeypatch.setenv("TM_HIP_EXPERIMENTAL_GRAPH", "1")
        with pytest.raises(ValueError, match="linear benchmark switches"):
            suite._worker(case)
        monkeypatch.setenv("TM_HIP_EXPERIMENTAL_GRAPH", "0")
        shape = "hip_linear_shape/0/0/0/0/2/5/4/4/5/5/0"
        events.clear()
        monkeypatch.setattr(HostModel.engine, "memory_report",
                            lambda: {"hip_linear_dropped": 0, shape: events.count("run") * 3,
                                     "hip_linear_requested": 32, "hip_linear_rows": 32,
                                     "hip_linear_fallbacks": 0, "hip_linear_products": events.count("run") * 4,
                                     "hip_linear_forward": events.count("run"), "hip_linear_backward": events.count("run")})
        timed = suite._worker(case)
        assert timed["memory"]["hip_timed_linear"]["counts"]["hip_linear_products"] == 4
        monkeypatch.setenv("TM_PROFILE", "1")
        profile = suite._worker(case, hip_events=2)
        assert profile["hip_linear_shapes"][0]["calls"] == 6
        assert "timing" not in profile and "memory" not in profile
