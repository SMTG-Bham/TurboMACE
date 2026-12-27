"""The capability matrix (docs/reference/capabilities.md) against the code.

``turbomace._capabilities`` is the source of the page. These tests keep three things in agreement: the page and the
table (the page embeds the rendered tables verbatim), the table and the guards (every "no" and "gap" cell names
evidence that still holds: a probe that calls the API on a tiny model on this machine's backends, or text that must
still be in the source), and the table's own structure. CUDA and HIP cells are checked at the source level only.
"""

import re
from pathlib import Path

import pytest

from turbomace import _capabilities as cap
from support.devices import metal_available

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "capabilities.md"
BEGIN, END = "<!-- capability-matrix:begin -->", "<!-- capability-matrix:end -->"
LOCAL_BACKENDS = ("cpu", "metal")


def _local_case(*values):
    # Only runtime probes depend on the device. Static guards run on the host for every backend.
    marks = (pytest.mark.metal,) if values[-1] == "metal" else ()
    return pytest.param(*values, marks=marks, id="-".join(values))


LOCAL_CASES = [_local_case(b) for b in LOCAL_BACKENDS]


def _cells():
    for f in cap.FEATURES:
        for b in cap.BACKENDS:
            yield f["id"], b, f["cells"][b]


# ---------------------------------------------------------------- the machine's backends and tiny models

@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return export_model(make_model())


@pytest.fixture
def models(program, backend):
    from turbomace import load

    if backend == "metal" and not metal_available():
        pytest.skip("no metal backend on this machine")
    return {backend: load(program, device=backend, precision="fp32")}


@pytest.fixture(scope="module")
def water():
    from ase.build import molecule

    a = molecule("H2O")
    a.pbc = False
    return a


def _model(models, backend):
    if backend not in models:
        pytest.skip(f"no {backend} backend on this machine")
    return models[backend]


# ---------------------------------------------------------------- probes: (models, backend, program, atoms) -> None
# Each asserts that the request the table calls "no" (or "gap") still behaves that way on this backend.

def probe_fp64_rejected(models, backend, program, atoms):
    from turbomace import load

    if backend != "metal":
        pytest.skip("Metal only")
    _model(models, backend)
    with pytest.raises(ValueError, match="float32"):
        load(program, device="metal", precision="fp64")


def probe_num_threads_rejected(models, backend, program, atoms):
    tm = _model(models, backend)
    if backend == "cpu":
        pytest.skip("CPU models accept num_threads")
    with pytest.raises(ValueError, match="CPU models only"):
        tm.num_threads = 2


def probe_counts_only_rejected(models, backend, program, atoms):
    import torch

    tm = _model(models, backend)
    z = torch.zeros(2, dtype=torch.int32)
    cells = {"n_edges": 0, "counts": torch.zeros(2, dtype=torch.int64)}
    error = ValueError if backend == "cpu" else NotImplementedError
    with pytest.raises(error):
        tm.prepare_graph_counts(z, z, cells, 1, 1)
    if backend == "metal":
        with pytest.raises(NotImplementedError):
            tm.set_cell_list({})


def _engine_lacks(models, backend, names):
    engine = _model(models, backend).engine
    for name in names:
        assert not hasattr(engine, name), f"the {backend} engine now has {name}: update the capability matrix"


def probe_no_tiling_option(models, backend, program, atoms):
    _engine_lacks(models, backend, ("tile_rows", "auto_tile", "keep_tiles", "lazy_tile_lists"))


def probe_no_checkpointing_option(models, backend, program, atoms):
    _engine_lacks(models, backend, ("checkpointing", "auto_checkpoint"))


def probe_create_graph_rejected(models, backend, program, atoms):
    import numpy as np
    import torch

    from turbomace.neighbors import build_graph
    from turbomace.torch_op import energy

    from turbomace import load

    _model(models, backend)
    if backend == "cpu":
        tm, dev, dt = load(program, device="cpu", precision="fp64"), "cpu", torch.float64
    else:
        if not torch.backends.mps.is_available():
            pytest.skip("needs torch MPS")
        tm, dev, dt = models[backend], "mps", torch.float32
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)

    def t(x, d):
        return torch.as_tensor(np.asarray(x), dtype=d, device=dev)

    pos = t(g.positions, dt).clone().requires_grad_(True)
    e = energy(tm, pos, t(g.species, torch.int32), t(g.system, torch.int32), t(g.sender, torch.int32),
               t(g.receiver, torch.int32), t(np.asarray(g.shifts).reshape(-1, 3), dt), g.n_systems)
    with pytest.raises(RuntimeError, match="first-order"):
        torch.autograd.grad(e.sum(), pos, create_graph=True)


def probe_domains_reject_metal(models, backend, program, atoms):
    from turbomace.domain_decomposition import execution

    tm = _model(models, backend)
    with pytest.raises(ValueError, match="does not run Metal models"):
        execution._model(tm, "cpu")


def probe_multigpu_rejects_model(models, backend, program, atoms):
    from turbomace.multi_gpu import MultiGPU

    tm = _model(models, backend)
    with pytest.raises(ValueError, match="MultiGPU requires CUDA or HIP models"):
        MultiGPU([tm])


def _gaudi_source():
    path = ROOT / "python/turbomace/gaudi/model.py"
    if not path.is_file():
        pytest.skip("no Gaudi backend in this tree")
    return path.read_text()


def probe_gaudi_no_counts_only(models, backend, program, atoms):
    assert "def prepare_graph_counts" not in _gaudi_source(), "GaudiModel now has counts-only graphs"


def probe_gaudi_no_checkpointing(models, backend, program, atoms):
    assert "checkpoint" not in _gaudi_source(), "GaudiModel now mentions checkpointing: update the matrix"


PROBES = {name[len("probe_"):]: fn for name, fn in globals().items() if name.startswith("probe_")}
STATIC_PROBES = {"gaudi_no_counts_only", "gaudi_no_checkpointing"}  # probes that read the source, whatever the backend


def _probe_cases():
    seen = set()
    for fid, b, c in _cells():
        g = c["guard"]
        if g is None or g[0] != "probe":
            continue
        if g[1] in STATIC_PROBES:
            key = (g[1], "cpu")
        elif b in LOCAL_BACKENDS:
            key = (g[1], b)
        else:
            continue
        if key not in seen:
            seen.add(key)
            yield _local_case(*key)


# ---------------------------------------------------------------- tests

def test_table_is_sound():
    assert cap.validate() == []


def test_probe_names_resolve_and_cuda_hip_cells_use_source_guards():
    for fid, b, c in _cells():
        g = c["guard"]
        if g is None or g[0] != "probe":
            continue
        assert g[1] in PROBES, f"{fid}/{b}: no probe {g[1]!r} in this file"
        if b in ("cuda", "hip", "gaudi"):
            assert g[1] in STATIC_PROBES, f"{fid}/{b}: CUDA, HIP and Gaudi2 cells need a source-level guard"


@pytest.mark.parametrize("fid,backend,path,text", [
    pytest.param(fid, b, c["guard"][1], c["guard"][2], id=f"{fid}-{b}")
    for fid, b, c in _cells() if c["guard"] is not None and c["guard"][0] == "source"])
def test_source_guard_is_still_in_the_code(fid, backend, path, text):
    source = ROOT / path
    if not source.is_file():
        pytest.skip(f"{path} is not in this tree")
    assert text in source.read_text(), f"{fid}/{backend}: {text!r} is gone from {path}: update the capability matrix"


@pytest.mark.parametrize("name,backend", _probe_cases())
def test_probe_on_this_machine(name, backend, models, program, water):
    PROBES[name](models, backend, program, water)


@pytest.mark.parametrize("backend", LOCAL_CASES)
def test_yes_cells_run_on_this_machine(backend, models, program, water):
    """fp32 and the exact radial MLP, marked yes on CPU and Metal: a tiny model computes."""
    import numpy as np

    from turbomace import load

    for fid in ("precision_fp32", "radial_exact"):
        assert cap.feature(fid)["cells"][backend]["status"] == "yes"
    res = _model(models, backend).compute(water)
    assert np.isfinite(res["energy"]) and np.isfinite(res["forces"]).all()
    exact = load(program, device=backend, precision="fp32", radial="exact")
    assert np.isfinite(exact.compute(water)["energy"])


@pytest.mark.parametrize("backend", LOCAL_CASES)
def test_memory_row_holds_on_this_machine(backend, models):
    """The memory row: the engine reports and releases its memory, and lacks host offload on CPU and Metal."""
    tm = _model(models, backend)
    assert isinstance(tm.engine.memory_report(), dict)
    tm.engine.release_workspace()
    _engine_lacks(models, backend, ("host_offload",))
    assert cap.feature("memory")["cells"][backend]["status"] == "yes"


def test_memory_and_stream_rows_match_the_gpu_bindings():
    """CUDA and HIP cells of the memory and stream rows, at the source level: what each binding exposes."""
    cuda = (ROOT / "cpp/bindings/module.cpp").read_text()
    hip = (ROOT / "cpp/bindings/hip_engine_binding.cpp").read_text()
    for name in ("memory_report", "release_workspace", "host_offload"):
        assert f'"{name}"' in cuda, f"the CUDA binding no longer has {name}: update the capability matrix"
    for name in ("memory_report", "release_workspace", "host_offload", "host_offload_active", "tile_host_keep",
                 "wait_stream", "record_stream"):
        assert f'"{name}"' in hip, f"the HIP binding no longer has {name}: update the capability matrix"
    assert "`host_offload`" in cap.feature("memory")["cells"]["hip"]["note"]
    assert "TM_CUDA_ALLOCATOR" in (ROOT / "python/turbomace/_cuda_alloc.py").read_text()


def test_page_names_the_version():
    import turbomace

    assert turbomace.__version__ in cap.version_line()
    assert cap.render_markdown().startswith(cap.version_line() + "\n")


def test_page_embeds_the_rendered_tables():
    text = PAGE.read_text()
    assert text.count(BEGIN) == 1 and text.count(END) == 1
    block = text.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n") + "\n"
    assert block == cap.render_markdown(), (
        "docs/reference/capabilities.md is out of date: run `python -m turbomace._capabilities` and paste the "
        "tables between the markers")


def test_page_is_linked_from_the_reference_index_and_the_readme():
    # Standalone Markdown links in the index also generate the Sphinx navigation.
    assert re.search(r"^- \[[^\]]+\]\(capabilities\.md\)$", (ROOT / "docs/reference/index.md").read_text(), re.M)
    assert "turbomace.readthedocs.io/en/latest/reference/capabilities.html" in (ROOT / "README.md").read_text()
