"""The CUDA engines' device allocator (#501): with ``set_cuda_allocator("torch")`` (or ``TM_CUDA_ALLOCATOR=torch``) the
engines' buffers come from PyTorch's caching allocator and go back to it; results are the same bits as with
cudaMalloc, and buffers allocated before a switch go back to the allocator they came from."""

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

_SCRIPT = r"""
import gc, sys
import numpy as np
import torch
sys.path.insert(0, "tests")
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load, set_cuda_allocator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

prog = export_model(make_model(**VARIANTS["three_layers"]))
mode = sys.argv[2]
torch.cuda.init()
base = torch.cuda.memory_allocated()
out = {}
for precision in ("fp64", "fp32"):
    tm = load(prog, device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
    for rows in (0, 7):
        tm.engine.tile_rows = rows
        res = tm.compute_graph(g, node_energy=True)
        for k, v in res.items():
            out[f"{precision}/{rows}/{k}"] = np.asarray(v)
    held = torch.cuda.memory_allocated() - base
    if mode == "torch":
        assert held > 1 << 20, held  # the engine's buffers are in torch's pool
        before = torch.cuda.memory_allocated()
        tm.engine.release_workspace()
        assert torch.cuda.memory_allocated() < before  # given back to it
        set_cuda_allocator("cuda")  # buffers allocated from now on: cudaMalloc; the held ones still go back to torch
        tm.compute_graph(g, node_energy=True)
        set_cuda_allocator("torch")
    else:
        assert held < 1 << 20, held  # cudaMalloc: torch sees none of it
    del tm
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - base < 1 << 20, torch.cuda.memory_allocated() - base  # all given back
np.savez(sys.argv[1], **out)
"""


def _run(tmp_path, mode, overrides):
    from support.process_helpers import ROOT, python_env, run_python

    path = tmp_path / f"{mode}.npz"
    run_python(_SCRIPT, path, mode, cwd=ROOT, env=python_env(overrides, remove=("TM_CUDA_ALLOCATOR",)), timeout=900)
    return dict(np.load(path))


def test_torch_allocator_gives_the_same_bits(tmp_path):
    skip_unless_cuda()
    ref = _run(tmp_path, "cuda", {})
    alt = _run(tmp_path, "torch", {"TM_CUDA_ALLOCATOR": "torch"})
    assert ref.keys() == alt.keys()
    for k in ref:
        assert np.array_equal(ref[k], alt[k]), k


def test_allocator_names_are_checked():
    skip_unless_cuda()
    from turbomace import set_cuda_allocator

    with pytest.raises(ValueError):
        set_cuda_allocator("malloc")
