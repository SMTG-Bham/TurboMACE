"""A mace-torch checkpoint saved on a GPU exports to the same bytes as the model saved on the CPU (#621).

e3nn's code-generated modules rebuild themselves with ``torch.jit.load``, which ignores ``torch.load``'s
``map_location``: the checkpoint loaded split between the CPU and the GPU (device mismatch in the export) or,
with no GPU visible, did not load at all.
"""

import os
import subprocess
import sys

import pytest
import torch

from support.devices import requires_cuda
from support.helpers import make_model
from turbomace.export import export_model, export_model_file
from turbomace.export.checkpoint import _jit_load_on_cpu


def test_jit_load_defaults_to_cpu_and_keeps_explicit_location(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.jit, "load", lambda f, map_location=None, *a, **k: calls.append(map_location))
    with _jit_load_on_cpu(torch):
        torch.jit.load("buffer")
        torch.jit.load("buffer", map_location="cuda:1")
    assert calls == ["cpu", "cuda:1"]


def test_jit_load_restored_after_error():
    original = torch.jit.load
    with pytest.raises(RuntimeError, match="unpickling failed"), _jit_load_on_cpu(torch):
        assert torch.jit.load is not original
        raise RuntimeError("unpickling failed")
    assert torch.jit.load is original


@pytest.mark.cuda
@requires_cuda
def test_gpu_checkpoint_exports_like_cpu(tmp_path):
    model = make_model(heads=["a", "b"])
    assert any(getattr(m, "__codegen__", None) for m in model.modules())  # the e3nn TorchScript modules
    torch.save(model, tmp_path / "cpu.model")
    torch.save(model.to("cuda"), tmp_path / "gpu.model")
    export_model_file(tmp_path / "cpu.model", head="a").save(tmp_path / "cpu.tmace")
    reference = (tmp_path / "cpu.tmace").read_bytes()

    # GPU visible: the file loads on the CPU, code-generated modules included.
    export_model_file(tmp_path / "gpu.model", head="a").save(tmp_path / "gpu.tmace")
    assert (tmp_path / "gpu.tmace").read_bytes() == reference

    # A model passed in while on the GPU is moved to the CPU.
    on_gpu = torch.load(tmp_path / "cpu.model", weights_only=False).to("cuda")
    export_model(on_gpu, head="a").save(tmp_path / "in_memory.tmace")
    assert (tmp_path / "in_memory.tmace").read_bytes() == reference
    assert {t.device.type for t in on_gpu.state_dict().values()} == {"cpu"}

    # No GPU visible: the command line exports the GPU checkpoint in a fresh process.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    subprocess.run([sys.executable, "-m", "turbomace.export.cli", str(tmp_path / "gpu.model"),
                    "-o", str(tmp_path / "no_gpu.tmace"), "--head", "a"], env=env, check=True, capture_output=True)
    assert (tmp_path / "no_gpu.tmace").read_bytes() == reference
