"""Native OOM normalization preserves exception identity and optional dependencies."""

import re
from pathlib import Path

import pytest
import torch

from support.process_helpers import run_python
from turbomace import neighbors
from turbomace._memory import _is_oom


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), torch.cuda.OutOfMemoryError("allocation"),
                                  RuntimeError("invalid geometry")])
def test_neighbor_error_normalization(monkeypatch, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(neighbors, "_cuda_nl_search", fail)
    with pytest.raises(RuntimeError) as result:
        neighbors._cuda_nl_core(None, None, None, 1.0, None)
    if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" not in str(error):
        assert result.value is error
    else:
        assert isinstance(result.value, torch.cuda.OutOfMemoryError)
        assert result.value.__cause__ is error
        assert "neighbour list" in str(result.value)


def test_the_engines_allocation_errors_are_recognised():
    """Python sees the text of a native error, not its type: one without "out of memory" would end a run that can go on."""
    native = Path(__file__).resolve().parents[2] / "cpp/src/cuda"
    found = [text for path in sorted(native.iterdir()) if path.is_file()
             for text in re.findall(r'\bOutOfMemory\(\s*"([^"]*)"', path.read_text(encoding="utf-8"))]
    assert len(found) >= 4 and [text for text in found if not _is_oom(RuntimeError(text))] == []


def test_core_and_cpu_memory_policy_do_not_import_optional_torch():
    run_python('''
import sys
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("CPU core imported optional torch")
sys.meta_path.insert(0, NoTorch())
import turbomace
from turbomace import neighbors
from turbomace._memory import _auto_max_atoms
assert _auto_max_atoms(None, "cpu", object()) == 4096
''')
