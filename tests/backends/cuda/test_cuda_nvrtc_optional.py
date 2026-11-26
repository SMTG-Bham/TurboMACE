"""libnvrtc is an optional run-time dependency of the CUDA backend (#501): it is loaded with dlopen, the extension does
not link it, and without it the engine runs its generic kernels, giving the same bits as ``TM_JIT=0``."""

import shutil
import subprocess

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

_SCRIPT = r"""
import sys
import numpy as np
sys.path.insert(0, "tests")
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name in ("three_layers", "att"):
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, device="cuda", precision=precision)
        g, _, _ = build_graph(sample_structures() * 3, tm.r_max, tm.species_of)
        for rows in (0, 7):  # untiled and tiled
            tm.engine.tile_rows = rows
            res = tm.compute_graph(g, node_energy=True)
            for k, v in res.items():
                out[f"{name}/{precision}/{rows}/{k}"] = np.asarray(v)
np.savez(sys.argv[1], **out)
"""


def _run(tmp_path, tag, overrides):
    from support.process_helpers import ROOT, python_env, run_python

    path = tmp_path / f"{tag}.npz"
    res = run_python(_SCRIPT, path, cwd=ROOT, env=python_env(overrides), timeout=900)
    return dict(np.load(path)), res.stderr


def test_without_libnvrtc_the_generic_kernels_give_the_same_bits(tmp_path):
    skip_unless_cuda()
    gen, _ = _run(tmp_path, "gen", {"TM_JIT": "0", "TM_KERNEL_CACHE": "0"})
    none, err_none = _run(tmp_path, "none", {"TM_NVRTC_LIBRARY": "none", "TM_KERNEL_CACHE": "0"})
    missing, err_missing = _run(tmp_path, "missing", {"TM_NVRTC_LIBRARY": str(tmp_path / "libnvrtc.so.0"),
                                                      "TM_KERNEL_CACHE": "0"})
    jit, _ = _run(tmp_path, "jit", {"TM_KERNEL_CACHE": "0"})
    assert gen.keys() == none.keys() == missing.keys() == jit.keys()
    for k in gen:
        assert np.array_equal(none[k], gen[k]), k
        assert np.array_equal(missing[k], gen[k]), k
        tol = 1e-12 if "/fp64/" in k else 1e-4  # the JIT kernels (as test_cuda_owned_graph)
        assert np.abs(jit[k] - gen[k]).max() / (np.abs(gen[k]).max() + 1e-30) < tol, k
    assert "libnvrtc could not be loaded" in err_missing, err_missing[-2000:]
    assert "libnvrtc could not be loaded" not in err_none  # "none": asked for, so no notice


def test_extension_does_not_link_libnvrtc():
    skip_unless_cuda()
    import turbomace._core as core

    readelf = shutil.which("readelf") or shutil.which("objdump")
    if readelf is None:
        pytest.skip("needs readelf or objdump")
    args = [readelf, "-d", core.__file__] if readelf.endswith("readelf") else [readelf, "-p", core.__file__]
    needed = [line for line in subprocess.run(args, capture_output=True, text=True, check=True).stdout.splitlines()
              if "NEEDED" in line]
    assert needed and not any("nvrtc" in line for line in needed), needed
