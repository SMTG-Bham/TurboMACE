"""fp64 receiver kernels that do not fit one channel per thread (recv_cpt, recv_wide).

The fp64 auto rule gives the NVRTC receiver pass one channel per thread, so a block has C threads (rounded up to a
power of two). With 257-512 channels and more than 128 registers per thread that exceeds the 64K registers of a block
and the launch failed (MACE-POLAR-1: 512 threads x 134 registers, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). Such a layer is
now compiled again with two channels per thread, giving results that agree with TM_RECV_CPT=2 and with the CPU engine.
Where two channels per thread still do not fit (MACE-OMOL-0 extra large, 1024 channels: 512 threads x 164-226
registers), a layer whose C is a multiple of 128 is compiled once more with four (recv_wider), and the generic
receiver (TM_JIT=0) runs in narrower blocks whose threads loop over channels. A layer with neither form (257-512
channels that are not a multiple of 64) runs on the generic kernels where its receiver kernels do not fit (#840).
Spline and materialised (exact radial) weights. Each run is a fresh process (the switches are read once).
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

device = sys.argv[2]
model = make_model(hidden=sys.argv[3], max_ell=3, correlation=2, num_interactions=2, seed=4)
prog = export_model(model)
out = {}
for radial in ("", "exact"):
    kw = dict(radial="exact") if radial else {}
    tm = load(prog, device=device, precision="fp64", **kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g).items():
        out[f"{radial or 'spline'}/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


def _run(tmp_path, device, env_extra, hidden="512x0e+512x1o"):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{device}_{tag}_{hidden.split('x')[0]}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_RECV_CPT", "TM_CONV_SPLIT", "TM_DEBUG", "TM_JIT", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    result = run_python(SCRIPT, path, device, hidden, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def test_fp64_receiver_falls_back_to_two_channels(tmp_path):
    _cuda()
    got, err = _run(tmp_path, "cuda", {"TM_DEBUG": "1"})
    assert "receiver kernels do not fit" in err
    # TM_RECV_CPT=2 widens every layer; the fallback only the ones that do not fit (here the exact-radial layer 1
    # receiver fits one channel per thread), so the summation order, and the last bit, can differ
    ref, _ = _run(tmp_path, "cuda", {"TM_RECV_CPT": "2"})
    assert got.keys() == ref.keys()
    for k in got:
        scale = max(1.0, float(np.abs(ref[k]).max()))
        assert np.abs(got[k] - ref[k]).max() <= 1e-12 * scale, k
    cpu, _ = _run(tmp_path, "cpu", {})
    for radial in ("spline", "exact"):
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = got[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
            scale = max(1.0, float(np.abs(b).max()))
            assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)


def test_fp64_receiver_without_a_wider_form_runs_the_generic_kernels(tmp_path):
    """257-512 channels that are not a multiple of 64 have neither the two- nor the four-channel form. Where such a
    layer's receiver kernels do not fit a block (300 channels on a B200: 512 threads x 252 registers), the layer runs
    on the generic kernels instead of failing its launch (#840), and agrees with the CPU engine."""
    _cuda()
    hidden = "300x0e+300x1o"
    got, err = _run(tmp_path, "cuda", {"TM_DEBUG": "1"}, hidden)
    cpu, _ = _run(tmp_path, "cpu", {}, hidden)
    assert got.keys() == cpu.keys()
    for radial in ("spline", "exact"):
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = got[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
            scale = max(1.0, float(np.abs(b).max()))
            assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)
    if "receiver kernels do not fit 512 threads per block: generic kernels" not in err:
        pytest.skip("the 300-channel receiver kernels fit one block on this GPU, so the fallback did not run "
                    "(the results were checked against the CPU engine)")


@pytest.mark.slow  # the 1024-channel CPU reference takes several minutes
def test_fp64_receiver_falls_back_to_four_channels(tmp_path):
    """The NVRTC receiver with four channels per thread, and the generic receiver (TM_JIT=0) in blocks narrower than
    the channel count (each thread loops over channels; a 1024-thread block does not fit an SM), against the CPU."""
    _cuda()
    hidden = "1024x0e+1024x1o"
    got, err = _run(tmp_path, "cuda", {"TM_DEBUG": "1"}, hidden)
    assert "four channels per thread" in err
    generic, err = _run(tmp_path, "cuda", {"TM_DEBUG": "1", "TM_JIT": "0", "TM_GRAPH": "0"}, hidden)
    assert "generic receiver blocks of 1024 threads do not fit an SM" in err
    cpu, _ = _run(tmp_path, "cpu", {}, hidden)
    for res in (got, generic):
        assert res.keys() == cpu.keys()
        for radial in ("spline", "exact"):
            for k in ("energy", "forces", "dE_dstrain"):
                a, b = res[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
                scale = max(1.0, float(np.abs(b).max()))
                assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)
