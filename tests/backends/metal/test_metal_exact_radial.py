"""Exact radial MLP on Metal (#391): ``radial="exact"`` and the fallback when the spline tables exceed the budget.

The Metal engine evaluates the radial MLP per edge in float32 on the GPU (value and d/dr in forward mode) and hands
the convolutions and edge_sum per-edge rows they read like spline rows, so the model-specialised and the generic
convolution kernels, both entry paths (host arrays and resident MPS tensors) and every radial variant (Bessel /
Gaussian / Chebyshev bases, Agnesi / Soft transforms, element-pair inputs, LayerNorm, tanh(x^2) post-processing,
cutoff on the output, density normalisation through edge_sum, attention blocks) must agree with the CPU float32
exact engine, and with mace-torch, to the float32 tolerances of the Metal spline tests.
"""

import warnings

import numpy as np
import pytest

from support.model_cases import VARIANTS, engine_on_oracle_graph
from support.devices import requires_metal
from support.tolerances import FP32_CONTRACT
from turbomace import Graph, TurboMACEWarning, load

torch = pytest.importorskip("torch")
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")

pytestmark = [pytest.mark.metal,
              requires_metal]

TOL = dict(zip(("energy", "forces", "stress"), FP32_CONTRACT))  # as test_metal_matches_mace, relative above 1


def errors(ref, r, batch, stress_frames=slice(None)):
    """Per-atom energy, force and stress errors, relative to the reference where it exceeds 1."""
    n = np.bincount(batch)
    out = {"energy": np.abs((ref["energy"] - r["energy"]) / n).max() / max(1.0, np.abs(ref["energy"] / n).max())}
    out["forces"] = np.abs(ref["forces"] - r["forces"]).max() / max(1.0, np.abs(ref["forces"]).max())
    s_ref, s_r = ref["stress"][stress_frames], r["stress"][stress_frames]
    out["stress"] = np.abs(s_ref - s_r).max() / max(1.0, np.abs(s_ref).max())
    return out


def assert_close(ref, r, batch, scale=1.0, stress_frames=slice(None)):
    err = errors(ref, r, batch, stress_frames)
    assert all(err[k] < scale * TOL[k] for k in TOL), err


def metal_exact(prog):
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)  # radial="exact" is a choice: no notice
        return load(prog, device="metal", precision="fp32", radial="exact")


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_metal_exact_matches_cpu_fp32_exact_and_mace(name, variant_cases):
    for prog, o in variant_cases(name, reference_forces=True):
        cpu = engine_on_oracle_graph(load(prog, precision="fp32", radial="exact"), o)
        tm = metal_exact(prog)
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            r = engine_on_oracle_graph(tm, o)
        assert tm.notices == [] and tm.spline_error == 0
        assert_close(cpu, r, o["batch"])
        # against mace-torch the stress of the periodic structures only, as model_cases.check: mace-torch gives the
        # open molecule (the third sample structure) zero stress, the engines (CPU fp64 too) its dE/dstrain / volume
        assert_close(o, r, o["batch"], stress_frames=slice(0, 2))


@pytest.mark.parametrize("name", ["nonlinear", "density", "att_mixed"])
def test_metal_exact_generic_conv_kernels(name, variant_cases, monkeypatch):
    """TM_JIT=0: the generic convolution kernels read the per-edge rows too; small chunks of the MLP agree."""
    prog, o = variant_cases(name)[0]
    cpu = engine_on_oracle_graph(load(prog, precision="fp32", radial="exact"), o)
    monkeypatch.setenv("TM_JIT", "0")
    monkeypatch.setenv("TM_REX_CHUNK", "7")  # several chunks with a short last one
    assert_close(cpu, engine_on_oracle_graph(metal_exact(prog), o), o["batch"])


def test_metal_exact_is_deterministic(variant_cases):
    prog, o = variant_cases("nonlinear")[0]
    tm = metal_exact(prog)
    a = engine_on_oracle_graph(tm, o, version=3)
    b = engine_on_oracle_graph(tm, o, version=3)
    c = engine_on_oracle_graph(metal_exact(prog), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k]), k


def test_metal_spline_budget_falls_back_to_exact_with_a_notice(variant_cases):
    prog, o = variant_cases("nonlinear")[0]
    tm = load(prog, device="metal", precision="fp32", spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    msg = str(rec[0].message)  # the CPU's cost figure is replaced by the Metal one
    assert "on the CPU" not in msg and "KB per edge" in msg and "set_options" in msg, msg
    with warnings.catch_warnings():  # the same notice is not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        again = engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(metal_exact(prog), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(res[k], exact[k]) and np.array_equal(again[k], exact[k]), k
    # raising the budget switches back to the tables, and a one-byte budget to the exact MLP again
    tm.engine.set_options(True, tm.spline_tol, 1 << 30)
    sp = engine_on_oracle_graph(tm, o, version=3)
    ref = engine_on_oracle_graph(load(prog, device="metal", precision="fp32"), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(sp[k], ref[k]), k
    tm.engine.set_options(True, tm.spline_tol, 1)
    back = engine_on_oracle_graph(tm, o, version=4)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(back[k], exact[k]), k


def brute_graph(o, cutoff):
    """All pairs of each (non-periodic) system within ``cutoff``: with cutoff > r_max some edges are inactive."""
    pos, batch = o["positions"], o["batch"]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    snd, rcv = np.nonzero((d < cutoff) & (batch[:, None] == batch[None]) & ~np.eye(len(pos), dtype=bool))
    return Graph(positions=pos, species=o["species"].astype(np.int32), system=batch.astype(np.int32),
                 sender=snd.astype(np.int32), receiver=rcv.astype(np.int32), shifts=np.zeros((len(snd), 3)),
                 n_systems=o["n_systems"]), d[snd, rcv]


@pytest.mark.parametrize("name", ["nonlinear", "no_apply_cutoff"])
def test_metal_exact_edges_beyond_the_cutoff_and_no_edges(name, variant_cases):
    """Edges past r_max (a skin) contribute nothing, as on the CPU; a graph without edges works."""
    prog, o = variant_cases(name)[0]
    o = dict(o, cell=np.zeros_like(o["cell"]))  # the brute-force graph is not periodic
    cpu, tm = load(prog, precision="fp32", radial="exact"), metal_exact(prog)
    g, r = brute_graph(o, tm.r_max + 1.5)
    assert (r >= tm.r_max).any() and (r < tm.r_max).any()
    a, b = cpu.compute_graph(g), tm.compute_graph(g)
    assert_close(dict(a, stress=a["dE_dstrain"]), dict(b, stress=b["dE_dstrain"]), o["batch"])
    g0, _ = brute_graph(o, 0.1)
    assert g0.sender.size == 0
    a, b = cpu.compute_graph(g0), tm.compute_graph(g0)
    assert_close(dict(a, stress=a["dE_dstrain"]), dict(b, stress=b["dE_dstrain"]), o["batch"])
    assert np.abs(b["forces"]).max() == 0


def mps_graph(o):
    snd, rcv = o["edge_index"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], o["cell"][o["batch"][snd]])
    dev = torch.device("mps")
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(dtype=dt, device=dev)  # noqa: E731
    return dict(positions=t(o["positions"], torch.float32), species=t(o["species"], torch.int32),
                system=t(o["batch"], torch.int32), sender=t(snd, torch.int32),
                receiver=t(rcv, torch.int32), shifts=t(shifts, torch.float32), n_systems=o["n_systems"])


@mps
@pytest.mark.parametrize("name", ["nonlinear", "agnesi_zbl"])
def test_metal_exact_mps_tensors_match_cpu_fp32_exact(name, variant_cases):
    """The resident-tensor path (geometry on the GPU, no host location of the edges) gives the same result."""
    prog, o = variant_cases(name)[0]
    cpu = engine_on_oracle_graph(load(prog, precision="fp32", radial="exact"), o)
    res = metal_exact(prog).compute_torch(**mps_graph(o), version=-1)
    vol = np.abs(np.linalg.det(o["cell"]))
    r = {"energy": res["energy"].cpu().double().numpy(), "forces": res["forces"].cpu().double().numpy(),
         "stress": res["dE_dstrain"].cpu().double().numpy() / vol[:, None, None]}
    assert_close(cpu, r, o["batch"], scale=2.5)  # float32 geometry: as test_metal_mps_tensors_match_mace
