"""The compiled committee mean (#791) on CUDA: against the members evaluated one by one on CUDA, in fp64 and fp32,
for the heads of a multi-head model and a synthetic committee with a shared ZBL term (a wider readout than the
fused readout tail takes: the unfused path must give the same mean), with and without CUDA-graph replay."""

import dataclasses

import numpy as np
import pytest

from support.devices import requires_cuda
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load, next_graph_version
from turbomace.committee import mean_program
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.cuda, requires_cuda]

_TESTS = __import__("pathlib").Path(__file__).resolve().parents[2]


def _perturbed(program, seed):
    import sys

    sys.path.insert(0, str(_TESTS / "interfaces"))
    from test_committee_mean import _perturbed as perturbed

    return perturbed(program, seed)


@pytest.fixture(scope="module")
def committees():
    kw = VARIANTS["bias_readout_multihead"]
    heads = [export_model(make_model(**kw), head=h) for h in kw["heads"]]
    zbl = export_model(make_model(seed=3, **VARIANTS["agnesi_zbl"]))
    return {"heads": heads, "zbl8": [_perturbed(zbl, s) for s in range(8)]}


@pytest.mark.parametrize("name", ["heads", "zbl8"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_compiled_mean_on_cuda(committees, name, precision):
    members = committees[name]
    merged = load(mean_program(members), device="cuda", precision=precision)
    models = [load(p, device="cuda", precision=precision) for p in members]
    rng = np.random.default_rng(0)
    structures = []
    for i, at in enumerate(sample_structures()):
        at = at.copy()
        at.rattle(0.03, seed=i)
        structures.append(at)
    g, cells, pbcs = build_graph(structures, merged.r_max, merged.species_of)
    rtol = 1e-11 if precision == "fp64" else 3e-5
    for step in range(3):  # direct, then graph capture and replay
        if step == 2:
            g = dataclasses.replace(g, positions=g.positions + 1e-3 * rng.standard_normal(g.positions.shape))
        g = dataclasses.replace(g, version=next_graph_version())
        r = merged.compute_graph(g, forces=True, virial=True, cells=cells, pbc=pbcs, node_energy=True)
        rs = [m.compute_graph(g, forces=True, virial=True, cells=cells, pbc=pbcs, node_energy=True) for m in models]
        for k in ("energy", "forces", "dE_dstrain", "node_energy"):
            ref = np.mean([np.asarray(x[k], dtype=np.float64) for x in rs], axis=0)
            scale = max(1.0, float(np.abs(ref).max()))
            assert float(np.abs(np.asarray(r[k], dtype=np.float64) - ref).max()) <= rtol * scale, (k, step)
