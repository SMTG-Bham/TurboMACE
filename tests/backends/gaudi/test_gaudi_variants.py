"""Every synthetic architecture of tests/support/model_cases.py on the Gaudi card (#188).

The variants are widened to 64 channels (the kernels work on 64-lane channel blocks; narrower models wait for
#158). A variant that `check_program` accepts must match the fp64 CPU engine within the fp32 gates on the
sample structures; a variant it rejects must stay in REJECTED, so one that starts to pass is noticed.
"""

import os
import re

import numpy as np
import pytest

from turbomace.gaudi.runtime import lib_dir

from support.model_cases import VARIANTS

pytestmark = [
    pytest.mark.gaudi,
    pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                       reason="no Gaudi card assigned"),
    pytest.mark.skipif(not os.path.exists(os.path.join(lib_dir(), "libtm_gaudi_rt.so")),
                       reason="Gaudi runtime not built (bench/gaudi/build.sh)"),
]

TOL_E, TOL_F = 2e-5, 2e-4  # eV/atom, eV/A (G2 targets, fp32 on the card against the fp64 CPU engine)
# Random-weight models can be far more sensitive to float32 than trained ones (Agnesi: CPU fp32 engine 2.6e-4 eV/A;
# Chebyshev: |E| ~ 1e31 eV), so the gate is the larger of the targets and 3x the CPU fp32 engine's own error.
FP32_FACTOR = 3.0
# not supported yet, with the issue that adds each (the reasons come from check_program)
REJECTED = {
    "bias_readout_multihead": "#162",
    "nonlinear_mixed": "#162", "att": "edge_mlp (attention)", "att_mixed": "edge_mlp (attention)",
    "embedding": "#162", "embedding_density": "#162",
}


def _program(name, C=64):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    kw = dict(VARIANTS[name])
    kw["hidden"] = re.sub(r"\d+x", f"{C}x", kw.get("hidden", "16x0e+16x1o"))
    return export_model(make_model(**kw), head=(kw.get("heads") or [None])[0])


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant_on_card(name):
    import turbomace as tm
    from support.helpers import sample_structures
    from turbomace.gaudi.model import GaudiModel, check_program

    prog = _program(name)
    why = check_program(prog)
    if name in REJECTED:
        assert why, f"{name} is now accepted by check_program: test it and remove it from REJECTED"
        pytest.skip(f"not supported yet ({REJECTED[name]}): {'; '.join(why)}")
    assert not why, why
    cpu, cpu32, g = tm.load(prog, device="cpu"), tm.load(prog, device="cpu", precision="fp32"), GaudiModel(prog)
    for at in sample_structures():
        r, c, d = g.compute(at), cpu.compute(at), cpu32.compute(at)
        tol_e = max(TOL_E * len(at), FP32_FACTOR * abs(d["energy"] - c["energy"]), 1e-5 * abs(c["energy"]))
        tol_f = max(TOL_F, FP32_FACTOR * np.abs(d["forces"] - c["forces"]).max(), 1e-5 * np.abs(c["forces"]).max())
        assert abs(r["energy"] - c["energy"]) <= tol_e
        assert np.abs(r["forces"] - c["forces"]).max() <= tol_f
        if at.pbc.all():
            assert np.abs(r["stress"] - c["stress"]).max() <= max(TOL_E, FP32_FACTOR * np.abs(d["stress"] - c["stress"]).max())


def test_mp_family_combination():
    """Density blocks + Agnesi transform + ZBL, the ingredients of MPA-0, OMAT-0 and MP-0b3 (seed 1: a random
    model with sane energies; seed 0 reaches -1e9 eV, where only relative float32 agreement is meaningful)."""
    import turbomace as tm
    from support.helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.gaudi.model import GaudiModel, check_program

    prog = export_model(make_model(block="RealAgnosticDensityResidualInteractionBlock",
                                   first_block="RealAgnosticDensityInteractionBlock", distance_transform="Agnesi",
                                   pair_repulsion=True, hidden="64x0e+64x1o", seed=1))
    assert not check_program(prog)
    cpu, g = tm.load(prog, device="cpu"), GaudiModel(prog)
    for at in sample_structures():
        r, c = g.compute(at), cpu.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        if at.pbc.all():
            assert np.abs(r["stress"] - c["stress"]).max() < TOL_E


MH1 = os.environ.get("TM_MH1_TMACE", os.path.join(os.path.dirname(__file__), "..", "..", "..", "build", "gaudi", "inv",
                                                  "mh1.tmace"))


@pytest.mark.skipif(not os.path.exists(MH1), reason="no MACE-MH-1 export (TM_MH1_TMACE, turbomace-export with a head)")
def test_mace_mh1_on_card():
    """The trained MACE-MH-1 (Agnesi, pair inputs, density, ZBL, gates, 512-channel contractions) against the fp64
    CPU engine on a molecule on graphene, Ni and h-BN."""
    import turbomace as tm
    from ase.build import bulk, graphene, molecule
    from turbomace.gaudi.model import GaudiModel, check_program
    from turbomace.program import Program

    prog = Program.load(MH1)
    assert not check_program(prog)
    g, cpu = GaudiModel(prog), tm.load(prog, device="cpu")
    gr = graphene(a=2.46, vacuum=8.0) * (4, 4, 1)
    gr.pbc = True
    benz = molecule("C6H6")
    benz.translate(gr.get_center_of_mass() - benz.get_center_of_mass() + [0, 0, 3.4])
    ni = bulk("Ni", "fcc", a=3.52, cubic=True) * (2, 2, 2)
    ni.rattle(0.05, seed=1)
    hbn = graphene(formula="BN", a=2.50, vacuum=8.0) * (4, 4, 1)
    hbn.pbc = True
    hbn.rattle(0.03, seed=2)
    for at in (gr + benz, ni, hbn):
        r, c = g.compute(at), cpu.compute(at)
        assert abs(r["energy"] - c["energy"]) < TOL_E * len(at)
        assert np.abs(r["forces"] - c["forces"]).max() < TOL_F
        assert np.abs(r["stress"] - c["stress"]).max() < TOL_E
