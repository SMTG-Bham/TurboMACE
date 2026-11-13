"""Item 7: the Intel Gaudi2 backend (device="hpu", float32) qualified on the card (#163).

Parity of every synthetic variant the backend runs against the fp64 CPU engine, a 10 ps NVE run, and a relaxation
to 1e-3 eV/A. Skipped without a Gaudi card and the runtime (Sol: a gaudi allocation, bench/gaudi/build.sh). The
achieved values go to the qualification table like every other item.
"""

import os
import re

import numpy as np
import pytest

pytestmark = [
    pytest.mark.gaudi,
    pytest.mark.skipif(not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")),
                       reason="no Gaudi card assigned"),
]

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
FIX = os.environ.get("TM_GAUDI_FIXTURES", os.path.join(ROOT, "build", "gaudi", "fixtures"))


def _runtime_or_skip():
    from turbomace.gaudi.runtime import lib_dir

    if not os.path.exists(os.path.join(lib_dir(), "libtm_gaudi_rt.so")):
        pytest.skip("Gaudi runtime not built (bench/gaudi/build.sh)")


def _mp0():
    path = os.path.join(FIX, "mp0_medium.tmace")
    if not os.path.exists(path):
        pytest.skip("no MP-0 medium fixture (python -m bench.gaudi_fixtures)")
    return path


def _variants():
    from support.model_cases import VARIANTS

    return sorted(VARIANTS)


@pytest.mark.parametrize("name", _variants())
def test_hpu_variant_parity(name, qual):
    """Every synthetic variant the backend accepts, widened to 64 channels, against the fp64 CPU engine; the
    criterion is the larger of the fp32 targets and 3x the CPU fp32 engine's own error (random weights can be far
    more float32-sensitive than trained models)."""
    _runtime_or_skip()
    import turbomace as tm
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model
    from turbomace.gaudi.model import GaudiModel, check_program

    kw = dict(VARIANTS[name])
    kw["hidden"] = re.sub(r"\d+x", "64x", kw.get("hidden", "16x0e+16x1o"))
    prog = export_model(make_model(**kw), head=(kw.get("heads") or [None])[0])
    why = check_program(prog)
    if why:
        qual.note("7 hpu parity", f"{name} not run: {'; '.join(why)}", 0.0)
        pytest.skip("; ".join(why))
    cpu, cpu32, g = tm.load(prog, device="cpu"), tm.load(prog, device="cpu", precision="fp32"), GaudiModel(prog)
    de = df = te = tf = 0.0
    for at in sample_structures():
        r, c, d = g.compute(at), cpu.compute(at), cpu32.compute(at)
        n = len(at)
        de = max(de, abs(r["energy"] - c["energy"]) / n)
        df = max(df, np.abs(r["forces"] - c["forces"]).max())
        te = max(te, 2e-5, 3 * abs(d["energy"] - c["energy"]) / n, 1e-5 * abs(c["energy"]) / n)
        tf = max(tf, 2e-4, 3 * np.abs(d["forces"] - c["forces"]).max(), 1e-5 * np.abs(c["forces"]).max())
    qual.check("7 hpu parity", f"{name} energy", de, te, "eV/atom")
    qual.check("7 hpu parity", f"{name} forces", df, tf, "eV/A")


@pytest.mark.slow
def test_hpu_nve_10ps(qual):
    """MACE-MP-0 medium, 864 atoms, NVE for 10 ps at 1 fs with turbomace.md on the card: drift of the conserved
    energy below 1e-3 meV/atom/ps and its fluctuation below 0.05 meV/atom."""
    _runtime_or_skip()
    from ase import Atoms
    from turbomace.gaudi import GaudiModel
    from turbomace.md import MD, NVE

    g = GaudiModel(_mp0())
    z = np.load(os.path.join(FIX, "mp0_864.npz"))
    at = Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])
    steps, dt, every = 10000, 1.0, 20
    run = MD(g, ensemble=NVE(), timestep=dt, seed=7, log_interval=every).run([at], temperature=300, steps=steps)[0]
    assert not run.failed
    c = np.asarray(run.log["conserved"])
    t_ps = np.arange(len(c)) * every * dt / 1000
    slope = np.polyfit(t_ps, c, 1)[0] / len(at) * 1e3
    fluct = c.std() / len(at) * 1e3
    qual.note("7 hpu nve", "MP-0 medium 864 atoms 10 ps: fluctuation", fluct, "meV/atom")
    qual.check("7 hpu nve", "MP-0 medium 864 atoms 10 ps |drift|", abs(slope), 1e-3, "meV/atom/ps")
    qual.check("7 hpu nve", "MP-0 medium 864 atoms 10 ps fluctuation", fluct, 0.05, "meV/atom")


@pytest.mark.slow
def test_hpu_relax_to_1e3(qual):
    """turbomace.relax (FIRE, fixed cell) on the card to fmax 1e-3 eV/A from the rattled 108-atom fixture: converges,
    and the relaxed energy agrees with the fp64 CPU engine's relaxation within 2e-5 eV/atom."""
    _runtime_or_skip()
    import turbomace as tm
    from ase import Atoms
    from turbomace.gaudi import GaudiModel
    from turbomace.relax import NoCell, Relaxation

    z = np.load(os.path.join(FIX, "mp0_ops_108.npz"))
    at = Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])
    at.rattle(0.05, seed=4)
    g, cpu = GaudiModel(_mp0()), tm.load(_mp0(), device="cpu")
    out = [Relaxation(m, cell=NoCell()).run([at.copy()], fmax=1e-3, steps=3000)[0] for m in (g, cpu)]
    assert out[0].converged, "the card's relaxation did not reach fmax 1e-3 eV/A"
    fmax = np.linalg.norm(cpu.compute(out[0].atoms)["forces"], axis=1).max()
    qual.note("7 hpu relax", "108 atoms FIRE steps (card / CPU fp64)", out[0].steps)
    qual.check("7 hpu relax", "108 atoms: fp64 fmax at the card's minimum", fmax, 2e-3, "eV/A")
    qual.check("7 hpu relax", "108 atoms: relaxed energy vs CPU fp64",
               abs(out[0].energy - out[1].energy) / len(at), 2e-5, "eV/atom")
