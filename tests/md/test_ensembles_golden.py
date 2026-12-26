"""Historical trajectory parity and exact same-environment reproducibility.

The fixtures were recorded with the code before the classes (``tests/fixtures/ensembles_golden/record.py``, which
lists the old arguments of every case); the inputs are in ``golden_cases``. The FIRE variants, which were later changed to follow the published algorithms, are
compared with ``relax_45.npz`` (``record_45.py``) instead, and the full-cell barostat, corrected later, with
``md_aniso.npz`` (``record_aniso.py``). Cross-environment
recordings admit FP64 roundoff; repeated runs remain exactly equal (the md repeat runs in speculative chunks,
``TM_MD_SYNC=8``, against one sync per step). A subset of the recorded cases is replayed (``MD_NAMES``,
``RELAX_NAMES``): every thermostat, barostat mode and noise source pairing, and every optimiser with and without
a cell.
"""

import os

import numpy as np
import pytest
import torch

from support.golden_cases import (
    MD_CASES, RELAX_CASES, assert_record_matches as _compare,
    md_record, md_structures, relax_record, relax_structures,
)
from support.relax_helpers import LJCalculator, LJModel

torch.set_default_dtype(torch.float64)
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "ensembles_golden")


def _md_new():
    from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin

    baro = dict(compressibility=0.3, tau=200.0)
    return {
        "nve": dict(ensemble=NVE()),
        "langevin_torch": dict(ensemble=NVT(Langevin(friction=0.02))),
        "langevin_hash": dict(ensemble=NVT(Langevin(friction=0.02)), noise="hash"),
        "langevin_nocom_torch": dict(ensemble=NVT(Langevin(friction=0.05)), fix_com=False),
        "bussi_torch": dict(ensemble=NVT(Bussi(tau=50.0))),
        "bussi_hash": dict(ensemble=NVT(Bussi(tau=50.0)), noise="hash"),
        "npt_langevin_iso_torch": dict(ensemble=NPT(Langevin(0.02), CRescale(pressure=0.05, **baro))),
        "npt_bussi_iso_hash": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, **baro)), noise="hash"),
        "npt_bussi_aniso_torch": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, anisotropic=True, **baro))),
        "npt_langevin_aniso_hash": dict(ensemble=NPT(Langevin(0.02),
                                                     CRescale(pressure=-0.02, anisotropic=True, **baro)), noise="hash"),
        "langevin_split_torch": dict(ensemble=NVT(Langevin(friction=0.02)), max_atoms=70),
        "bussi_split_hash": dict(ensemble=NVT(Bussi(tau=50.0)), noise="hash", max_systems=1),
    }


def _relax_new():
    from turbomace.relax import BFGS, FIRE, FIRE2, LBFGS, ExpCell, NoCell

    out = {}
    for name, opt in (("fire", FIRE()), ("fire2", FIRE2()), ("abc_fire", FIRE2(abc=True)), ("lbfgs", LBFGS()),
                      ("bfgs", BFGS())):
        out[f"{name}_fixed"] = dict(optimizer=opt, cell=NoCell())
        out[f"{name}_cell"] = dict(optimizer=opt, cell=ExpCell())
    out["lbfgs_cell_pressure"] = dict(optimizer=LBFGS(memory=5, maxstep=0.1), cell=ExpCell(pressure=0.01))
    out["fire_cell_kwargs"] = dict(optimizer=FIRE(dt=0.05, maxstep=0.1, n_min=3))  # ExpCell() is the default
    return out


MD_NAMES = sorted(_md_new())
RELAX_NAMES = ["abc_fire_fixed", "bfgs_cell", "fire2_cell", "fire_cell_kwargs", "fire_fixed", "lbfgs_cell_pressure",
               "lbfgs_fixed"]


@pytest.mark.parametrize("name", MD_NAMES)
def test_md_matches_recording_and_repeats_exactly(name, monkeypatch):
    from turbomace.md import MD

    def run(sync):
        monkeypatch.setenv("TM_MD_SYNC", str(sync))
        return MD._run_with_options(md_structures(), LJModel(), return_stats=True, **MD_CASES[name], **_md_new()[name])

    ref = np.load(os.path.join(HERE, "md_aniso.npz" if "_aniso_" in name else "md.npz"))
    if name.startswith("npt_"):
        # The historical calculator held the last kick, before CRescale
        # moved the cell. Check that energy in the log and use an independent
        # single-point evaluation on the recorded geometry for the readout.
        ref = {k: ref[k] for k in ref if k.startswith(name + ".")}
        for i, atoms in enumerate(md_structures()):
            key = f"{name}.{i}."
            np.testing.assert_array_equal(ref[key + "energy"], ref[key + "log_energy"][-1:])
            atoms.set_cell(ref[key + "cell"])
            atoms.positions = ref[key + "positions"]
            atoms.calc = LJCalculator()
            ref[key + "energy"] = np.array([atoms.get_potential_energy()])
            ref[key + "forces"] = atoms.get_forces()
            ref[key + "stress"] = atoms.get_stress()
    res, _ = run(1)
    _compare(md_record(name, res), ref, name)
    repeated, st = run(8)
    _compare(md_record(name, repeated), md_record(name, res), name, exact=True)
    assert st.host_syncs < st.steps
    for r, x in zip(res, repeated):  # no extended variables: the logged conserved quantity is E + K
        assert x.log.tobytes() == r.log.tobytes()
        assert np.array_equal(r.log["conserved"], r.log["energy"] + r.log["kinetic"], equal_nan=True)


# FIRE, FIRE 2.0 and ABC-FIRE were brought in line with Algorithms 1 and 2 of Guenole et al. (2020) (N(P>0)
# counts the current step; FIRE 2.0's initial delay, first iteration and dt_min rule), so they no longer follow the
# recorded string API: their cases are replayed against relax_45.npz, recorded with the changed classes
# (fixtures/ensembles_golden/record_45.py). Their minima and step counts are also checked against ASE in
# test_relax.py and the rules in test_relax_cellaware.py. The fire2_ cases were recorded again after FIRE 2.0 was changed to
# evaluate the forces after its half step back; the others are the first recordings of the changed classes.
CHANGED_IN_45 = ("fire_", "fire2_", "abc_fire_")


@pytest.mark.parametrize("name", RELAX_NAMES)
def test_relax_matches_recording_and_repeats_exactly(name):
    from turbomace.relax import NoCell, Relaxation

    fixture = "relax_45.npz" if name.startswith(CHANGED_IN_45) else "relax.npz"
    ref = np.load(os.path.join(HERE, fixture))
    kw = _relax_new()[name]
    res = Relaxation._run_with_options(relax_structures(not isinstance(kw.get("cell"), NoCell)), LJModel(), **RELAX_CASES[name], **kw)
    _compare(relax_record(name, res), ref, name)
    repeated = Relaxation._run_with_options(relax_structures(not isinstance(kw.get("cell"), NoCell)), LJModel(),
                                           **RELAX_CASES[name], **_relax_new()[name])
    _compare(relax_record(name, repeated), relax_record(name, res), name, exact=True)
