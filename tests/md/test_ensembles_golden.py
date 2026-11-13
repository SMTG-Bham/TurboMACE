"""Historical trajectory parity and exact same-environment reproducibility.

The fixtures were recorded with the code before the classes (``tests/fixtures/ensembles_golden/record.py``, which
lists the old arguments of every case); the inputs are in ``golden_cases``. The FIRE variants, changed in #45, are
compared with ``relax_45.npz`` (``record_45.py``) instead. Cross-environment
recordings admit FP64 roundoff; repeated runs remain exactly equal.
"""

import os

import numpy as np
import pytest
import torch

from support.golden_cases import (
    MD_CASES, RELAX_CASES, assert_record_matches as _compare,
    md_record, md_structures, relax_record, relax_structures,
)
from support.relax_helpers import LJModel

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
        "npt_langevin_iso_hash": dict(ensemble=NPT(Langevin(0.02), CRescale(pressure=0.05, **baro)), noise="hash"),
        "npt_bussi_iso_torch": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, **baro))),
        "npt_bussi_iso_hash": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, **baro)), noise="hash"),
        "npt_bussi_aniso_torch": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, anisotropic=True, **baro))),
        "npt_bussi_aniso_hash": dict(ensemble=NPT(Bussi(50.0), CRescale(pressure=0.05, anisotropic=True, **baro)),
                                     noise="hash"),
        "npt_langevin_aniso_torch": dict(ensemble=NPT(Langevin(0.02),
                                                      CRescale(pressure=-0.02, anisotropic=True, **baro))),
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


@pytest.mark.parametrize("name", sorted(MD_CASES))
def test_md_matches_recording_and_repeats_exactly(name):
    from turbomace.md import MD

    ref = np.load(os.path.join(HERE, "md.npz"))
    res = MD._run_with_options(md_structures(), LJModel(), **MD_CASES[name], **_md_new()[name])
    _compare(md_record(name, res), ref, name)
    repeated = MD._run_with_options(md_structures(), LJModel(), **MD_CASES[name], **_md_new()[name])
    _compare(md_record(name, repeated), md_record(name, res), name, exact=True)
    for r in res:  # no extended variables: the logged conserved quantity is E + K (#45)
        assert np.array_equal(r.log["conserved"], r.log["energy"] + r.log["kinetic"], equal_nan=True)


# FIRE, FIRE 2.0 and ABC-FIRE were brought in line with Algorithms 1 and 2 of Guenole et al. (2020) in #45 (N(P>0)
# counts the current step; FIRE 2.0's initial delay, first iteration and dt_min rule), so they no longer follow the
# recorded string API: their cases are replayed against relax_45.npz, recorded with the classes of #45
# (fixtures/ensembles_golden/record_45.py). Their minima and step counts are also checked against ASE in
# test_relax.py and the rules in test_relax_cellaware.py.
CHANGED_IN_45 = ("fire_", "fire2_", "abc_fire_")


@pytest.mark.parametrize("name", sorted(RELAX_CASES))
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


@pytest.mark.parametrize("change", ["step_count", "status", "missing_key", "extra_key", "shape", "dtype",
                                   "unexpected_nan", "energy_error", "force_error"])
def test_recorded_trajectory_comparison_rejects_regressions(change):
    """Roundoff allowance must not hide changed trajectories or result contracts."""
    ref = {"case.0.energy": np.array([-0.3]), "case.0.forces": np.array([[0.0, 0.01, -0.01]]),
           "case.0.steps": np.array([25]), "case.0.flags": np.array([False, False])}
    got = {key: value.copy() for key, value in ref.items()}
    if change == "step_count":
        got["case.0.steps"][0] += 1
    elif change == "status":
        got["case.0.flags"][0] = True
    elif change == "missing_key":
        del got["case.0.energy"]
    elif change == "extra_key":
        got["case.0.extra"] = np.array([0])
    elif change == "shape":
        got["case.0.forces"] = got["case.0.forces"].reshape(3)
    elif change == "dtype":
        got["case.0.energy"] = got["case.0.energy"].astype(np.float32)
    elif change == "unexpected_nan":
        got["case.0.energy"][0] = np.nan
    elif change == "energy_error":
        got["case.0.energy"][0] += 1e-9
    elif change == "force_error":
        got["case.0.forces"][0, 0] += 1e-9
    with pytest.raises(AssertionError):
        _compare(got, ref, "case")


def test_same_environment_comparison_rejects_one_bit_of_roundoff():
    ref = {"case.0.energy": np.array([-0.3])}
    got = {"case.0.energy": np.nextafter(ref["case.0.energy"], 0.0)}
    _compare(got, ref, "case")  # valid for a historical cross-environment recording
    with pytest.raises(AssertionError):
        _compare(got, ref, "case", exact=True)
