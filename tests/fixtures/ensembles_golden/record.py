"""Record the golden md/relax trajectories of the string/keyword API (before #48).

Run once with the code before the ensemble classes (commit 3b5e492) from the repository root:

    PYTHONPATH=tests python tests/fixtures/ensembles_golden/record.py

It writes ``md.npz`` and ``relax.npz`` next to this file. ``tests/md/test_ensembles_golden.py`` replays a subset of
the cases (``MD_NAMES``, ``RELAX_NAMES``) with the classes that replaced the strings (portable FP64 agreement with the recordings, exact repeated runs;
see README.md). The case names are shared; the
old arguments of each case are kept here as the record of what was run.
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # tests/

from support.golden_cases import MD_CASES, RELAX_CASES, md_structures, relax_structures  # noqa: E402
from support.relax_helpers import LJModel  # noqa: E402

torch.set_default_dtype(torch.float64)

# the arguments of the string API for every case name of golden_cases
OLD_MD = {
    "nve": dict(ensemble="nve"),
    "langevin_torch": dict(ensemble="nvt_langevin", friction=0.02),
    "langevin_hash": dict(ensemble="nvt_langevin", friction=0.02, noise="hash"),
    "langevin_nocom_torch": dict(ensemble="nvt_langevin", friction=0.05, fix_com=False),
    "bussi_torch": dict(ensemble="nvt_bussi", tau=50.0),
    "bussi_hash": dict(ensemble="nvt_bussi", tau=50.0, noise="hash"),
    "npt_langevin_iso_torch": dict(ensemble="npt_langevin", friction=0.02, pressure=0.05, compressibility=0.3,
                                   tau_p=200.0),
    "npt_langevin_iso_hash": dict(ensemble="npt_langevin", friction=0.02, pressure=0.05, compressibility=0.3,
                                  tau_p=200.0, noise="hash"),
    "npt_bussi_iso_torch": dict(ensemble="npt_bussi", tau=50.0, pressure=0.05, compressibility=0.3, tau_p=200.0),
    "npt_bussi_iso_hash": dict(ensemble="npt_bussi", tau=50.0, pressure=0.05, compressibility=0.3, tau_p=200.0,
                               noise="hash"),
    "npt_bussi_aniso_torch": dict(ensemble="npt_bussi", tau=50.0, pressure=0.05, compressibility=0.3, tau_p=200.0,
                                  barostat="anisotropic"),
    "npt_bussi_aniso_hash": dict(ensemble="npt_bussi", tau=50.0, pressure=0.05, compressibility=0.3, tau_p=200.0,
                                 barostat="anisotropic", noise="hash"),
    "npt_langevin_aniso_torch": dict(ensemble="npt_langevin", friction=0.02, pressure=-0.02, compressibility=0.3,
                                     tau_p=200.0, barostat="anisotropic"),
    "npt_langevin_aniso_hash": dict(ensemble="npt_langevin", friction=0.02, pressure=-0.02, compressibility=0.3,
                                    tau_p=200.0, barostat="anisotropic", noise="hash"),
    "langevin_split_torch": dict(ensemble="nvt_langevin", friction=0.02, max_atoms=70),
    "bussi_split_hash": dict(ensemble="nvt_bussi", tau=50.0, noise="hash", max_systems=1),
}

OLD_RELAX = {
    "fire_fixed": dict(optimizer="fire", relax_cell=False),
    "fire2_fixed": dict(optimizer="fire2", relax_cell=False),
    "abc_fire_fixed": dict(optimizer="abc_fire", relax_cell=False),
    "lbfgs_fixed": dict(optimizer="lbfgs", relax_cell=False),
    "bfgs_fixed": dict(optimizer="bfgs", relax_cell=False),
    "fire_cell": dict(optimizer="fire"),
    "fire2_cell": dict(optimizer="fire2"),
    "abc_fire_cell": dict(optimizer="abc_fire"),
    "lbfgs_cell": dict(optimizer="lbfgs"),
    "bfgs_cell": dict(optimizer="bfgs"),
    "lbfgs_cell_pressure": dict(optimizer="lbfgs", pressure=0.01, optimizer_kwargs=dict(memory=5, maxstep=0.1)),
    "fire_cell_kwargs": dict(optimizer="fire", optimizer_kwargs=dict(dt=0.05, maxstep=0.1, n_min=3)),
}


def main(out_dir=HERE):
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    from support.golden_cases import md_record, relax_record

    assert set(OLD_MD) == set(MD_CASES) and set(OLD_RELAX) == set(RELAX_CASES)
    out = {}
    for name, common in MD_CASES.items():
        res = MD._run_with_options(md_structures(), LJModel(), **common, **OLD_MD[name])
        out.update(md_record(name, res))
        print("md", name, [r.steps for r in res])
    np.savez_compressed(os.path.join(out_dir, "md.npz"), **out)
    out = {}
    for name, common in RELAX_CASES.items():
        kw = dict(OLD_RELAX[name])
        res = Relaxation._run_with_options(relax_structures(kw.get("relax_cell", True)), LJModel(), **common, **kw)
        out.update(relax_record(name, res))
        print("relax", name, [r.steps for r in res], [r.converged for r in res])
    np.savez_compressed(os.path.join(out_dir, "relax.npz"), **out)


if __name__ == "__main__":
    main(*sys.argv[1:])
