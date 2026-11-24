"""Record the golden relax trajectories of the FIRE variants after #45.

FIRE, FIRE 2.0 and ABC-FIRE were brought in line with Algorithms 1 and 2 of Guenole et al. (2020) in #45, so their
cases no longer match ``relax.npz`` (the string API before #48). This script records those cases with the classes
of #45 into ``relax_45.npz``; ``tests/md/test_ensembles_golden.py`` checks portable FP64 agreement with the
recordings and exact repeated runs (see README.md). Rerun it from the
repository root only for an intended change of these optimisers, and say why in the commit:

    PYTHONPATH=tests python tests/fixtures/ensembles_golden/record_45.py [case prefix ...]

With case prefixes (for example ``fire2_``), only the cases whose names start with one of them are recorded again;
the other arrays of ``relax_45.npz`` are kept as they are (#517 re-recorded ``fire2_``).
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # tests/
sys.path.insert(0, os.path.join(HERE, "..", "..", "md"))  # tests/md/test_ensembles_golden.py

from support.golden_cases import RELAX_CASES, relax_record, relax_structures  # noqa: E402
from support.relax_helpers import LJModel  # noqa: E402
from test_ensembles_golden import CHANGED_IN_45, _relax_new  # noqa: E402

torch.set_default_dtype(torch.float64)


def main(prefixes=()):
    from turbomace.relax import NoCell, Relaxation

    path = os.path.join(HERE, "relax_45.npz")
    out = {}
    if prefixes:  # keep the other cases' arrays
        with np.load(path) as old:
            out = {k: old[k] for k in old.files if not k.split(".")[0].startswith(prefixes)}
    for name in sorted(RELAX_CASES):
        if not name.startswith(CHANGED_IN_45) or (prefixes and not name.startswith(prefixes)):
            continue
        kw = _relax_new()[name]
        res = Relaxation._run_with_options(relax_structures(not isinstance(kw.get("cell"), NoCell)), LJModel(), **RELAX_CASES[name], **kw)
        out.update(relax_record(name, res))
    np.savez(path, **out)
    print(f"wrote {len({k.split('.')[0] for k in out})} cases")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
