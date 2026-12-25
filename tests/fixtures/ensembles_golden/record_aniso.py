"""Record ``md_aniso.npz``: the cases with ``CRescale(anisotropic=True)``, whose step was corrected for #1083 (it
sampled too small a volume), with the current classes. ``tests/md/test_ensembles_golden.py`` compares the other cases
with ``md.npz``. Run from the repository root:

    PYTHONPATH=tests python tests/fixtures/ensembles_golden/record_aniso.py
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # tests/
sys.path.insert(0, os.path.join(HERE, "..", "..", "md"))  # tests/md/test_ensembles_golden.py

from support.golden_cases import MD_CASES, md_record, md_structures  # noqa: E402
from support.relax_helpers import LJModel  # noqa: E402
from test_ensembles_golden import _md_new  # noqa: E402

torch.set_default_dtype(torch.float64)


def main():
    from turbomace.md import MD

    out = {}
    for name, kw in _md_new().items():
        if "_aniso_" in name:
            out.update(md_record(name, MD._run_with_options(md_structures(), LJModel(), **MD_CASES[name], **kw)))
    np.savez_compressed(os.path.join(HERE, "md_aniso.npz"), **out)
    print(f"wrote {sorted({k.split('.')[0] for k in out})}")


if __name__ == "__main__":
    main()
