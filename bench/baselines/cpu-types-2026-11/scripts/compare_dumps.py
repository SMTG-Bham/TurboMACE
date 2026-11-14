"""Max differences of every dump against the reference dump of the same precision: compare_dumps.py <dir>"""
import glob
import os
import sys

import numpy as np

d = sys.argv[1]
for prec in ("fp64", "fp32"):
    ref_f = os.path.join(d, f"v4-{prec}.npz")
    if not os.path.exists(ref_f):
        continue
    ref = np.load(ref_f)
    for f in sorted(glob.glob(os.path.join(d, f"*-{prec}.npz"))):
        x = np.load(f)
        diffs = {k: float(np.abs(x[k] - ref[k]).max()) for k in ("energy", "forces", "virial")}
        same = all(np.array_equal(x[k], ref[k]) for k in ("energy", "forces", "virial"))
        print(f"CMP {prec} {os.path.basename(f)[:-4]:<14s} vs v4: dE {diffs['energy']:.3e} eV  dF {diffs['forces']:.3e} eV/A"
              f"  dW {diffs['virial']:.3e} eV  {'bit-identical' if same else ''}")
