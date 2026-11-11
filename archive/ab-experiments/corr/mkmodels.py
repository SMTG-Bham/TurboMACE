"""Export production-size synthetic models for the symcon work into build/corr/models/."""
import os, sys
sys.path.insert(0, "tests")
from helpers import make_model
from turbomace.export.mace_export import export_model
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
Z = (8, 22, 38)
M = {
    "c3_128": dict(hidden="128x0e+128x1o", max_ell=3, correlation=3),
    "c4_128": dict(hidden="128x0e+128x1o", max_ell=3, correlation=4),
    "c4_32l3": dict(hidden="32x0e+32x1o+32x2e+32x3o", max_ell=3, correlation=4),
    "c2_128": dict(hidden="128x0e+128x1o", max_ell=2, correlation=2),
    "plc_128": dict(hidden="128x0e+128x1o", max_ell=3, correlation=[3, 2]),
    "hl2_128": dict(hidden="128x0e+128x1o+128x2e", max_ell=3, correlation=3),
    "c3_256": dict(hidden="256x0e+256x1o", max_ell=3, correlation=3),
}
for name in (sys.argv[1:] or M):
    p = os.path.join(D, name + ".tmace")
    if os.path.exists(p):
        continue
    export_model(make_model(zs=Z, r_max=5.0, **M[name])).save(p)
    print("saved", p, flush=True)
