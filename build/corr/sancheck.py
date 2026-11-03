import sys
from helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
prog = export_model(make_model(hidden="4x0e+4x1o", max_ell=3, correlation=4))
for p in sys.argv[1:]:
    r = load(prog, device="cuda", precision=p).compute(sample_structures())
    print(p, r["energy"])
