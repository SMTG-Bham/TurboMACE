"""TM_JIT=0 on a synthetic 1024-channel model (the recv_wide test's construction): which kernel fails, fp64 and fp32."""
import sys
import numpy as np  # noqa: F401
sys.path.insert(0, "tests")
from support.helpers import sample_structures
from turbomace import load
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
prog = export_model(make_model(hidden=sys.argv[1], max_ell=3, correlation=2, num_interactions=2, seed=4))
for prec in ("fp64", "fp32"):
    tm = load(prog, device="cuda", precision=prec)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    try:
        r = tm.compute_graph(g)
        print(sys.argv[1], prec, "ok", float(np.asarray(r["energy"]).sum()))
    except Exception as e:
        print(sys.argv[1], prec, "FAILED:", str(e)[:300])
