"""Synthetic stand-in for the #539 cost check's water correction: the guide's architecture (16x0e+16x1o, two
interactions, r_max 4.5 A), random weights. Timing depends on the architecture only."""
import sys
import numpy as np  # noqa: F401  (numpy before torch on Phoenix)
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
prog = export_model(make_model(hidden="16x0e+16x1o", num_interactions=2, r_max=4.5, zs=(1, 8), seed=539))
prog.save(sys.argv[1])
print("wrote", sys.argv[1])
