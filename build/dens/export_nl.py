import os
from turbomace.export.mace_export import export_model
from helpers import make_model
D = os.path.dirname(os.path.abspath(__file__))
base = dict(hidden="128x0e+128x1o", max_ell=3, r_max=6.0, zs=(8, 22, 38))
export_model(make_model(**base, block="RealAgnosticResidualNonLinearInteractionBlock",
                        first_block="RealAgnosticResidualNonLinearInteractionBlock")).save(f"{D}/nonlin.tmace")
print("ok")
