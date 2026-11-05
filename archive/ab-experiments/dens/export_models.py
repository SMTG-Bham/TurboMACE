# export MPA-0 medium and production-sized synthetic density/residual models (SrTiO3 elements)
import os, sys
from turbomace.export.mace_export import export_model
from helpers import make_model
D = os.path.dirname(os.path.abspath(__file__))
from mace.calculators import mace_mp
c = mace_mp(model='medium-mpa-0', device='cpu', default_dtype='float64')
export_model(c.models[0]).save(f"{D}/mpa0.tmace")
base = dict(hidden="128x0e+128x1o", max_ell=3, r_max=6.0, zs=(8, 22, 38))
for name, kw in [("res", {}),
                 ("dens", dict(block="RealAgnosticDensityResidualInteractionBlock",
                               first_block="RealAgnosticDensityInteractionBlock")),
                 ("dens_nocut", dict(apply_cutoff=False, block="RealAgnosticDensityResidualInteractionBlock"))]:
    export_model(make_model(**base, **kw)).save(f"{D}/{name}.tmace")
print("ok")
