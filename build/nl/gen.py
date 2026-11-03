"""Export production-size synthetic models: nl (NonLinear blocks), nlm (nonlinear_mixed), res (residual baseline)."""
import sys, os, numpy as np, torch
from e3nn import o3
from mace import modules
from mace.modules import blocks
from turbomace.export.mace_export import export_model
out = os.path.dirname(os.path.abspath(__file__))
zs = (8, 22, 38)
def build(block, first, readout, dt="None", seed=0):
    torch.manual_seed(seed)
    kw = dict(r_max=5.5, num_bessel=8, num_polynomial_cutoff=5, max_ell=3,
              interaction_cls=getattr(blocks, block), interaction_cls_first=getattr(blocks, first),
              num_interactions=2, num_elements=len(zs), hidden_irreps=o3.Irreps("128x0e+128x1o"),
              MLP_irreps=o3.Irreps("16x0e"), atomic_energies=np.zeros(len(zs)), avg_num_neighbors=30.0,
              atomic_numbers=list(zs), correlation=3, gate=torch.nn.functional.silu, pair_repulsion=False,
              distance_transform=dt, apply_cutoff=True, use_reduced_cg=False, radial_MLP=[64, 64, 64],
              heads=None, readout_cls=getattr(blocks, readout), radial_type="bessel")
    m = modules.ScaleShiftMACE(atomic_inter_scale=1.0, atomic_inter_shift=0.0, **kw)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(1.0)
    return m.double().eval()
NL = "RealAgnosticResidualNonLinearInteractionBlock"
RES = "RealAgnosticResidualInteractionBlock"
for name, args in {"nl": (NL, NL, "NonLinearReadoutBlock"),
                   "nlm": (NL, RES, "NonLinearBiasReadoutBlock", "Soft"),
                   "res": (RES, RES, "NonLinearReadoutBlock")}.items():
    m = build(*args)
    torch.save(m, f"{out}/{name}.pt")
    export_model(m).save(f"{out}/{name}.tmace")
    print(name, "ok")
