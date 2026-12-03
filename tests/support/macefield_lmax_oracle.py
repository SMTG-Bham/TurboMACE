"""mace-field oracle for synthetic MACEField models with ``l >= 2`` hidden features (#641 part 2b), run as a separate
process like ``macefield_oracle.py``.

Builds a ``MACEField`` with the given hidden irreps through mace-field's public constructor (fixed seed, its own
initialisation perturbed so that every parameter is non-trivial) and saves it. It then evaluates the saved model with
mace-field's public ``MACECalculator(model_type="MACEField")`` on a small periodic Si-O cell, at zero field and at a
general field: energy, forces, stress, polarization, Born effective charges and susceptibility, from its own autograd.
It exports the model with TurboMACE's exporter and writes the program and the results to ``out``.

usage: python macefield_lmax_oracle.py OUT_DIR HIDDEN_IRREPS
"""

import sys
from pathlib import Path

import numpy as np
import torch

FIELD = (0.125, -0.25, 0.375)


def model(hidden):
    import mace.modules as mm
    from e3nn import o3
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock

    torch.manual_seed(5)
    lmax = max(ir.l for _, ir in o3.Irreps(hidden))
    m = mm.MACEField(r_max=4.0, num_bessel=6, num_polynomial_cutoff=5, max_ell=max(2, lmax),
                     interaction_cls=RealAgnosticResidualInteractionBlock,
                     interaction_cls_first=RealAgnosticResidualInteractionBlock, num_interactions=2, num_elements=2,
                     hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps("8x0e"),
                     atomic_energies=np.array([-1.0, -2.0]), avg_num_neighbors=8.0, atomic_numbers=[8, 14],
                     correlation=2, gate=torch.nn.functional.silu, atomic_inter_scale=1.0, atomic_inter_shift=0.0)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():  # the field blocks may start near zero: give every parameter a visible random part
        for p in m.parameters():
            if p.dtype.is_floating_point:
                p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return m.double().eval()


def structure():
    from ase import Atoms

    rng = np.random.default_rng(3)
    cell = np.array([[5.0, 0.2, 0.0], [0.0, 4.8, 0.3], [0.1, 0.0, 5.2]])
    return Atoms("Si3O6", scaled_positions=rng.random((9, 3)), cell=cell, pbc=True)


def main(out, hidden):
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, at = model(hidden), structure()
    torch.save(m, str(out / "model.pt"))
    calc = MACECalculator(model_paths=[str(out / "model.pt")], model_type="MACEField", device="cpu",
                          default_dtype="float64")
    res = {}
    for tag, f in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
        calc.electric_field = list(f)
        calc.reset()
        b = at.copy()
        b.calc = calc
        res[tag + "_energy"] = np.array(b.get_potential_energy())
        res[tag + "_forces"] = b.get_forces().copy()
        res[tag + "_stress"] = b.get_stress().copy()  # Voigt xx yy zz yz xz xy
        for k in ("polarization", "becs", "polarizability"):
            res[tag + "_" + k] = np.array(calc.results[k])
    export_model(m).save(str(out / "program.tmace"))
    np.savez(out / "oracle.npz", numbers=at.numbers, positions=at.positions, cell=at.cell.array,
             field=np.asarray(FIELD), hidden=np.array(str(m.products[0].linear.irreps_out)), **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
