"""mace-field oracle for the MACEField-MH-1 foundation checkpoint (#641), run as a separate process like
``macefield_oracle.py``.

Evaluates the checkpoint through mace-field's public ``MACECalculator(model_type="MACEField", head=...)`` for each of
its heads, on a rattled and strained structure at zero field and at a general field (energy, forces, stress,
polarization, Born effective charges, susceptibility: its own autograd). Exports the same model with TurboMACE's
exporter, once with every head (``program_all.tmace``) and once per head (``program_<head>.tmace``), and writes the
programs and the results (``oracle.npz``, keys ``<head>|<zero|field>|<quantity>``) to ``out``.

usage: python macefield_mh1_oracle.py CHECKPOINT STRUCTURE_FILE OUT_DIR FIELD_X FIELD_Y FIELD_Z
"""

import sys
from pathlib import Path

import numpy as np
from ase.io import read


def main(checkpoint, structure, out, field):
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    at = read(structure, index=0)
    at.info = {}
    at.arrays = {k: v for k, v in at.arrays.items() if k in ("numbers", "positions")}
    at.rattle(0.03, seed=1)
    eps = np.array([[0.01, 0.004, -0.003], [0.004, -0.008, 0.002], [-0.003, 0.002, 0.005]])
    at.set_cell(at.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    at.pbc = True
    import torch

    # the calculator needs a head for a model without a "Default" one: read the heads from the checkpoint first
    heads = [str(h) for h in torch.load(checkpoint, map_location="cpu", weights_only=False).heads]
    res, model = {}, None
    for head in heads:
        calc = MACECalculator(model_paths=[checkpoint], model_type="MACEField", head=head, device="cpu",
                              default_dtype="float64")
        model = calc.models[0]
        for tag, f in (("zero", (0.0, 0.0, 0.0)), ("field", tuple(field))):
            calc.electric_field = list(f)
            calc.reset()
            b = at.copy()
            b.calc = calc
            k = f"{head}|{tag}|"
            res[k + "energy"] = np.array(b.get_potential_energy())
            res[k + "forces"] = b.get_forces().copy()
            res[k + "stress"] = b.get_stress().copy()  # Voigt xx yy zz yz xz xy
            for q in ("polarization", "becs", "polarizability"):
                res[k + q] = np.array(calc.results[q])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    export_model(model, heads="all").save(str(out / "program_all.tmace"))
    for head in heads:
        export_model(model, head=head).save(str(out / f"program_{head}.tmace"))
    np.savez(out / "oracle.npz", numbers=at.numbers, positions=at.positions, cell=at.cell.array,
             field=np.asarray(field, dtype=float), heads=np.array(heads),
             hidden=np.array([str(p.linear.irreps_out) for p in model.products]), **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4:7]])
