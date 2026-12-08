"""mace-field oracle for the MACEField tests (#545), run as a separate process.

mace-field's distribution (``mace-field-torch``) provides the ``mace`` namespace, like mace-torch, so it cannot share a
process with the polar oracle. ``tests/parity/test_macefield.py`` runs this script with the mace-field overlay first on
``PYTHONPATH``: it loads a checkpoint through mace-field's public ``MACECalculator(model_type="MACEField")``, evaluates
it on a rattled and strained structure at zero field and at a general field (energy, forces, stress, polarization, Born
effective charges, susceptibility: its own autograd), exports the same model with TurboMACE's exporter and writes the
program and the results to ``out``.

usage: python macefield_oracle.py CHECKPOINT STRUCTURE_FILE OUT_DIR [FIELD_X FIELD_Y FIELD_Z]
"""

import sys
from pathlib import Path

import numpy as np
from ase.io import read


def main(checkpoint, structure, out, field):
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    at = read(structure, index=0)
    for k in list(at.info):
        if k.startswith("REF_"):
            at.info.pop(k)
    at.arrays = {k: v for k, v in at.arrays.items() if k in ("numbers", "positions")}
    at.rattle(0.03, seed=1)
    eps = np.array([[0.01, 0.004, -0.003], [0.004, -0.008, 0.002], [-0.003, 0.002, 0.005]])
    at.set_cell(at.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    at.pbc = True
    calc = MACECalculator(model_paths=[checkpoint], model_type="MACEField", device="cpu", default_dtype="float64")
    res = {}
    for tag, f in (("zero", (0.0, 0.0, 0.0)), ("field", tuple(field))):
        calc.electric_field = list(f)
        calc.reset()
        b = at.copy()
        b.calc = calc
        res[tag + "_energy"] = np.array(b.get_potential_energy())
        res[tag + "_forces"] = b.get_forces().copy()
        res[tag + "_stress"] = b.get_stress().copy()  # Voigt xx yy zz yz xz xy
        for k in ("polarization", "becs", "polarizability"):
            res[tag + "_" + k] = np.array(calc.results[k])
    prog = export_model(calc.models[0])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prog.save(str(out / "program.tmace"))
    np.savez(out / "oracle.npz", numbers=at.numbers, positions=at.positions, cell=at.cell.array,
             field=np.asarray(field, dtype=float), **res)


if __name__ == "__main__":
    f = [float(x) for x in sys.argv[4:7]] if len(sys.argv) >= 7 else [0.125, -0.25, 0.375]
    main(sys.argv[1], sys.argv[2], sys.argv[3], f)
