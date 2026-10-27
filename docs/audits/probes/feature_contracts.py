"""Reproduce embedding and ASE interface findings using synthetic CPU fixtures.

Run from the repository root after installing TurboMACE and its test dependencies:

    OMP_NUM_THREADS=2 .conda/dev/bin/python docs/audits/probes/feature_contracts.py

These are deterministic contract probes, not trained-model accuracy measurements.
The script makes no changes to engine or adapter sources.
"""

from pathlib import Path
import sys
import warnings

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests"))
warnings.filterwarnings("ignore")

import numpy as np
import torch
from ase import Atoms

from helpers import make_model
from turbomace import _core, load
from turbomace.ase import TurboMACECalculator
from turbomace.embedding import features_from_atoms, joint_embedding
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from turbomace.program import Program


def main():
    print("python", sys.version.split()[0], "torch", torch.__version__,
          "numpy", np.__version__, "native_cuda", _core.has_cuda)

    # Same offset/range used by the repository's synthetic charge fixture.
    program = Program(
        meta={"embedding": {
            "features": [{"name": "total_charge", "type": "categorical",
                          "per": "graph", "offset": 5, "table": "table"}],
            "proj": "proj", "proj_act": {"fn": "identity", "cst": 1},
        }},
        ops=[],
        tensors={"table": np.arange(11).reshape(11, 1), "proj": np.ones((1, 1))},
    )
    for charge in [-6.0, 5.0, 1.0, 1.9]:
        embedding = joint_embedding(
            program, np.array([0]), 1, {"total_charge": np.array([charge])}
        )
        print("charge", charge, "embedding", embedding.tolist())

    program.meta["embedding"]["features"][0]["name"] = "required_feature"
    try:
        joint_embedding(program, np.array([0]), 1, {})
    except Exception as exc:
        print("missing_feature_direct", type(exc).__name__, str(exc))
    features = features_from_atoms(program, [Atoms("H")])
    embedding = joint_embedding(program, np.array([0]), 1, features)
    print("missing_feature_ase", features, "embedding", embedding.tolist())

    model = load(export_model(make_model(
        zs=(1,), hidden="4x0e+4x1o", max_ell=1,
    )), radial="exact")
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]],
                  cell=np.eye(3) * 8, pbc=True)
    atoms.calc = TurboMACECalculator(model)
    try:
        print("ase_node_energies", atoms.get_potential_energies())
    except Exception as exc:
        print("ase_node_energies_error", type(exc).__name__, str(exc))
    graph, _, _ = build_graph([atoms], model.r_max, model.species_of)
    result = model.compute_graph(graph, node_energy=True)
    print("native_node_energy_sum_matches_total", np.allclose(
        result["node_energy"].sum(), result["energy"].sum()
    ))

    embedded = load(export_model(make_model(
        zs=(1,), hidden="4x0e+4x1o", max_ell=1, embedding=True,
    )), radial="exact")
    atoms.calc = TurboMACECalculator(embedded)
    atoms.info["total_charge"] = 1.0
    atoms.info["total_spin"] = 1.0
    initial = atoms.get_potential_energy()
    atoms.info["total_charge"] = 2.0
    cached = atoms.get_potential_energy()
    fresh = embedded.compute(atoms)["energy"]
    print("ase_charge_change", "initial", initial, "cached", cached,
          "fresh", fresh, "error", abs(cached - fresh))


if __name__ == "__main__":
    main()
