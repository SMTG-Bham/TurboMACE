"""HIP compute(): after a typed OOM regroups the structures by element set, every output is put back in input order,
the polar ones (per-atom charges and dipoles, per-system dipole) included (DR9). Non-numerical recorder, no AMD
execution; HIP rejects polar models today, so this guards the restore for when it does not."""

from types import SimpleNamespace

import numpy as np
import pytest


class _OutOfMemory(RuntimeError):
    pass


class _Engine:
    spline_error = 0.0
    notices = []

    def __init__(self, *args, **kwargs):
        self.releases = 0

    def release_workspace(self):
        self.releases += 1

    def set_options(self, *args):
        pass

    def add_op(self, *args):
        pass

    def set_present_elements(self, elements):
        self.elements = list(elements)

    def set_input(self, *args, **kwargs):
        pass


@pytest.fixture
def hip_model(monkeypatch):
    from turbomace import Program, _hip_backend, load

    backend = SimpleNamespace(has_inference=True, HipEngine=_Engine, HipEngineF32=_Engine,
                              device_info=lambda index: {"total_memory": 16 << 30}, OutOfMemoryError=_OutOfMemory,
                              mem_get_info=lambda index: (8 << 30, 16 << 30))
    monkeypatch.setattr(_hip_backend, "import_module", lambda name: backend)
    return load(Program({"r_max": 4.5, "sh_lmax": 0, "atomic_numbers": [1]}, [], {}), device="hip")


def test_regrouped_batches_restore_polar_outputs(hip_model, monkeypatch):
    from ase import Atoms

    model = hip_model
    monkeypatch.setattr(model, "species_of", lambda numbers: (np.asarray(numbers) == 6).astype(np.int32))
    structures = []
    for i, symbols in enumerate(("H2", "C", "H3")):  # element sets H, C, H: the retry runs 0, 2, 1
        at = Atoms(symbols, positions=np.arange(3 * len(Atoms(symbols))).reshape(-1, 3) * 2.0,
                   cell=[20, 20, 20], pbc=True)
        at.info["i"] = i
        structures.append(at)
    calls = []

    def compute(chunk, graph, cells, pbcs, forces, stress, node_energy, single):
        ids = [a.info["i"] for a in chunk]
        calls.append(ids)
        if len(calls) == 1:
            raise _OutOfMemory("native allocation refused")
        atom_ids = np.repeat(ids, [len(a) for a in chunk]).astype(float)
        return {"energy": np.asarray(ids, dtype=float), "forces": np.repeat(atom_ids[:, None], 3, axis=1),
                "charges": atom_ids, "dipoles": np.repeat(atom_ids[:, None], 3, axis=1) + [0.0, 0.1, 0.2],
                "dipole": np.repeat(np.asarray(ids, dtype=float)[:, None], 3, axis=1)}

    monkeypatch.setattr(model, "_compute_built", compute)
    res = model.compute(structures, max_atoms=100)
    assert calls[0] == [0, 1, 2] and [i for c in calls[1:] for i in c] == [0, 2, 1]
    per_atom = np.repeat([0.0, 1.0, 2.0], [2, 1, 3])
    np.testing.assert_array_equal(res["energy"], [0, 1, 2])
    np.testing.assert_array_equal(res["forces"][:, 0], per_atom)
    np.testing.assert_array_equal(res["charges"], per_atom)
    np.testing.assert_array_equal(res["dipoles"], per_atom[:, None] + [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(res["dipole"][:, 0], [0, 1, 2])
