"""mace-field oracle for the MACEField tests, run as a separate process.

mace-field's distribution (``mace-field-torch``) provides the ``mace`` namespace, like mace-torch, so it cannot share a
process with the polar oracle. The tests run this script with the mace-field overlay first on ``PYTHONPATH``. Each mode
evaluates a model with mace-field's own code (energy, forces, stress and the field response from its own autograd),
exports the same model with TurboMACE's exporter, and writes the program(s) and the results (``oracle.npz``) to
``OUT_DIR``.

Modes:

``checkpoint CHECKPOINT STRUCTURE_FILE OUT_DIR [FIELD_X FIELD_Y FIELD_Z]``
    A checkpoint through the public ``MACECalculator(model_type="MACEField")`` on a rattled and strained structure, at
    zero field and at a general field (polarization, Born effective charges, susceptibility). ``program.tmace``; keys
    ``<zero|field>_<quantity>`` (``tests/parity/test_macefield.py``, ``test_nac_phonopy.py``).
``heads CHECKPOINT STRUCTURE_FILE OUT_DIR FIELD_X FIELD_Y FIELD_Z``
    As ``checkpoint``, for every head of a multi-head checkpoint (MACEField-MH-1). ``program_all.tmace`` and
    ``program_<head>.tmace``; keys ``<head>|<zero|field>|<quantity>`` (``tests/parity/test_macefield_mh1.py``).
``lmax OUT_DIR HIDDEN_IRREPS``
    A synthetic one-head model with the given hidden irreps (``l >= 2`` allowed), saved as ``model.pt`` and evaluated
    through ``MACECalculator`` on a small periodic Si-O cell. ``program.tmace``; keys as ``checkpoint``
    (``tests/parity/test_macefield_lmax.py``).
``synthetic OUT_DIR``
    A synthetic two-head model evaluated by its own forward pass on the same cell: energy, forces, stress and the
    dipole ``-dE/dE`` by autograd through the field input. ``program.tmace`` (every head) and ``program_b.tmace``; keys
    ``<head>_<zero|field>_<quantity>`` (``tests/parity/test_macefield_synthetic.py``).

The synthetic models use mace-field's public constructor with a fixed seed and its own initialisation, then perturb
every parameter so that none is trivial.
"""

import sys
from pathlib import Path

import numpy as np

FIELD = (0.125, -0.25, 0.375)
_STRAIN = np.array([[0.01, 0.004, -0.003], [0.004, -0.008, 0.002], [-0.003, 0.002, 0.005]])


def _strained(structure, keep_info):
    """The first frame of ``structure``, positions and numbers only, rattled and strained, periodic."""
    from ase.io import read

    at = read(structure, index=0)
    at.info = {k: v for k, v in at.info.items() if keep_info(k)}
    at.arrays = {k: v for k, v in at.arrays.items() if k in ("numbers", "positions")}
    at.rattle(0.03, seed=1)
    at.set_cell(at.cell.array @ (np.eye(3) + _STRAIN), scale_atoms=True)
    at.pbc = True
    return at


def _calculator_results(calc, at, field, key):
    """Energy, forces, stress (Voigt xx yy zz yz xz xy) and field response at zero and at ``field``."""
    res = {}
    for tag, f in (("zero", (0.0, 0.0, 0.0)), ("field", tuple(field))):
        calc.electric_field = list(f)
        calc.reset()
        b = at.copy()
        b.calc = calc
        res[key(tag, "energy")] = np.array(b.get_potential_energy())
        res[key(tag, "forces")] = b.get_forces().copy()
        res[key(tag, "stress")] = b.get_stress().copy()
        for q in ("polarization", "becs", "polarizability"):
            res[key(tag, q)] = np.array(calc.results[q])
    return res


def _save(out, at, field, programs, **extra):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, prog in programs:
        prog.save(str(out / name))
    np.savez(out / "oracle.npz", numbers=at.numbers, positions=at.positions, cell=at.cell.array,
             field=np.asarray(field, dtype=float), **extra)


def checkpoint(path, structure, out, field):
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    at = _strained(structure, keep_info=lambda k: not k.startswith("REF_"))
    calc = MACECalculator(model_paths=[path], model_type="MACEField", device="cpu", default_dtype="float64")
    res = _calculator_results(calc, at, field, lambda tag, q: f"{tag}_{q}")
    _save(out, at, field, [("program.tmace", export_model(calc.models[0]))], **res)


def heads(path, structure, out, field):
    import torch
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    at = _strained(structure, keep_info=lambda k: False)
    # the calculator needs a head for a model without a "Default" one: read the heads from the checkpoint first
    names = [str(h) for h in torch.load(path, map_location="cpu", weights_only=False).heads]
    res, model = {}, None
    for head in names:
        calc = MACECalculator(model_paths=[path], model_type="MACEField", head=head, device="cpu",
                              default_dtype="float64")
        model = calc.models[0]
        res.update(_calculator_results(calc, at, field, lambda tag, q, h=head: f"{h}|{tag}|{q}"))
    programs = [("program_all.tmace", export_model(model, heads="all"))]
    programs += [(f"program_{h}.tmace", export_model(model, head=h)) for h in names]
    _save(out, at, field, programs, heads=np.array(names),
          hidden=np.array([str(p.linear.irreps_out) for p in model.products]), **res)


def _synthetic_model(hidden="8x0e+8x1o", **kw):
    import mace.modules as mm
    import torch
    from e3nn import o3
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock

    torch.manual_seed(5)
    lmax = max(ir.l for _, ir in o3.Irreps(hidden))
    args = dict(atomic_energies=np.array([-1.0, -2.0]), atomic_inter_scale=1.0, atomic_inter_shift=0.0)
    args.update(kw)
    m = mm.MACEField(r_max=4.0, num_bessel=6, num_polynomial_cutoff=5, max_ell=max(2, lmax),
                     interaction_cls=RealAgnosticResidualInteractionBlock,
                     interaction_cls_first=RealAgnosticResidualInteractionBlock, num_interactions=2, num_elements=2,
                     hidden_irreps=o3.Irreps(hidden), MLP_irreps=o3.Irreps("8x0e"), avg_num_neighbors=8.0,
                     atomic_numbers=[8, 14], correlation=2, gate=torch.nn.functional.silu, **args)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():  # the field blocks may start near zero: give every parameter a visible random part
        for p in m.parameters():
            if p.dtype.is_floating_point:
                p.add_(0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    return m.double().eval()


def _sio_cell():
    from ase import Atoms

    rng = np.random.default_rng(3)
    cell = np.array([[5.0, 0.2, 0.0], [0.0, 4.8, 0.3], [0.1, 0.0, 5.2]])
    return Atoms("Si3O6", scaled_positions=rng.random((9, 3)), cell=cell, pbc=True)


def lmax(out, hidden):
    import torch
    from mace.calculators import MACECalculator

    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, at = _synthetic_model(hidden), _sio_cell()
    torch.save(m, str(out / "model.pt"))
    calc = MACECalculator(model_paths=[str(out / "model.pt")], model_type="MACEField", device="cpu",
                          default_dtype="float64")
    res = _calculator_results(calc, at, FIELD, lambda tag, q: f"{tag}_{q}")
    _save(out, at, FIELD, [("program.tmace", export_model(m))],
          hidden=np.array(str(m.products[0].linear.irreps_out)), **res)


def _forward(m, at, head, field):
    import torch
    from mace import data
    from mace.tools import torch_geometric, utils

    z = utils.AtomicNumberTable([8, 14])
    cfg = data.config_from_atoms(at)
    cfg.head = head
    ad = data.AtomicData.from_config(cfg, z_table=z, cutoff=4.0, heads=list(m.heads))
    batch = next(iter(torch_geometric.dataloader.DataLoader([ad], batch_size=1))).to_dict()
    f = torch.tensor([field], dtype=torch.float64, requires_grad=True)
    batch["electric_field"] = f
    res = m(batch, training=True, compute_force=True, compute_stress=True)
    (g,) = torch.autograd.grad(res["energy"].sum(), f)
    return dict(energy=res["energy"].detach().numpy()[0], forces=res["forces"].detach().numpy(),
                stress=res["stress"].detach().numpy()[0], dipole=-g.detach().numpy()[0])


def synthetic(out):
    import torch

    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    m = _synthetic_model(atomic_energies=np.array([[-1.0, -2.0], [-1.5, -2.5]]), heads=["a", "b"],
                         atomic_inter_scale=[1.0, 1.3], atomic_inter_shift=[0.0, 0.1])
    at = _sio_cell()
    res = {}
    for head in m.heads:
        for tag, field in (("zero", (0.0, 0.0, 0.0)), ("field", FIELD)):
            for k, v in _forward(m, at, head, field).items():
                res[f"{head}_{tag}_{k}"] = np.asarray(v)
    _save(out, at, FIELD, [("program.tmace", export_model(m)), ("program_b.tmace", export_model(m, head="b"))],
          heads=np.array(list(m.heads)), **res)


def main(argv):
    mode, args = argv[0], argv[1:]
    if mode == "checkpoint":
        field = [float(x) for x in args[3:6]] if len(args) >= 6 else list(FIELD)
        checkpoint(args[0], args[1], args[2], field)
    elif mode == "heads":
        heads(args[0], args[1], args[2], [float(x) for x in args[3:6]])
    elif mode == "lmax":
        lmax(args[0], args[1])
    elif mode == "synthetic":
        synthetic(args[0])
    else:
        raise SystemExit(f"unknown mode {mode!r}: checkpoint, heads, lmax or synthetic (see the docstring)")


if __name__ == "__main__":
    main(sys.argv[1:])
