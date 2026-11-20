"""turbomace-export: convert a mace-torch model file to a .tmace program."""

import argparse
import os


def main(argv=None):
    """Run the ``turbomace-export`` command line interface.

    Loads a mace-torch model file (with ``torch.load(..., weights_only=False)`` on the CPU,
    after setting ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`` if unset), exports it with
    :func:`~turbomace.export.mace_export.export_model`, writes the program and prints a one-line
    summary. Only load model files that you trust, since unpickling can execute code.

    Parameters
    ----------
    argv : list of str, optional
        Command line arguments (default: ``sys.argv[1:]``). They are the positional ``model``
        (mace-torch ``.model`` file), the required ``-o``/``--output`` (``.tmace`` file to
        write), the optional ``--head`` (head to export for multihead models) and ``--total-charge`` /
        ``--total-spin``, which fix a joint embedding's per-system features
        (:func:`turbomace.embedding.fix_features`; the default of a feature left out), and
        ``--polar-pair-repulsion {omit,include}`` for a ``PolarMACE`` trained with pair repulsion
        (``polar_pair_repulsion`` of :func:`~turbomace.export.mace_export.export_model`; default ``omit``, as
        released mace-torch).

    Raises
    ------
    SystemExit
        If the arguments are invalid.
    UnsupportedModelError
        If the model uses an architecture that cannot be exported (see
        :func:`~turbomace.export.mace_export.export_model`).
    ValueError
        If ``--head`` is not a head of the model.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="mace-torch .model file")
    ap.add_argument("-o", "--output", required=True, help="output .tmace file")
    ap.add_argument("--head", default=None, help="head to export (multihead models)")
    ap.add_argument("--total-charge", type=float, default=None,
                    help="fix the joint embedding's total charge (for LAMMPS, which cannot supply it per structure)")
    ap.add_argument("--total-spin", type=float, default=None,
                    help="fix the joint embedding's spin multiplicity (as --total-charge)")
    ap.add_argument("--polar-pair-repulsion", choices=("omit", "include"), default=None,
                    help="PolarMACE trained with pair repulsion: leave the ZBL term out of the energy, as released "
                         "mace-torch does (omit, the default), or include it, as the upstream fix "
                         "ACEsuit/mace#1799 does (include)")
    a = ap.parse_args(argv)

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    from .mace_export import export_model

    model = torch.load(a.model, map_location="cpu", weights_only=False)
    ppr = None if a.polar_pair_repulsion is None else a.polar_pair_repulsion == "include"
    prog = export_model(model, head=a.head, polar_pair_repulsion=ppr)
    fixed = {k: v for k, v in (("total_charge", a.total_charge), ("total_spin", a.total_spin)) if v is not None}
    if fixed:  # #429: the constant embedding row folded into the element table
        from ..embedding import fix_features

        prog = fix_features(prog, **fixed)
    prog.save(a.output)
    print(f"wrote {a.output}: {len(prog.ops)} ops, {len(prog.tensors)} tensors, "
          f"elements {prog.meta['atomic_numbers']}")


if __name__ == "__main__":
    main()
