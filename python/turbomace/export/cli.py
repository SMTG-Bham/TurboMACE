"""turbomace-export: convert a mace-torch model, metatrain MACE checkpoint or metatomic archive to a .tmace program."""

import argparse


def main(argv=None):
    """Run the ``turbomace-export`` command line interface.

    Loads a local model file on the CPU with :func:`~turbomace.export.export_model_file`,
    writes the program and prints a one-line
    summary. Only load model files that you trust, since unpickling can execute code.

    Parameters
    ----------
    argv : list of str, optional
        Command line arguments (default: ``sys.argv[1:]``). They are the positional ``model``
        (mace-torch ``.model``, metatrain ``.ckpt`` or metatomic ``.pt`` file), the required ``-o``/``--output``
        (``.tmace`` file to write), the optional ``--head`` (head to export alone from a multihead model; without it and ``--heads``
        every head goes into one file), ``--heads`` (``all`` or a
        comma-separated list: several heads in one program, each structure evaluated with its own; ``--head``
        is then the default head) and ``--total-charge`` /
        ``--total-spin``, which fix a joint embedding's per-system features
        (:func:`turbomace.embedding.fix_features`; the default of a feature left out), and
        ``--polar-pair-repulsion {omit,include}`` for a ``PolarMACE`` trained with pair repulsion
        (``polar_pair_repulsion`` of :func:`~turbomace.export.mace_export.export_model`; default ``omit``, as
        in mace-torch through 0.3.17). Optional ``--merge-symcon {exact,fp64}`` folds duplicate
        contraction columns for inference (see :func:`turbomace.export.merge_symcon`).
        Optional ``--factor-symcon`` shares quadratic products across cubic moment
        terms (see :func:`turbomace.export.factor_symcon`).
        Optional ``--elements Z [Z ...]`` restricts the export to the specified
        atomic numbers (see :func:`turbomace.export.restrict_elements`).
        ``--single-element Z`` is equivalent to ``--elements Z``.

    Raises
    ------
    SystemExit
        If the arguments are invalid.
    UnsupportedModelError
        If the model uses an architecture that cannot be exported (see
        :func:`~turbomace.export.mace_export.export_model`).
    ValueError
        If ``--head`` or a name in ``--heads`` is not a head of the model.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",
                    help="mace-torch .model file, metatrain MACE .ckpt checkpoint or its metatomic .pt archive")
    ap.add_argument("-o", "--output", required=True, help="output .tmace file")
    ap.add_argument("--head", default=None,
                    help="head to export alone (multihead models; default: every head in one file, chosen at load "
                         "with turbomace.load(..., head=))")
    ap.add_argument("--heads", default=None,
                    help="several heads in one program (CPU): all, or names separated by commas; each structure "
                         "is evaluated with the head in its atoms.info['head'], --head (or Default) otherwise")
    ap.add_argument("--total-charge", type=float, default=None,
                    help="fix the joint embedding's total charge (for LAMMPS, which cannot supply it per structure)")
    ap.add_argument("--total-spin", type=float, default=None,
                    help="fix the joint embedding's spin multiplicity (as --total-charge)")
    ap.add_argument("--polar-pair-repulsion", choices=("omit", "include"), default=None,
                    help="ZBL convention for PolarMACE models trained with pair repulsion. Use omit (default) "
                         "for mace-torch through 0.3.17, or include for training with ACEsuit/mace#1799.")
    ap.add_argument("--merge-symcon", choices=("exact", "fp64"),
                    help="Merge identical or opposite contraction columns for inference. "
                         "exact requires representable sums, fp64 allows rounding. Both can change last bits.")
    ap.add_argument("--factor-symcon", action="store_true",
                    help="Share quadratic moment products across cubic contractions. Can change rounding.")
    elements = ap.add_mutually_exclusive_group()
    elements.add_argument("--single-element", type=int, metavar="Z",
                          help="Restrict a standard single-head MACE model to one atomic number for inference.")
    elements.add_argument("--elements", type=int, nargs="+", metavar="Z",
                          help="Keep only these atomic numbers in a standard single-head MACE model.")
    a = ap.parse_args(argv)

    from .checkpoint import export_model_file

    ppr = None if a.polar_pair_repulsion is None else a.polar_pair_repulsion == "include"
    heads = None if a.heads is None else a.heads if a.heads == "all" else [h for h in a.heads.split(",") if h]
    prog = export_model_file(a.model, head=a.head, polar_pair_repulsion=ppr, heads=heads)
    fixed = {k: v for k, v in (("total_charge", a.total_charge), ("total_spin", a.total_spin)) if v is not None}
    if fixed:  # the constant embedding row folded into the element table
        from ..embedding import fix_features

        prog = fix_features(prog, **fixed)
    if a.merge_symcon:
        from ._symcon import merge_symcon

        merged = merge_symcon(prog, mode=a.merge_symcon)
        saved = sum(t.nbytes - merged.tensors[k].nbytes for k, t in prog.tensors.items())
        print(f"symcon merge ({a.merge_symcon}): saved {saved} tensor bytes")
        prog = merged
    if a.factor_symcon:
        from ._moments import factor_symcon

        factored = factor_symcon(prog)
        changed = sum(a is not b for a, b in zip(prog.ops, factored.ops))
        print(f"factored {changed} symmetric contractions")
        prog = factored
    if a.single_element is not None or a.elements is not None:
        from ._single_element import restrict_elements

        prog = restrict_elements(prog, a.elements or [a.single_element])
    prog.save(a.output)
    print(f"wrote {a.output}: {len(prog.ops)} ops, {len(prog.tensors)} tensors, "
          f"elements {prog.meta['atomic_numbers']}")


if __name__ == "__main__":
    main()
