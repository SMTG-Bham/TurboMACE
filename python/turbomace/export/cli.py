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
        write) and the optional ``--head`` (head to export for multihead models).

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
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    from .mace_export import export_model

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="mace-torch .model file")
    ap.add_argument("-o", "--output", required=True, help="output .tmace file")
    ap.add_argument("--head", default=None, help="head to export (multihead models)")
    a = ap.parse_args(argv)
    model = torch.load(a.model, map_location="cpu", weights_only=False)
    prog = export_model(model, head=a.head)
    prog.save(a.output)
    print(f"wrote {a.output}: {len(prog.ops)} ops, {len(prog.tensors)} tensors, "
          f"elements {prog.meta['atomic_numbers']}")


if __name__ == "__main__":
    main()
