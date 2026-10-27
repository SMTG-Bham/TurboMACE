"""turbomace-export: convert a mace-torch model file to a .tmace program."""

import argparse
import os


def main(argv=None):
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
