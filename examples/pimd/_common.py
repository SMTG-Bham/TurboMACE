"""Shared argument handling of the path-integral examples."""

import argparse
import os
from pathlib import Path

DEFAULT_MODEL = Path.home() / ".cache" / "mace" / "MACE-OFF23_small.tmace"


def parser(description, steps):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="a .tmace model (default: MACE-OFF23 small)")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--steps", type=int, default=steps, help="MD steps")
    p.add_argument("--synthetic", action="store_true",
                   help="use a small random MACE model instead (needs mace-torch; a quick check of the workflow)")
    return p


def load_model(args):
    import torch

    import turbomace

    device = args.device or ("cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu")
    if args.synthetic:
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model

        program = export_model(make_model(seed=1, zs=(1, 6, 8), r_max=4.5, num_interactions=2))
        return turbomace.load(program, device=device, precision=args.precision)
    if not Path(args.model).exists():
        raise SystemExit(f"model {args.model} not found: export one with turbomace-export, pass --model, "
                         "or run with --synthetic")
    return turbomace.load(args.model, device=device, precision=args.precision)
