"""A sampled lower bound for the exact radial path rank on the Si pair."""
import json
import sys

import torch

from run import Program, ReferenceExecutor, plans


def rank(filename):
    p = Program.load(filename)
    ref = ReferenceExecutor(p)
    op = next(o for o in p.ops if o.output == "conv1")
    radial = next(o for o in p.ops if o.op == "radial")
    paths = plans(ref, op)
    distances = torch.linspace(1.5, 5.99, 256, dtype=torch.float64)
    species = torch.tensor([p.meta["atomic_numbers"].index(14)])
    indices = torch.zeros(len(distances), dtype=torch.long)
    w = ref.op_radial(radial, dict(r=distances), species, indices, indices)
    # Matrix per channel, row = radial sample, column = independent angular path.
    matrices = torch.stack([w[:, off:off + 128] for _, _, off, *_ in paths], dim=-1).permute(1, 0, 2)
    sv = torch.linalg.svdvals(matrices)
    scales = sv[:, -1] / sv[:, 0]
    return dict(model=filename, shape=list(matrices.shape), min_ratio=float(scales.min()),
                max_ratio=float(scales.max()), median_ratio=float(scales.median()),
                full_rank=int((scales > 1e-10).sum()))


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report = rank(filename)
        print(json.dumps(report))
        assert report["full_rank"] == 128
