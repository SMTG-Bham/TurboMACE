import sys
from turbomace.program import Program
p = Program.load(sys.argv[1])
for i, op in enumerate(p.ops):
    a = op.attrs
    print(i, op.op, op.inputs, "->", op.output, {k: a[k] for k in ("irreps_in","irreps_out","paths","n_scalars","gated","act_scalars","act_gates","a","b") if k in a})
