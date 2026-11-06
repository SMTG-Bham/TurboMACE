import sys
from turbomace.model import Program
p = Program.load(sys.argv[1])
for op in p.ops:
    a = op.attrs
    print(op.kind if hasattr(op,'kind') else op.op, op.inputs, op.output, {k: (v if not hasattr(v,'shape') or v.size<12 else v.shape) for k, v in a.items()})
