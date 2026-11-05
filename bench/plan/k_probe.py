import sys, os, collections
sys.path.insert(0,"/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/tests")
from helpers import make_model
from turbomace.export.mace_export import export_model
import turbomace
kw=eval(sys.argv[1])
m=make_model(zs=(8,22,38),**kw)
p=export_model(m)
print(collections.Counter(o.op for o in p.ops)); [print(o.op,o.inputs,o.output,{k:str(v)[:150] for k,v in o.attrs.items() if k in ("heads","kind","irreps_out","paths","fn","n_heads","hidden")}) for o in p.ops if o.op not in ("linear","conv","symcon","elem_linear","add","embed")]
