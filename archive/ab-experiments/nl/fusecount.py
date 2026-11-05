"""Count nl_gate fusions per VARIANT and on real models (lower with fuse on): only nonlinear variants may fuse."""
import collections
from helpers import make_model
from model_cases import VARIANTS
from turbomace.export.mace_export import export_model
from turbomace import model as M
for name, kw in VARIANTS.items():
    try:
        prog = export_model(make_model(**kw))
        orig = M.fuse_nl_gate
        cnt = []
        def wrap(calls, ids):
            c2, i2 = orig(calls, ids); cnt.append(sum(1 for c in c2 if c[0] == "nl_gate")); return c2, i2
        M.fuse_nl_gate = wrap
        M.lower(prog)
        M.fuse_nl_gate = orig
        print(name, cnt, flush=True)
    except Exception as e:
        print(name, "ERR", repr(e)[:200], flush=True)
from turbomace.model import Program
R = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/"
for f in ["omat.tmace", "models/off_small.tmace", "models/off_medium.tmace", "opt-nonlinear/build/nl/nl.tmace", "opt-nonlinear/build/nl/nlm.tmace", "opt-nonlinear/build/nl/res.tmace"]:
    prog = Program.load(R + f)
    orig = M.fuse_nl_gate; cnt = []
    def wrap(calls, ids):
        c2, i2 = orig(calls, ids); cnt.append(sum(1 for c in c2 if c[0] == "nl_gate")); return c2, i2
    M.fuse_nl_gate = wrap; M.lower(prog); M.fuse_nl_gate = orig
    print(f, cnt, flush=True)
