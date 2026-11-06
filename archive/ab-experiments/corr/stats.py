"""Symcon size stats per model (stored monomials, pairs, components)."""
import sys, numpy as np
from turbomace.program import Program
sys.path.insert(0, "tests")
def stats(prog, name):
    for op in prog.ops:
        if op.op != "symcon": continue
        a = op.attrs
        C = a["irreps_in"][0][0]
        line = f"{name}: C={C} n_comp={a['n_comp']}"
        tot = 0
        for b, blk in enumerate(a["blocks"]):
            mono = prog.tensors[op.params[f"mono{b}"]]
            uidx = prog.tensors[op.params[f"uidx{b}"]]
            # parents: prefix
            tup = [tuple(x for x in r if x >= 0) for r in mono]
            idx = {t: i for i, t in enumerate(tup)}
            par = [idx[t[:-1]] if len(t) > 1 else -1 for t in tup]
            n_store = max(par) + 1
            P = len({(int(m), int(mo)) for m, mo, k in uidx})
            tot += P + n_store
            line += f" | L={blk['L']} corr={blk['correlation']} mono={len(tup)} store={n_store} P={P}"
        print(line + f" | total={tot}")
if __name__ == "__main__":
    for p in sys.argv[1:]:
        if p.endswith(".tmace"):
            stats(Program.load(p), p.split("/")[-1])
        else:
            from helpers import make_model
            from model_cases import VARIANTS
            from turbomace.export.mace_export import export_model
            kw = dict(eval("dict(" + p.split(":",1)[1] + ")")) if ":" in p else {}
            base = p.split(":")[0]
            kw2 = dict(VARIANTS.get(base, {})); kw2.update(kw)
            stats(export_model(make_model(**kw2)), p)
