"""export_any.py MODEL OUT [HEAD]: mace-torch checkpoint -> .tmace (default head: omat_pbe if present, else the first)."""
import sys
from turbomace.export.mace_export import export_model
from bench.compare_common import load_mace_model
m = load_mace_model(sys.argv[1])
heads = list(getattr(m, "heads", ["Default"]))
head = sys.argv[3] if len(sys.argv) > 3 else ("omat_pbe" if "omat_pbe" in heads else (heads[0] if len(heads) > 1 else None))
blocks = sorted({type(b).__name__ for b in getattr(m, "interactions", [])})
print("model", sys.argv[1], "heads", heads, "head", head, "blocks", blocks, "channels", getattr(m, "interactions")[0].node_feats_irreps if hasattr(m, "interactions") else "?")
export_model(m, head=head).save(sys.argv[2])
