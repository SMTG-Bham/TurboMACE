import sys
sys.path.insert(0,"/rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/tests")
from helpers import make_model
for kw in [dict(block='RealAgnosticResidualNonLinearInteractionBlock',first_block='RealAgnosticResidualNonLinearInteractionBlock'),dict(block='RealAgnosticAttResidualInteractionBlock',first_block='RealAgnosticAttResidualInteractionBlock'),dict(embedding=True,readout='NonLinearBiasReadoutBlock',heads=['a','b'],distance_transform='Soft',pair_repulsion=True)]:
    m=make_model(zs=(8,22,38),**kw); print("#####",kw)
    for n,mod in m.named_children():
        print(n,type(mod).__name__)
        if n in("interactions","readouts","joint_embedding","embedding_readout") or 'emb' in n:
            for i,b in enumerate(mod if hasattr(mod,'__len__') else [mod]):
                print("   [",i,"]",type(b).__name__, [(a,type(c).__name__) for a,c in b.named_children()])
