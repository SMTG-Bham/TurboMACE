#!/bin/bash
# one locked timing call (#23): base vs new on the embedding model and the OMAT / OFF no-slowdown cases
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-embedding/build/emb
cd $D; export REPS=15 VARS=base,new
python -c "import os; print('affinity', len(os.sched_getaffinity(0)))"
CASES=cuda/fp32/3000,cuda/fp64/3000,cpu/fp32/512,cpu/fp64/512 python $D/ab.py 3 embedding > ab_emb.log 2>&1
CASES=cuda/fp32/135,cuda/fp32/1080,cpu/fp32/1080 python $D/ab.py 3 omat > ab_omat.log 2>&1
CASES=cuda/fp32/192,cpu/fp32/648 python $D/ab.py 3 off > ab_off.log 2>&1
CASES=cuda/fp32/64 python $D/ab.py 3 embedding_density > ab_dens.log 2>&1
echo MULTI DONE
