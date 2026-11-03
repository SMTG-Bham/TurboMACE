#!/bin/bash
# timing queue (embedding agent): one opt_bench.sh call per case group, logs in build/emb/ab_*.log
WT=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/opt-embedding
B="srun --jobid=60537418 --overlap -n 1 -c 32 bash /rds/projects/s/scanlodo-sse-workflows/TurboMACE/tiling/build/opt_bench.sh $WT"
cd $WT/build/emb
CASES=cpu/fp64/512,cpu/fp32/512 VARS=base,new,new-noemb $B python $WT/build/emb/ab.py 3 embedding > ab_emb_cpu.log 2>&1
CASES=cuda/fp64/64,cuda/fp32/64,cuda/fp64/3000,cuda/fp32/3000 $B python $WT/build/emb/ab.py 3 embedding > ab_emb_cuda.log 2>&1
CASES=cpu/fp32/512,cuda/fp32/64,cuda/fp32/3000,cuda/fp64/64 $B python $WT/build/emb/ab.py 3 embedding_density > ab_dens.log 2>&1
CASES=cpu/fp32/1080,cuda/fp32/1080,cuda/fp64/1080,cuda/fp32/135 VARS=base,new $B python $WT/build/emb/ab.py 3 omat > ab_omat.log 2>&1
CASES=cpu/fp32/648,cuda/fp32/192,cuda/fp64/192,cuda/fp32/1536 VARS=base,new $B python $WT/build/emb/ab.py 3 off > ab_off.log 2>&1
echo QUEUE DONE
