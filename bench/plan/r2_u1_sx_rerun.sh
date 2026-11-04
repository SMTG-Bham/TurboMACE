#!/bin/bash
# Rerun of the 8 run-2 U1 Symmetrix cells that failed because the JIT cache dir was under /rds/projects/s/scanlodo-sse-workflows
# (writable by others, not sticky -> Symmetrix refuses the JIT). Cold cache dir now under node-local /tmp (sticky ancestor).
source $(dirname $0)/r2_lib.sh
m=omat0; st=srtio3; n=135
for pr in fp64 fp32; do for p in sx-cap sx-thr; do
  CD=/tmp/ogs353_jit/jitcold_${m}_${pr}_${p}; rm -rf $CD
  SYMMETRIX_JIT_CACHE=$CD run 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag "run2 cold_jit_cache_fresh_dir" --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl
  echo "cache dir after cold: $(du -sh $CD | cut -f1), files $(find $CD -type f | wc -l)"
  SYMMETRIX_JIT_CACHE=$CD run 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag "run2 warm_jit_cache_same_dir" --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl
  rm -rf $CD
done; done; echo U1 RERUN DONE
