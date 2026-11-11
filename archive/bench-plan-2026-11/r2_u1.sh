#!/bin/bash
# U1 setup cost on OMAT-0 (135 atoms SrTiO3 and fresh process each). Symmetrix: genuinely cold JIT (new empty SYMMETRIX_JIT_CACHE dir per cell) then warm (same dir).
source $(dirname $0)/r2_lib.sh
m=omat0; st=srtio3; n=135
for pr in fp64 fp32; do
  for src in tmace model; do run 16 tm --row U1 --model $m --struct $st --atoms $n --prec $pr --tm-source $src --tag "run2 source=$src" --scope ase --samples 0 --no-fid --out $O/U1-tm.jsonl; done
  run 16 mt --row U1 --model $m --struct $st --atoms $n --prec $pr --scope ase --samples 0 --no-fid --tag run2 --out $O/U1-mt.jsonl
  for p in sx-cap sx-thr; do
    CD=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-cpu/build/jitcold_${m}_${pr}_${p}; rm -rf $CD
    echo "cold cache dir $CD exists-before=$(ls $CD 2>/dev/null | wc -l)"
    SYMMETRIX_JIT_CACHE=$CD run 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag "run2 cold_jit_cache_fresh_dir" --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl
    echo "cache dir after cold: $(du -sh $CD | cut -f1), files $(find $CD -type f | wc -l)"
    SYMMETRIX_JIT_CACHE=$CD run 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag "run2 warm_jit_cache_same_dir" --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl
    rm -rf $CD
  done
done; echo U1 DONE
