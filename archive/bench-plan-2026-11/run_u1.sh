#!/bin/bash
# U1: setup cost, fresh process, cold vs warm. samples 0 => load + first call only.
D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
O=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/baselines/plan-2026-11
run() { # model struct atoms
  m=$1; st=$2; n=$3
  for pr in fp64 fp32; do
    for src in tmace model; do
      echo "=== $(date +%T) U1 tm($src) $m $pr"; bash $D/case.sh 16 tm --row U1 --model $m --struct $st --atoms $n --prec $pr --tm-source $src --tag "source=$src" --scope ase --samples 0 --no-fid --out $O/U1-tm.jsonl 2>&1 | grep -E "setup|first|rc=|rror" | cut -c1-250
    done
    echo "=== U1 mt $m $pr"; bash $D/case.sh 16 mt --row U1 --model $m --struct $st --atoms $n --prec $pr --scope ase --samples 0 --no-fid --out $O/U1-mt.jsonl 2>&1 | grep -E "setup|first|rc=|rror" | cut -c1-250
    for p in sx-cap sx-thr; do
      # cold: empty JIT cache dir (host artifact is compiled on first use); warm: the shared cache (second run)
      CD=$D/jitcold_$m_$pr_$p; rm -rf $CD
      echo "=== U1 $p $m $pr cold"; SYMMETRIX_JIT_CACHE=$CD bash $D/case.sh 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag cold_jit_cache --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl 2>&1 | grep -E "setup|first|rc=|rror" | cut -c1-250
      echo "=== U1 $p $m $pr warm"; SYMMETRIX_JIT_CACHE=$CD bash $D/case.sh 16 $p --row U1 --model $m --struct $st --atoms $n --prec $pr --tag warm_jit_cache --scope ase --samples 0 --no-fid --out $O/U1-$p.jsonl 2>&1 | grep -E "setup|first|rc=|rror" | cut -c1-250
      rm -rf $CD
    done
  done
}
run omat0 srtio3 135
run off23m water 192
echo U1 DONE
