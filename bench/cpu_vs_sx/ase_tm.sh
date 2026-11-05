#!/bin/bash
# ase_tm.sh <sizes> <precs>: TurboMACE (cpu-vs-sx worktree) ASE scope, same cores/threads as sx.sh
R=/rds/projects/s/scanlodo-sse-workflows/TurboMACE; sizes=$1; precs=$2
OUT=$R/cpu-vs-sx/bench/cpu_vs_sx/tm_ase.jsonl
SCOPE=ase SAMPLES=${SAMPLES:-15} OUT=$OUT bash $R/cpu-vs-sx/bench/cpu_vs_sx/ab.sh 1 "$sizes" "$precs" tm=$R/cpu-vs-sx
