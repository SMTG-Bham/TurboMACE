#!/bin/bash
# #499 job 2: the recorded runs: real-model MD beyond 22M atoms on the counts-only graph, and a repeated 19.7M MD rerun.
set -uo pipefail
source <project>/wt/c499-env.sh
export PYTHONPATH=$W${PYTHONPATH:+:$PYTHONPATH}
O=<project>/wt/c499/out-${SLURM_JOB_ID:-local}; mkdir -p $O
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; git -C $W log --oneline -1
R=<project>/wt/c499/run.py
run() { local label=$1; shift; echo "=== $label $* $(date +%T)"; env LABEL=$label "$@" < /dev/null > $O/$label.out 2> $O/$label.err; echo "rc=$? $(date +%T)"; grep -h "RUN_JSON\|^RUN " $O/$label.out | tee -a $O/runs.jsonl | cut -c1-1800; grep -E "rror|Traceback" $O/$label.err | tail -3; }
for spec in ${SPECS:-md22:22500000:8:1 md197:19700000:8:2}; do
  IFS=: read label n steps rep <<< "$spec"
  run $label env REPEAT=$rep SKIN=${SKIN:-auto} python $R md fp32 $n $steps
done
echo "END $(date +%T)"
