#!/bin/bash
cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-g1
for g in "$@"; do
  # stop starting new runs when under 90 minutes remain
  left=$(squeue -j 60765481 -h -o %L)
  python3 - "$left" <<'P' || { echo "time limit: stop before $g"; exit 0; }
import sys
t=sys.argv[1]; d=0
if '-' in t: d,t=t.split('-'); d=int(d)
p=[int(x) for x in t.split(':')]
while len(p)<3: p=[0]+p
sec=d*86400+p[0]*3600+p[1]*60+p[2]
sys.exit(0 if sec>5400 else 1)
P
  echo "=== start $g $(date)"
  bash bench/plan/g1_$g.sh
done
echo "=== all done $(date)"
