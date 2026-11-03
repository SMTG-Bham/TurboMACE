cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
bash bench/plan/run.sh cueq python -m bench.plan.probe --package mt --precision fp32 --atoms 12675 --calls 2 2>&1 | grep -a PROBE | grep -a PROBE | grep -o "\"atoms\": [0-9]*\|\"status.*" | cut -c1-1500
