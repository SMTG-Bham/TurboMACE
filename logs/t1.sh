cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms 1100000 --calls 1 2>&1 | grep -a -v "^\[0x" | tail -15
