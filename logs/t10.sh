cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms 1100000 --calls 1 2>&1 | grep -a PROBE | cut -c1-200
bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms 50000 --calls 2 2>&1 | grep -a -o '"peak_mem_mb[^,]*\|"status[^,]*\|"call_s[^]]*'
