cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
run(){ echo "== $1 $2"; bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms $2 --calls 1 --sx-kw "$1" 2>&1 | grep -a -v "^\[0x" | cut -c1-300 | tail -3; }
run '{"allow_fixed_workspace":true}' 1300000
run '{"allow_fixed_workspace":true,"neighbor_skin":0.0}' 1300000
