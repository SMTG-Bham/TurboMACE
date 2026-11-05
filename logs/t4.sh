cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
export PROBE_NOWATCH=1
run(){ echo "== $1 $2"; bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms $2 --calls 2 --sx-kw "$1" 2>&1 | grep -a -v "^\[0x" | cut -c1-400 | tail -3; }
run '{"allow_fixed_workspace":true}' 1300000
run '{}' 1100000
