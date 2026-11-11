cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
for kw in '{"neighbor_skin":0.0}' '{"allow_fixed_workspace":true}'; do echo "== $kw"
bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms 2000000 --calls 1 --sx-kw "$kw" 2>&1 | grep -a -v "^\[0x" | cut -c1-1800 | tail -4
done
