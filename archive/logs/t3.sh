cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
for n in 300000 1300000 2000000; do echo "== $n"
bash bench/plan/run.sh sx python -m bench.plan.probe --package sx-cap --atoms $n --calls 2 --sx-kw '{"allow_fixed_workspace":true}' 2>&1 | grep -a -v "^\[0x" | cut -c1-2500 | tail -3
done
