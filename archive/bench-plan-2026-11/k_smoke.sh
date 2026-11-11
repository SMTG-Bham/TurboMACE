cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-run2-k
for v in 'nonlinear|[["K6","gate"]]|tm' 'embedding|[["K6","embedding"],["K6","embedding_per_system"]]|tm' 'agnesi|[["K7","zbl"],["K7","agnesi"]]|mt' 'agnesi|[["K7","zbl"],["K7","agnesi"]]|tm' 'soft|[["K7","zbl"],["K7","soft"]]|mt'; do
 IFS='|' read var w p <<< "$v"
  C="{\"package\":\"$p\",\"precision\":\"fp32\",\"cfg\":{\"variant\":\"$var\",\"C\":32,\"lmax\":3,\"corr\":3,\"n\":3},\"want\":$w}"
  bash bench/plan/k_run.sh "$C" 2>&1 | grep -E "^K|Error|rror"
done
