D=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-c/bench/plan
for p in sx-cap sx-thr; do bash $D/case.sh 16 $p --row TEST --atoms 135 --prec fp64 --out $D/test.jsonl --samples 4 2>&1 | grep -v -E "^(bear|GCC|ICU|Open|node)" | tail -12; done
