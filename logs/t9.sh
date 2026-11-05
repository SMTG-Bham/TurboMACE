cd /rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b
T=logs/tst; mkdir -p $T; rm -f $T/*
bash bench/plan/run.sh tm python -m bench.plan.fill --package tm --precision fp32 --atoms 5000 --row C2 --calls 2 --out $T/c2tm.jsonl 2>&1 | tail -2
bash bench/plan/run.sh sx python -m bench.plan.fill --package sx-cap --precision fp32 --atoms 5000 --row C2 --calls 2 --out $T/c2sx.jsonl 2>&1 | tail -2
bash bench/plan/run.sh tm python bench/plan/c4_worker.py --elements 8 --precision fp64 --tol 1e-7 --n 4 --samples 3 --save-ref $T/ref8.npz 2>&1 | tail -3 | cut -c1-600
bash bench/plan/run.sh tm python bench/plan/c4_worker.py --elements 8 --precision fp32 --tol 1e-5 --n 4 --samples 3 --ref $T/ref8.npz 2>&1 | tail -3 | cut -c1-900
