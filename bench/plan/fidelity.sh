#!/bin/bash
# Fidelity gate: E/F/S of every package/precision on a 135-atom SrTiO3 cell vs mace-torch fp64 (dumps in build/fid)
W=/rds/projects/s/scanlodo-sse-workflows/TurboMACE/bench-plan-b; mkdir -p $W/build/fid
p() { bash $W/bench/plan/run.sh $1 python -m bench.plan.probe --package $2 --precision $3 --atoms 135 --calls 1 --dump $W/build/fid/$2-$3.npz 2>&1 | grep PROBE_JSON | cut -c1-260; }
p tm mt fp64
for prec in fp32 fp64; do
  p tm tm $prec; p tm tm-tiled $prec; p tm mt $prec; p cueq mt-cueq $prec; p sx sx-cap $prec; p sx sx-thr $prec
done
bash $W/bench/plan/run.sh tm python $W/bench/plan/fid_compare.py
