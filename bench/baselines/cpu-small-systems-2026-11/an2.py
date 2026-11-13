import json, sys, statistics as st
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
A=[r for r in rows if r["tag"].startswith("A:") and r["mode"]=="graph" and "profile" in r]
for prec in ("fp64","fp32"):
  for t in (16,8,1):
    print(f"### {prec} {t} threads (ms; F+B per op, stages summed)")
    print("| case | call | engine | conv | linear | elem_linear | symcon | zbl | other ops | stages sum | stages: zero_grad+dE_dvec+harm+geom+halo+forces+virial |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ("H2O","C6H6","ZnO-4","SrTiO3-5","SrTiO3-40"):
      sel=[r["profile"] for r in A if r["case"]==c and r["precision"]==prec and r["threads"]==t]
      if not sel: continue
      m=lambda f: st.median(f(p) for p in sel)
      op=lambda k: m(lambda p: p["fwd_ms"].get(k,0)+p["bwd_ms"].get(k,0))
      ops=sorted({k for p in sel for k in p["fwd_ms"]})
      main=("conv","linear","elem_linear","symcon","zbl")
      other=sum(op(k) for k in ops if k not in main)
      stg=m(lambda p: sum(p["stages_ms"].values()))
      print(f"| {c} | {m(lambda p:p['wall_ms']):.3f} | {m(lambda p:p['engine_ms']):.3f} | "+" | ".join(f"{op(k):.3f}" for k in main)+f" | {other:.3f} | {stg:.3f} | |")
# fixed-cost floor from tiny cases: unprofiled medians
print("### unprofiled graph-mode medians of the smallest cases")
for prec in ("fp64","fp32"):
  for c in ("H2O","C6H6","ZnO-4","SrTiO3-5"):
    out=[]
    for t in (1,2,4,8,16):
      v=[r["unprofiled"]["median_ms"] for r in rows if r["tag"].startswith("A:") and r["mode"]=="graph" and r["case"]==c and r["precision"]==prec and r["threads"]==t]
      out.append(f"t{t} {st.median(v):.3f}")
    print(prec,c," ".join(out))
# all 40-atom per-process medians in stage A, 16 threads
for prec in ("fp64","fp32"):
  for mode in ("graph","compute","ase"):
    v=sorted(r["unprofiled"]["median_ms"] for r in rows if r["tag"].startswith("A:") and r["case"]=="SrTiO3-40" and r["precision"]==prec and r["threads"]==16 and r["mode"]==mode)
    print("A 40-atom 16 thr",prec,mode,[round(x,3) for x in v])
# first-call
for prec in ("fp64","fp32"):
  v=[r["first_ms"] for r in rows if r["tag"].startswith("B:default") and r["case"]=="SrTiO3-40" and r["precision"]==prec and r["mode"]=="graph"]
  print("first call 40 atoms 16thr graph",prec,[round(x) for x in v])
# thread-count dependence of tau for 40 atoms in B/default: min per-call range
