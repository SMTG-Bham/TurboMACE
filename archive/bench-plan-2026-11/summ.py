import json,glob,collections
rows=[]
for f in sorted(glob.glob("bench/baselines/plan-2026-11/*.jsonl")):
    for l in open(f):
        try: rows.append(json.loads(l))
        except: pass
for r in rows:
    m=r["metric"]; fd=r.get("fidelity",{})
    print(r["row"],r["package"],r["model"],r["precision"],r["atoms"],"t=%d"%r["threads"],r.get("tag",""),r["status"],
      "%.0f as/s %.1fms"%(m.get("atom_steps_per_s",0),m.get("ms_per_call",0)) if m.get("ms_per_call") else "",
      "fid=%s"%fd.get("ok") if fd else "", r["reason"][:80], "rss=%.0f"%m.get("peak_rss_mb",0),"n=%s"%r["samples"], "ft=%.1f"%m.get("first_call_s",0) if m.get("first_call_s") else "")
