
import json, collections
bad=0; rows=[]
for ln,l in enumerate(open("results/s227_prewarm.jsonl"),1):
    try: rows.append(json.loads(l))
    except Exception as e:
        bad+=1; print("BAD", ln, len(l), str(e)[:70])
print("total rows", len(rows), "bad", bad)
by=collections.defaultdict(dict)
for r in rows: by[(r["arm"],r["tag"])][r["seed"]]=r["rho_max"]
print({k:len(v) for k,v in by.items()})
seeds=sorted({r["seed"] for r in rows})
maxd=0; worst=None
for s in seeds:
    for tag in ["R-C1s210","R-C0s210","R-C1ps211"]:
        try: vals=[by[("A",tag)][s],by[("B",tag)][s],by[("C",tag)][s]]
        except KeyError: continue
        d=max(vals)-min(vals)
        if d>maxd: maxd=d; worst=(s,tag,[round(v,4) for v in vals])
print("max cross-arm same-seed diff", maxd, worst)
import statistics as st
for arm in "ABC":
  for tag in ["R-C1s210","R-C0s210","R-C1ps211"]:
    v=[by[(arm,tag)][s] for s in seeds if s in by[(arm,tag)]]
    if v: print(arm,tag,len(v),round(min(v),3),round(max(v),3),round(st.median(v),3),round(max(v)/min(v),3))
