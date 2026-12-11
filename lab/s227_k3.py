
import json
a=[json.loads(l) for l in open("results/s226_redispatch.jsonl")]
b=[]
for l in open("results/s227_prewarm.jsonl"):
    try:
        r=json.loads(l)
        if r["arm"]=="A": b.append(r)
    except: pass
print("s226 rows", len(a), "s227-A", len(b))
ka={(r["tag"],r["seed"]):r["rho_max"] for r in a}
kb={(r["tag"],r["seed"]):r["rho_max"] for r in b}
common=set(ka)&set(kb)
print("common", len(common), "maxdiff", max(abs(ka[k]-kb[k]) for k in common))
