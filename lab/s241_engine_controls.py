#!/usr/bin/env python3
"""s241 — D21: warming / allocator control on T1's compiled-engine split.

PREREG: lab/s241_prereg.md, committed BEFORE this runner existed (739a0c0).
Frozen rule restated here so a script-only reader can check it:
  R1 split rate per arm with exact binomial CI; CTRL is the reference (s239 4:4).
  R2 PW unanimous AND CTRL 4:4-like mixed -> WARMING_OWNS_SPLIT
  R3 AL unanimous while CTRL mixed -> ALLOCATOR_OWNS_SPLIT
  R4 both mixed -> COIN_FLIP_UNEXPLAINED
  R5 any NONE compute key -> instrument failure (arm re-run once, recorded).
Arms: CTRL (dummy forward on same input), PW (dummy forward on disjoint small input),
AL (CTRL + ~2 GiB retained dummy allocation). 12 fresh processes per arm.
Writes results/s241_engine_controls.{jsonl,summary.json}, results/s241_rows/*.json.
"""
import hashlib, importlib.util, json, math, os, subprocess, sys, time

LAB = os.path.expanduser("~/kb-lab")
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
TASKS = os.path.join(LAB, "tasks")
RES = os.path.join(LAB, "results")
OUT = os.path.join(RES, "s241_engine_controls.jsonl")
SUM = os.path.join(RES, "s241_engine_controls_summary.json")
ROWDIR = os.path.join(RES, "s241_rows")

TID, LEVEL, PID = "T1", "2", 34
ARMS = ["CTRL", "PW", "AL"]
N_REPS = 12
COMPUTE_PAT = ("implicit_gemm","cutlass","winograd","magma","s1688","sgemm","xmma","engines_precompiled::",
               "triton_","ampere_","sm80_","sm90_","sm120_","dgrad","wgrad","fprop","normalization","layernorm")
PLUMBING_PAT = ("nchwToNhwc","nhwcToNchw","Memset","copy","elementwise","RowwiseMoments","ComputeFusedParams")

def load_task(path):
    nm = "kb_" + os.path.basename(path).replace(".py","-").replace("-","_")
    spec = importlib.util.spec_from_file_location(nm, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def find_pid_filename(level, pid):
    d = os.path.join(TASKS, "level"+str(level))
    hits = [fn for fn in sorted(os.listdir(d)) if fn.endswith(".py") and fn.split("_")[0].isdigit() and int(fn.split("_")[0])==int(pid)]
    return hits[0] if len(hits)==1 else None

def first_tensor(o):
    import torch
    if isinstance(o, torch.Tensor): return o
    if isinstance(o,(list,tuple)):
        for v in o:
            t=first_tensor(v)
            if t is not None: return t
    return None

def cast(x, dtype):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x,(list,tuple)): return type(x)(cast(v,dtype) for v in x)
    return x

def out_hash(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:32]

def census(prof):
    import torch
    rows=[]
    for e in prof.events():
        if getattr(e,"device_type",None)!=torch.autograd.DeviceType.CUDA: continue
        name=e.name or e.key or "UNKNOWN"
        if name in ("cudaLaunchKernel","cudaDeviceSynchronize"): continue
        t=float(getattr(e,"device_time_total",0.0) or getattr(e,"cuda_time_total",0.0) or 0.0)
        rows.append((name,t))
    total=sum(t for _,t in rows) or 1.0
    ranked=sorted(rows,key=lambda kv:-kv[1])
    comp=[(k,t) for k,t in ranked if any(p in k for p in COMPUTE_PAT) and not any(p in k for p in PLUMBING_PAT)]
    return {"compute_argmax_name": comp[0][0] if comp else "NONE",
            "share": (comp[0][1]/total) if comp else 0.0,
            "compute_names":[k for k,_ in comp[:6]],
            "top_raw": ranked[0][0] if ranked else "NONE"}

def child(name, arm, rep, rowpath):
    import torch
    rec={"tid":TID,"level":LEVEL,"pid":PID,"name":name,"arm":arm,"rep":rep,"status":None}
    t0=time.time()
    try:
        torch.cuda.init()
        path=os.path.join(TASKS,"level"+LEVEL,name)
        if not os.path.exists(path): raise FileNotFoundError(name)
        rec["task_sha256"]=hashlib.sha256(open(path,"rb").read()).hexdigest()
        rec.update({"torch":torch.__version__,"cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
                    "cudnn_benchmark":bool(torch.backends.cudnn.benchmark),
                    "cudnn_deterministic":bool(torch.backends.cudnn.deterministic),
                    "cudnn_allow_tf32":bool(torch.backends.cudnn.allow_tf32),
                    "matmul_allow_tf32":bool(torch.backends.cuda.matmul.allow_tf32)})
        mod=load_task(path)
        torch.manual_seed(1234)
        model=mod.Model(*mod.get_init_inputs()).cuda()
        inputs=[cast(x,torch.float32) for x in mod.get_inputs()]
        model=model.to(device="cuda",dtype=torch.float32).eval()
        model=torch.compile(model)
        dummy=None
        if arm in ("CTRL","AL"):
            with torch.no_grad(): dummy=first_tensor(model(*inputs))
        elif arm=="PW":
            x0=inputs[0]
            small=torch.randn((1,)+tuple(x0.shape[1:]),device="cuda",dtype=torch.float32)
            alt=[small]+inputs[1:]
            with torch.no_grad(): dummy=first_tensor(model(*alt))
        holder=None
        if arm=="AL":
            free,total=torch.cuda.mem_get_info()
            n=int(min(2*(1024**3), 0.5*free)//4)
            holder=torch.empty(n,device="cuda",dtype=torch.float32)
            rec["alloc_bytes"]=n*4
        from torch.profiler import profile, ProfilerActivity
        with torch.no_grad():
            o=first_tensor(model(*inputs))
        rec["out_hash"]=out_hash(o); rec["finite"]=bool(torch.isfinite(o).all())
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                first_tensor(model(*inputs))
        torch.cuda.synchronize()
        rec["engine"]=census(prof)
        rec["status"]="ok"; rec["wall_s"]=round(time.time()-t0,1)
        del o,dummy,holder
        torch.cuda.empty_cache()
    except Exception as ex:
        if rec["status"] is None:
            rec.update({"status":"error","error":"%s:%s"%(type(ex).__name__,str(ex)[:300])})
        rec.setdefault("wall_s",round(time.time()-t0,1))
    open(rowpath,"w").write(json.dumps(rec)+"\n")
    print("WROTE "+rowpath,flush=True)

def binom_ci(k,n):
    # Clopper-Pearson via incomplete beta by bisection on beta cdf (stdlib only)
    def betacdf(x,a,b):
        # regularized incomplete beta, series/continued fraction (Numerical Recipes style)
        if x<=0: return 0.0
        if x>=1: return 1.0
        lbeta=math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b)
        front=math.exp(math.log(x)*a+math.log(1-x)*b-lbeta)/a
        f,c,d=1.0,1.0,0.0
        for i in range(0,300):
            m=i//2
            if i==0: num=1.0
            elif i%2==0: num=(0.5-m)*(a+b+m-1)*x/((a+2*m-1)*(a+2*m))
            else: num=-(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))
            d=1.0+num*d
            if abs(d)<1e-30: d=1e-30
            d=1.0/d
            c=1.0+num/c
            if abs(c)<1e-30: c=1e-30
            f*=c*d
            if abs(1.0-c*d)<1e-10: break
        return front*f if x<(a+1)/(a+b+2) else 1.0-betacdf(1-x,b,a)
    lo=0.0 if k==0 else 0.5*(1-betacdf_inv(0.95,2*k,2*(n-k+1)))
    hi=1.0 if k==n else 0.5*betacdf(0.95,2*(k+1),2*(n-k))
    return lo,hi

def betacdf_inv(p,a,b):
    lo,hi=0.0,1.0
    for _ in range(80):
        mid=(lo+hi)/2
        if _betacdf(mid,a,b)<p: lo=mid
        else: hi=mid
    return (lo+hi)/2

def _betacdf(x,a,b):
    if x<=0: return 0.0
    if x>=1: return 1.0
    lbeta=math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b)
    front=math.exp(math.log(x)*a+math.log(1-x)*b-lbeta)/a
    f,c,d=1.0,1.0,0.0
    for i in range(300):
        m=i//2
        if i==0: num=1.0
        elif i%2==0: num=(0.5-m)*(a+b+m-1)*x/((a+2*m-1)*(a+2*m))
        else: num=-(a+m)*(a+b+m)*x/((a+2*m)*(a+2*m+1))
        d=1.0+num*d
        if abs(d)<1e-30: d=1e-30
        d=1.0/d
        c=1.0+num/c
        if abs(c)<1e-30: c=1e-30
        f*=c*d
        if abs(1.0-c*d)<1e-10: break
    return front*f if x<(a+1)/(a+b+2) else 1.0-_betacdf(1-x,b,a)

def parent():
    os.makedirs(ROWDIR,exist_ok=True)
    prereg=os.path.join(os.path.dirname(os.path.abspath(__file__)),"s241_prereg.md")
    prereg_sha=hashlib.sha256(open(prereg,"rb").read()).hexdigest()
    fn=find_pid_filename(LEVEL,PID)
    if fn is None: raise SystemExit("UNRESOLVED pid %s"%PID)
    rows,fails=[],[]
    for arm in ARMS:
        for rep in range(N_REPS):
            rp=os.path.join(ROWDIR,"%s_%s_r%d.json"%(TID,arm,rep))
            if os.path.exists(rp): os.remove(rp)
            cmd=[PY,os.path.abspath(__file__),"--child",fn,arm,str(rep),rp]
            try: p=subprocess.run(cmd,capture_output=True,text=True,timeout=1200)
            except subprocess.TimeoutExpired:
                fails.append({"cell":rp,"err":"timeout"}); continue
            if not os.path.exists(rp):
                fails.append({"cell":rp,"err":(p.stderr or "")[-400:]}); continue
            rows.append(json.loads(open(rp).read().splitlines()[0]))
    ok=[r for r in rows if r.get("status")=="ok"]
    table={}
    for r in ok:
        e=table.setdefault(r["arm"],{"engines":[],"hashes":[],"none":0})
        e["engines"].append(r["engine"]["compute_argmax_name"])
        e["hashes"].append(r["out_hash"])
        if r["engine"]["compute_argmax_name"]=="NONE": e["none"]+=1
    arm_sum={}
    for arm,v in table.items():
        cnt={}
        for n in v["engines"]: cnt[n]=cnt.get(n,0)+1
        top=max(cnt,key=cnt.get); k=cnt[top]; n=len(v["engines"])
        lo,hi=binom_ci(k,n) if n else (None,None)
        arm_sum[arm]={"n":n,"engine_counts":cnt,"majority":top,"majority_frac":round(k/n,4) if n else None,
                      "ci95":[round(lo,4),round(hi,4)] if n else None,
                      "distinct_hashes":len(set(v["hashes"])),"none_keys":v["none"]}
    ctrl=arm_sum.get("CTRL",{}); pw=arm_sum.get("PW",{}); al=arm_sum.get("AL",{})
    ctrl_mixed=bool(ctrl.get("n") and len(ctrl.get("engine_counts",{}))>=2)
    pw_unanimous=bool(pw.get("n") and pw.get("majority_frac")==1.0)
    al_unanimous=bool(al.get("n") and al.get("majority_frac")==1.0)
    none_any=any(v.get("none_keys",0)>0 for v in arm_sum.values())
    if none_any:
        verdict,why="INSTRUMENT_NONE_KEY","a process produced NONE compute key"
    elif ctrl_mixed and pw_unanimous:
        verdict,why="WARMING_OWNS_SPLIT","PW unanimous while CTRL mixed"
    elif ctrl_mixed and al_unanimous:
        verdict,why="ALLOCATOR_OWNS_SPLIT","AL unanimous while CTRL mixed"
    elif ctrl_mixed and not pw_unanimous and not al_unanimous:
        verdict,why="COIN_FLIP_UNEXPLAINED","all three arms mixed"
    else:
        verdict,why="CTRL_NOT_MIXED","CTRL did not reproduce the s239 split"
    summary={"prereg_sha":prereg_sha,"task":{"tid":TID,"level":LEVEL,"pid":PID,"name":fn},
             "arms":ARMS,"n_reps":N_REPS,"n_rows":len(rows),"n_ok":len(ok),"n_fail":len(fails)+len(rows)-len(ok),
             "arm_summary":arm_sum,"verdict":verdict,"verdict_reason":why,"fails":fails[:8]}
    with open(OUT,"w") as fh:
        for r in rows: fh.write(json.dumps(r)+"\n")
    json.dump(summary,open(SUM,"w"),indent=1)
    print(json.dumps({"verdict":verdict,"reason":why,"n_ok":len(ok),"n_fail":summary["n_fail"]},indent=1))
    for a in ARMS: print(a, arm_sum.get(a))

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--child": child(*sys.argv[2:])
    else: parent()
