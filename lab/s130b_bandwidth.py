#!/usr/bin/env python3
"""s130b: measured memory ceiling on this box (for the derived coordinate in s130). Post-hoc probe, not a prereg clause."""
import json, subprocess, sys, time
import numpy as np, torch
N = 512 * 1024 * 1024 // 4
x = torch.rand(N, device="cuda"); y = torch.empty_like(x)
flush = torch.zeros(128 * 1024 * 1024 // 4, device="cuda")
def timeit(fn, reps=7):
    for _ in range(3): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(reps):
        flush.zero_(); torch.cuda.synchronize()
        a=torch.cuda.Event(True); b=torch.cuda.Event(True); a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b)/1000.0)
    return float(np.median(ts)), float(np.std(ts, ddof=1)/np.median(ts))
med_copy, cv_copy = timeit(lambda: y.copy_(x))
med_zero, cv_zero = timeit(lambda: y.zero_())
out = dict(date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), bytes_per_tensor=N*4,
           copy_med_s=med_copy, copy_cv=cv_copy, copy_gbs=2*N*4/med_copy/1e9,
           zero_med_s=med_zero, zero_cv=cv_zero, write_gbs=N*4/med_zero/1e9,
           smi=subprocess.run(["nvidia-smi","--query-gpu=clocks.sm,power.draw,temperature.gpu","--format=csv,noheader"],capture_output=True,text=True).stdout.strip(),
           provenance="measured on spark GB10 this tick; used as the ceiling for the L1/7 write-bandwidth reading")
print(json.dumps(out))
open("results/s130b_bandwidth.json","w").write(json.dumps(out, indent=1))
