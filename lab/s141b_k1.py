#!/usr/bin/env python
"""S141b — instrument control for the leg-B class completion (GPU, spark). AMENDMENT 1, declared before this run.

AMENDMENT 1 (declared defect in leg B, committed before this run): lab/s141_blind_profile.py froze K1 as
K1_TARGETS = {("L1/12", "L1/33", "L2/49")} — a set containing ONE TUPLE, not three strings — so the K1 repeat
control never fired on any row and the leg's summary reported instrument_ok=False with k1=[]. The 46 class
measurements themselves are unaffected (they were recorded ok with anchors at rho against a whole-model fp64
anchor, k2_anchor_rel=0.0 on L1/12); only the repeat control is missing. This script supplies exactly that
missing control on the three frozen rows and nothing else. No class number is recomputed or changed here.

Frozen control: for each of L1/12, L1/33, L2/49, run the shipped-default B arm twice and require bit-identical
outputs (torch.equal). Additionally repeat the fp64 anchor on L1/12 and require relative difference <= 1e-9.
Frozen branch: K1_CONTROL_OK if all three repeats are bit-identical and the anchor repeat passes;
K1_CONTROL_FAILED otherwise. If K1_CONTROL_FAILED, the leg-B class claims are declared instrument-unverified.
"""
import importlib.util
import json
import os
import time

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
RES = os.path.expanduser("~/kb-lab/results")
OUT = os.path.join(RES, "s141b_k1.json")
TASKS = [(1, 12), (1, 33), (2, 49)]
ROWS_JSON = os.path.join(RES, "s141_blind_rows.json")


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_task(level, pid):
    base = os.path.join(KB, "level%d" % level)
    for f in sorted(os.listdir(base)):
        if f.startswith("%d_" % pid) and f.endswith(".py"):
            return os.path.join(base, f)
    raise FileNotFoundError("level%d/%d" % (level, pid))


def run(model, ins, dtype, cfg):
    torch.backends.cudnn.allow_tf32 = cfg[0]
    torch.backends.cuda.matmul.allow_tf32 = cfg[1]
    m = model.to(dtype=dtype)
    xs = [x.to(dtype=dtype) if torch.is_tensor(x) else x for x in ins]
    with torch.no_grad():
        return m(*xs)


def main():
    torch.cuda.init()
    wanted = {"L%d/%d" % t for t in TASKS}
    present = {r["task"] for r in json.load(open(ROWS_JSON))}
    missing = wanted - present
    rows = []
    for level, pid in TASKS:
        tid = "L%d/%d" % (level, pid)
        rec = dict(task=tid)
        if tid in missing:
            rec["status"] = "not_in_leg_b"; rows.append(rec); continue
        path = find_task(level, pid)
        torch.manual_seed(0)
        mod = load_task(path)
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        inputs = mod.get_inputs()
        model = mod.Model(*init).cuda().eval()
        ins = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
        a = run(model, ins, torch.float32, (True, True))
        b = run(model, ins, torch.float32, (True, True))
        rec["k1_bit_identical"] = bool(torch.equal(a, b))
        rec["status"] = "ok"
        if tid == "L1/12":
            x1 = run(model, ins, torch.float64, (False, False))
            x2 = run(model, ins, torch.float64, (False, False))
            den = float(x1.abs().max().item()) or 1.0
            rec["k2_anchor_rel"] = float((x1 - x2).abs().max().item()) / den
        del model, ins, inputs, a, b
        torch.cuda.empty_cache()
        rows.append(rec)
    ok = [r for r in rows if r.get("status") == "ok"]
    all_bit = len(ok) == len(TASKS) and all(r.get("k1_bit_identical") for r in ok)
    k2 = next((r.get("k2_anchor_rel") for r in rows if "k2_anchor_rel" in r), None)
    branch = "K1_CONTROL_OK" if (all_bit and k2 is not None and k2 <= 1e-9) else "K1_CONTROL_FAILED"
    out = dict(date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), amendment=1, rows=rows,
               k1_all_bit_identical=all_bit, k2_anchor_rel=k2, branch=branch)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
