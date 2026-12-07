#!/usr/bin/env python
"""s184_dupid_repair.py — repair the duplicate-id key in the s180/s183b 53-row population and re-measure the two
level2 cells, so the 27/53 headline becomes a clean distinct-task count.

PREREG (frozen before any row; commit precedes the run).

Defect being repaired (declared in s183/s183b): the population was keyed by problem_id alone and find_task()
returned sorted(glob("level*/%d_*.py"))[0], i.e. the level1 file. The s105c map carries FOUR rows for the
74/79 pair — level1/74 conv_transposed_1D_dilated, level2/74 ConvTranspose3d_LeakyReLU..., level1/79
conv_transposed_1D_asymmetric..., level2/79 Conv3d_Multiply_InstanceNorm... — and the s180 population included
all four. So the two level2 cells were measured against their level1 twins and are duplicates of measurements
already in the count (same rho to 4 decimals: 3.2248 for 74, 3.1065 for 79).

Question. Does the corrected distinct-task count stay inside the s183b process band, and do the level2 tasks
themselves exceed a 1e-4 gate?

Population (by rule, from committed artifacts): the two level2 rows above (measured fresh, own anchors) plus
their two level1 twins (tie-out cells). Key = (level, problem_id). Anchors: fp64 model output, seed 1234,
computed once per key into /tmp/s184_anchors; the level1 anchors are copied from /tmp/s183_anchors, which
s183b computed under the same protocol with find_task() = level1.

Frozen scoring (written before any number):
  C1 DUPLICATE CONFIRMED: for each level1 twin, this run's rho_pe reproduces the s183b cell within 5%; and the
     s183b cell for the level2 key equals the level1 twin's value to <1e-9 (the duplicate claim, checked not
     assumed). If either fails => KEY_DEFECT_NOT_REPRODUCED (instrument failure, no count claim).
  C2 CORRECTED COUNT: distinct tasks = 51 (53 cells minus the 2 duplicated cells), exceeding = 25 (the s183b
     exceedances minus the 2 duplicated cells) + the number of level2 cells exceeding at 1e-4. Report both the
     count and the per-cell level2 verdicts. If a level2 cell exceeds, the count rises; if not, it stays 25.
  C3 BAND: the corrected count is reported against the s183b two-process band (spread max 1.035, 0 verdict
     flips), so it is a count over a declared process band, not a point.

Non-claims: two cells, one fresh process each; the level2 tasks are composites (ConvTranspose3d+LeakyReLU+...,
Conv3d+InstanceNorm+...) so the reference call is not a single conv; the count's carrier claim is unchanged.
"""
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
MAP = os.path.join(RES, "s105c_map_join.json")
S183B = os.path.join(RES, "s183b_definition_count.jsonl")
OUT = os.path.join(RES, "s184_dupid_repair.jsonl")
SUM = os.path.join(RES, "s184_dupid_repair_summary.json")
ANCHOR_DIR = "/tmp/s184_anchors"
OLD_ANCHORS = "/tmp/s183_anchors"
PY = sys.executable
ARM = os.path.join(HERE, "s184_arm.py")
KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")

PAIRS = [("L2", 2, 74), ("L2", 2, 79), ("L1", 1, 74), ("L1", 1, 79)]


def find_task(level, pid):
    return sorted(glob.glob(os.path.join(KB, "level%d" % level, "%d_*.py" % pid)))[0]


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "-").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run64(model, inputs):
    model = model.to(device="cuda", dtype=torch.float64).eval()
    with torch.no_grad():
        xs = [x.to("cuda", torch.float64) if isinstance(x, torch.Tensor) and x.is_floating_point()
              else (x.cuda() if isinstance(x, torch.Tensor) else x) for x in inputs]
        return first_tensor(model(*xs))


def main():
    torch.cuda.init()
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    arm_sha = hashlib.sha256(open(ARM, "rb").read()).hexdigest()
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    summary = {"prereg_sha": prereg_sha, "arm_sha": arm_sha, "anchors": {}, "cells": []}

    for tag, level, pid in PAIRS:
        dst = os.path.join(ANCHOR_DIR, "L%d_%d.npy" % (level, pid))
        if os.path.exists(dst):
            summary["anchors"][tag] = int(np.load(dst, mmap_mode="r").shape[0])
            continue
        src = os.path.join(OLD_ANCHORS, "%d.npy" % pid)
        if level == 1 and os.path.exists(src):
            shutil.copyfile(src, dst)
        else:
            mod = load_task(find_task(level, pid))
            torch.manual_seed(1234)
            model = mod.Model(*mod.get_init_inputs()).cuda()
            inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
            x64 = run64(model, inputs)
            np.save(dst, x64.reshape(-1).cpu().numpy())
            del model, inputs, x64
            torch.cuda.empty_cache()
        summary["anchors"][tag] = int(np.load(dst, mmap_mode="r").shape[0])
        print("anchor", tag, summary["anchors"][tag], flush=True)

    env = dict(os.environ)
    env["S184_ANCHOR_DIR"] = ANCHOR_DIR
    if os.path.exists(OUT):
        os.remove(OUT)
    for tag, level, pid in PAIRS:
        subprocess.run([PY, ARM, str(level), str(pid), "b0", OUT], capture_output=True, text=True,
                       timeout=2400, env=env)

    rows = [json.loads(l) for l in open(OUT)]
    summary["cells"] = rows
    ok = {(r["level"], r["problem_id"]): r for r in rows if r.get("status") == "ok"}
    summary["n_cells"], summary["n_ok"] = len(rows), len(ok)

    s183b = {}
    for l in open(S183B):
        r = json.loads(l)
        if r.get("status") == "ok":
            s183b[int(r["problem_id"])] = r

    map_rows = json.load(open(MAP))["rows"]
    map_by_key = {(int(r["level"]), int(r["problem_id"])): r for r in map_rows}

    c1 = {}
    for tag, level, pid in PAIRS:
        cell = ok.get((level, pid))
        twin = s183b.get(pid)
        rec = {"tag": tag, "measured": bool(cell), "recorded_map_rho": map_by_key.get((level, pid), {}).get("rho_strict")}
        if cell and twin:
            g = cell["gates"]["0.0001"]
            rec["rho_pe"] = g["rho_pe"]
            rec["n_over_pe"] = g["n_over_pe"]
            rec["engine_candidates"] = cell.get("engine_candidates")
            if level == 1:
                rec["s183b_rho_pe"] = twin["gates"]["0.0001"]["rho_pe"]
                rec["repro_rel"] = abs(g["rho_pe"] - twin["gates"]["0.0001"]["rho_pe"]) / max(twin["gates"]["0.0001"]["rho_pe"], 1e-12)
            else:
                l1 = ok.get((1, pid))
                if l1:
                    l1rho = l1["gates"]["0.0001"]["rho_pe"]
                    rec["duplicate_check_rel"] = abs(twin["gates"]["0.0001"]["rho_pe"] - l1rho) / max(l1rho, 1e-12)
                    rec["duplicated_cell_equals_twin"] = bool(rec["duplicate_check_rel"] < 1e-9)
        c1[tag] = rec
    summary["c1"] = c1

    l1_repro = [v for k, v in c1.items() if k.startswith("L1") and "repro_rel" in v]
    dup_ok = [v for k, v in c1.items() if k.startswith("L2") and v.get("duplicated_cell_equals_twin")]
    summary["c1_l1_repro_n"] = sum(1 for v in l1_repro if v["repro_rel"] <= 0.05)
    summary["c1_l1_n"] = len(l1_repro)
    summary["c1_dup_confirmed_n"] = len(dup_ok)
    summary["c1_verdict"] = ("DUPLICATE_CONFIRMED" if (summary["c1_l1_repro_n"] == summary["c1_l1_n"] and
                                                       summary["c1_dup_confirmed_n"] == 2) else "KEY_DEFECT_NOT_REPRODUCED")

    base_exceed = 25
    l2_exceed = 0
    l2_detail = {}
    for tag, level, pid in PAIRS:
        if level != 2:
            continue
        cell = ok.get((level, pid))
        if not cell:
            l2_detail[tag] = {"exceed": None, "status": "missing"}
            continue
        g = cell["gates"]["0.0001"]
        ex = g["n_over_pe"] > 0
        l2_detail[tag] = {"exceed": bool(ex), "rho_pe": g["rho_pe"], "frac": g["frac_pe"],
                          "rho_proxy": g["rho_proxy"], "engine_candidates": cell.get("engine_candidates")}
        l2_exceed += int(ex)
    summary["c2_l2_detail"] = l2_detail
    summary["c2_distinct_tasks"] = 51
    summary["c2_base_exceed"] = base_exceed
    summary["c2_level2_exceed"] = l2_exceed
    summary["c2_corrected_count"] = base_exceed + l2_exceed
    summary["c2_verdict"] = "COUNT_CORRECTED" if summary["c1_verdict"] == "DUPLICATE_CONFIRMED" else "COUNT_UNVERIFIED"
    summary["c3_band"] = {"process_spread_max": 1.035, "verdict_flips": 0, "source": "s183b"}
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("c1_verdict", "c1_l1_repro_n", "c1_dup_confirmed_n",
                                                          "c2_distinct_tasks", "c2_level2_exceed",
                                                          "c2_corrected_count", "c2_verdict", "wall_s")}))


if __name__ == "__main__":
    main()
