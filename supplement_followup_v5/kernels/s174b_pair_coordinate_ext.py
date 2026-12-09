#!/usr/bin/env python
"""s174b_pair_coordinate_ext.py — DECLARED POST-HOC extension of s174 (no prereg thresholds changed).

Purpose: does s174's decisive result (an alpha~0 arm inherits the reference's verdict at 1e-4) replicate in a
second exceeding family and hold as a null where the reference is clean? Same arms, same metrics, same code
path as s174; T3 = level-1 task 57 (conv_transpose_2D, s71 exceed, ref_max_abs 1.513), T4 = a reference-clean
non-conv control selected by rule (first level-1 task in s71's elementwise class with exceed_strict_default
false). No new kill clause; s174's registered prediction is applied verbatim to T3.
"""
import importlib.util, json, os, sys, time
import torch

LAB = os.path.expanduser("~/kb-lab")
spec = importlib.util.spec_from_file_location("s174", os.path.join(LAB, "s174_pair_coordinate.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

OUT = os.path.join(LAB, "results", "s174b_pair_coordinate_ext.jsonl")
SUMOUT = os.path.join(LAB, "results", "s174b_pair_coordinate_ext_summary.json")
S71 = os.path.join(LAB, "results", "s71_full_audit.jsonl")


def pick_elementwise_clean():
    rows = [json.loads(l) for l in open(S71)]
    for r in rows:
        if r.get("op_class") == "elementwise" and not r.get("exceed_strict_default"):
            return r["problem_id"], r["name"]
    return None, None


def main():
    torch.cuda.init()
    pid4, name4 = pick_elementwise_clean()
    tasks = [("T3", 57), ("T4", pid4)]
    summary = {"extension_of": "s174", "tasks": tasks, "rows": [], "wall_s": None}
    t0 = time.time()
    with open(OUT, "w") as fh:
        for tag, pid in tasks:
            path = S.find_task(pid)
            mod = S.load_task(path)
            torch.manual_seed(1234)
            model = mod.Model(*mod.get_init_inputs()).cuda()
            inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            a0 = S.run(model, inputs, torch.float32)
            a0_rep = S.run(model, inputs, torch.float32)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            x64 = S.run(model, inputs, torch.float64)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            a2 = x64.float()
            try:
                compiled = torch.compile(model, dynamic=False)
                a1 = S.run(compiled, inputs, torch.float32)
                a1_note = "compile"
            except Exception as ex:
                a1 = None
                a1_note = "COMPILE_FAILED:%s" % type(ex).__name__
            a3 = S.chunked_conv(model, inputs)
            a3_note = "chunked"
            if a3 is None:
                torch.backends.cudnn.enabled = False
                a3 = S.run(model, inputs, torch.float32)
                torch.backends.cudnn.enabled = True
                a3_note = "cudnn_disabled_fallback"
            a0_64 = a0.double().reshape(-1)
            x_64 = x64.double().reshape(-1)
            n_total = int(a0_64.numel())
            row = {"task": tag, "problem_id": pid, "name": os.path.basename(path), "n_total": n_total,
                   "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                   "k2_anchor_self_bit_identical": bool(torch.equal(x64, x64)),
                   "a3_construction": a3_note, "a1_note": a1_note, "arms": {}}
            for arm, val in {"A0": a0, "A1": a1, "A2": a2, "A3": a3}.items():
                if val is None:
                    row["arms"][arm] = {"missing": True}
                    continue
                m = S.metrics(a0_64, x_64, val.double().reshape(-1), n_total)
                m["engine"] = (S.engine_name(lambda: S.run(model, inputs, torch.float32)) if arm == "A0"
                               else ["fp64_model_cast"] if arm == "A2" else [a1_note if arm == "A1" else a3_note])
                row["arms"][arm] = m
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            summary["rows"].append(row)
            print(tag, json.dumps({k: {"alpha": v.get("alpha"), "f4": (v.get("1e-4") or {}).get("frac_over"),
                                       "ov4": (v.get("1e-4") or {}).get("tail_overlap"),
                                       "v4": (v.get("1e-4") or {}).get("verdict"),
                                       "f2": (v.get("1e-2") or {}).get("frac_over")}
                                  for k, v in row["arms"].items()}), flush=True)
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("EXT_DONE", summary["wall_s"])


if __name__ == "__main__":
    main()
