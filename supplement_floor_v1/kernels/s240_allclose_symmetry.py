"""s240 — allclose symmetry probe (prereg lab/s240_prereg.md, committed before this file existed).

Question: on the harness's build (torch 2.14.1+cu130, cuDNN 92400), is torch.allclose symmetric in its
first two positional arguments at atol=rtol=1e-4? If symmetric, the tolerance is not "reference-scaled" —
it is max(|a|,|b|)-scaled, which supersedes the P1/s236 wording and matches s238's finding.

Declared before running (prereg): a probe is SYMMETRIC if fwd==rev on every row where |a-b| sits within
0.02e-4 relative of the boundary. Rows are constructed at fixed magnitudes so the boundary can be located
by bisection rather than guessed. No GPU model work; tiny tensors only.
"""
import json, sys, torch, os

out = {"torch": torch.__version__, "cuda": torch.version.cuda, "rows": []}

def probe(ref, cand):
    a = torch.tensor([float(ref)], dtype=torch.float32)
    b = torch.tensor([float(cand)], dtype=torch.float32)
    fwd = bool(torch.allclose(a, b, atol=1e-4, rtol=1e-4))
    rev = bool(torch.allclose(b, a, atol=1e-4, rtol=1e-4))
    thr_max = 1e-4 + 1e-4 * max(abs(float(ref)), abs(float(cand)))
    return {"ref": float(ref), "cand": float(cand), "fwd": fwd, "rev": rev,
            "symmetric": fwd == rev, "diff": abs(float(cand) - float(ref)),
            "thr_maxabs": thr_max, "thr_ref": 1e-4 + 1e-4 * abs(float(ref))}

# Bisect the fwd boundary at ref=1e4 to 1e-6 relative resolution.
def bisect(ref, sign):
    lo, hi = 0.0, 5e-4  # relative offsets
    for _ in range(40):
        mid = (lo + hi) / 2
        cand = ref * (1 + sign * mid)
        a = torch.tensor([ref], dtype=torch.float32); b = torch.tensor([cand], dtype=torch.float32)
        ok = bool(torch.allclose(a, b, atol=1e-4, rtol=1e-4))
        if ok: lo = mid
        else: hi = mid
    return lo

rows = []
for ref, cand in [(1e4, 1e4*(1+0.99e-4)), (1e4, 1e4*(1+1.01e-4)),
                  (1e4*(1+0.99e-4), 1e4), (1e4*(1+1.01e-4), 1e4),
                  (1e-3, 1e-3*1.5), (1e-3*1.5, 1e-3), (1.0, 1.0*(1+2e-4)), (1.0*(1+2e-4), 1.0)]:
    rows.append(probe(ref, cand))

# boundary location both directions at a large magnitude where rtol dominates atol
b_up = bisect(1e4, +1); b_dn = bisect(1e4, -1)
# at 1e4: atol/|ref| = 1e-8, so boundary should be ~1e-4 (rtol) if max-scaled
bdy = {"ref": 1e4, "bisect_up": b_up, "bisect_dn": b_dn,
       "rtol_only": 1e-4, "max_scaled_pred": 1e-4, "ref_scaled_pred": 1e-4,
       "note": "at ref==cand magnitude both scalings coincide; symmetry is the discriminator"}

# The discriminating case: candidate magnitude 100x the reference (asymmetry would show).
rows.append(probe(1e2, 1e4))          # cand >> ref
rows.append(probe(1e4, 1e2))          # ref >> cand
rows.append(probe(1.0, 100.0*(1+1.01e-4)))
rows.append(probe(100.0*(1+1.01e-4), 1.0))

out["rows"] = rows
out["boundary"] = bdy
out["symmetric_all"] = all(r["symmetric"] for r in rows)
out["n_rows"] = len(rows)
out["device"] = "cpu (probe only; no CUDA work)"

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "s240_allclose_symmetry.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), indent=1)
print(json.dumps(out, indent=1))
