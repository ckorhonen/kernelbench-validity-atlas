import json
from pathlib import Path

LAB = Path(__file__).resolve().parent
d = json.load(open(LAB / "results" / "s235_composition_residual.json"))
k2 = json.load(open(LAB / "results" / "s235_k2_regex.json"))
print("verdict", d["verdict"], "eta2 %.4f" % d["eta2"], "k2", k2["agree"], "/", k2["n"])
