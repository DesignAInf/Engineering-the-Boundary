"""Write sim2_systems.json: the ten binary (Ising) systems of Simulation 2 (2 exterior, 2 boundary, 2 interior units),
as drawn by sim2_emergence.py, for part C of rigidification_criterion.py.

sim2_emergence.py draws the couplings J and fields h of each system from its random stream before the descent, and the
descent itself uses no random numbers. This script executes sim2_emergence.py unmodified on disk, recording (J, h) at the
point of the draw; outputs of sim2_emergence.py go to scratch directories. Runtime about 1 minute (one core).
usage (from code/): python make_sim2_systems.py [out.json]   (default sim2_systems.json)"""
import os, sys, json, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1] if len(sys.argv) > 1 else "sim2_systems.json"
scratch = tempfile.mkdtemp()
os.environ["ETB_RESDIR"] = os.path.join(scratch, "res"); os.environ["ETB_FIGDIR"] = os.path.join(scratch, "fig")
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "sim2_emergence.py")).read()
anchor = "    for i, j in cross: J[i, j] = J[j, i] = rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)\n"
assert src.count(anchor) == 1, "draw of the Ising systems not found in sim2_emergence.py"
src = src.replace(anchor, anchor + "    _SYSTEMS.append(dict(J=J.tolist(), h=hv.tolist()))\n")
ns = {"__name__": "__main__", "__file__": os.path.join(HERE, "sim2_emergence.py"), "_SYSTEMS": []}
cwd = os.getcwd(); os.chdir(HERE)
exec(compile(src, "sim2_emergence.py", "exec"), ns)
os.chdir(cwd)
S = ns["_SYSTEMS"]; assert len(S) == 10
# consistency: initial inclusive gaps equal those recorded by sim2_emergence.py
g0 = [float(ns["cmi_ising"](np.array(s["J"]), np.array(s["h"]))) for s in S]
ref = [r["g0"] for r in ns["ising_res"]["inclusive"]]
assert np.allclose(g0, ref, rtol=1e-12, atol=1e-14), (g0, ref)
json.dump(S, open(out, "w"), indent=1)
print("wrote", out, "(10 systems; initial inclusive gaps match sim2_emergence.py)")
