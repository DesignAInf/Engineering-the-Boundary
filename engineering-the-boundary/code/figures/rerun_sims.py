"""Rerun an unchanged simulation script of code/ (sim1_gaussian_fields.py, sim2_emergence.py, or the
Simulation 4 trace of sim4_foraging_agents.py) via runpy, and pickle the module-level variables that
figures/make_figures.py needs. Set ETB_RESDIR / ETB_FIGDIR to scratch directories so that the stored
results in results/ are not overwritten (run_fast.sh does this).

usage: python rerun_sims.py <code_dir> <sim1|sim2|sim4trace> <out.pkl>
"""
import os, sys, pickle, runpy, time
code_dir, which, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, code_dir); os.chdir(code_dir)
import matplotlib; matplotlib.use("Agg")
t0 = time.time()
if which == "sim1":
    g = runpy.run_path("sim1_gaussian_fields.py")
    keep = dict(eps_grid=g["eps_grid"], fixed=g["fixed"], eng=g["eng"], chosen=g["chosen"],
                gfix=g["gfix"], geng=g["geng"], res=g["res"], check=g["check"])
elif which == "sim2":
    g = runpy.run_path("sim2_emergence.py")
    keep = dict(curves=g["curves"], ts_p=g["ts_p"], g_p=g["g_p"], Dres=g["Dres"],
                gap_after_relabel=g["gap_after_relabel"], lnO=g["lnO"], med=g["med"],
                nstar=g["nstar"], slope=g["slope"], I0=g["I0"], I1=g["I1"],
                pred=[float(g["n_pred"](v)) for v in g["lnO"]],
                xx=g["xx"], pred_xx=[float(g["n_pred"](v)) for v in g["xx"]],
                ising_traj=g["ising_traj"], ising_res=g["ising_res"], OUT=g["OUT"])
elif which == "sim4trace":
    import sim4_foraging_agents as S4
    _, tr = S4.run_condition(200, 1.0, [0], 1500, keep_traces=True)   # same call as sim4_figures.py
    keep = dict(tr=tr, M=S4.M, INF=S4.INF)
keep["runtime_s"] = time.time() - t0
pickle.dump(keep, open(out, "wb"))
print(which, "done in %.1f s" % keep["runtime_s"])
