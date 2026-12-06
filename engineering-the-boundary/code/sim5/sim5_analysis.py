"""Statistics of Simulation 5 and the results table (OUTDIR/sim5_summary.json, OUTDIR/sim5_table.md).
Usage: python sim5_analysis.py OUTDIR
Convention (as in sim5_run.py, checked on the first 16 runs stored in results/thermal_results.json): per-run relative change
100*(a-b)/b, mean and 95% CI (1.96 sd/sqrt n), number of runs with a<b, two-sided Wilcoxon
signed-rank test on the per-run relative changes."""
import sys, os, json
import numpy as np
from scipy import stats
OUT = sys.argv[1]
runs = [json.loads(l) for l in open(os.path.join(OUT, "sim5_runs.jsonl"))]
ls = json.load(open(os.path.join(OUT, "sim5_localsearch.json")))
def get(tag, seeds, life=1000, kappa=2.0, field="net"):
    m = {r["seed"]: r for r in runs if r["tag"] == tag and r["life"] == life and r["kappa"] == kappa}
    return np.array([m[s][field] if m[s][field] is not None else np.nan for s in seeds], float)
def cmp(a, b):
    r = 100 * (a - b) / b; n = len(r)
    p = float(stats.wilcoxon(r).pvalue) if np.any(r != 0) else 1.0
    return dict(mean=float(r.mean()), ci=float(1.96 * r.std(ddof=1) / np.sqrt(n)), lower=int(np.sum(a < b)), n=n, p=p)
S50, S30, S16 = range(50), range(30), range(16)
res = {}
net = {k: get(k, S50) for k in ("FB", "PA", "BE", "BEO", "BE_shields", "BE_ports", "FB_opt")}
res["BE_vs_FB"] = cmp(net["BE"], net["FB"]); res["BE_vs_PA"] = cmp(net["BE"], net["PA"]); res["PA_vs_FB"] = cmp(net["PA"], net["FB"])
f16 = lambda k: get(k, S16)
res["first16_BE_vs_FB"] = cmp(f16("BE"), f16("FB")); res["first16_BE_vs_PA"] = cmp(f16("BE"), f16("PA"))
# consistency of the first 16 runs with the stored results of sim5_run.py (results/thermal_results.json)
arch = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "thermal_results.json")))
am = {(x["kind"], x["seed"]): x for x in arch if x["life"] == 1000 and x["kappa"] == 2.0 and x["extra"] == {"gap_every": 250}}
res["stored16_max_abs_net_diff"] = float(max(abs(am[k, s]["net"] - get(k, [s])[0]) for k in ("FB", "PA", "BE", "BEO") for s in S16
                                            if True)) if all(("BEO", s) in am for s in S16) else None
res["viab"] = {k: float(get(k, S50, field="viab").mean() * 100) for k in ("FB", "PA", "BE", "BE_shields")}
res["moves"] = {k: dict(mean=float(get(k, S50, field="moves").mean()), sd=float(get(k, S50, field="moves").std(ddof=1)))
                for k in ("BE", "BEO", "BE_shields", "BE_ports")}
ctrl = {k: get(k, S50, field="ctrl") for k in ("FB", "PA", "BE", "BE_shields", "FB_opt")}
res["energy_BE_vs_FB"] = cmp(ctrl["BE"], ctrl["FB"]); res["energy_PA_vs_FB"] = cmp(ctrl["PA"], ctrl["FB"])
res["energy_BEshields_vs_FB"] = cmp(ctrl["BE_shields"], ctrl["FB"])
for g in ("gap", "cl_gap"):
    a = {k: get(k, S50, field=g) for k in ("FB", "PA", "BE", "FB_opt")}
    res[f"{g}_BE_vs_FB"] = cmp(a["BE"], a["FB"]); res[f"{g}_PA_vs_FB"] = cmp(a["PA"], a["FB"])
    res[f"{g}_FBopt_vs_FB"] = cmp(a["FB_opt"], a["FB"])
    res[f"{g}_means"] = {k: float(v.mean()) for k, v in a.items()}
res["BEO_vs_BE"] = cmp(net["BEO"], net["BE"]); res["BEO_vs_FB"] = cmp(net["BEO"], net["FB"])
res["BEshields_vs_FB"] = cmp(net["BE_shields"], net["FB"]); res["BEshields_vs_BE"] = cmp(net["BE_shields"], net["BE"])
res["BEports_vs_FB"] = cmp(net["BE_ports"], net["FB"]); res["BEports_vs_BE"] = cmp(net["BE_ports"], net["BE"])
res["FBopt_vs_FB"] = cmp(net["FB_opt"], net["FB"]); res["BE_vs_FBopt"] = cmp(net["BE"], net["FB_opt"])
res["BEshields_vs_FBopt"] = cmp(net["BE_shields"], net["FB_opt"])
fb30, be30 = get("FB", S30), get("BE", S30)
res["BE_vs_FB_30"] = cmp(be30, fb30)
res["BEI"] = {}
for p in ("oracle_inflow", "oracle_inflow_cl"):
    for b in (0.001, 0.0045):
        x = get(f"BEI[{p},beta={b}]", S30)
        res["BEI"][f"{p},beta={b}"] = dict(vs_FB=cmp(x, fb30), vs_BE=cmp(x, be30),
                                           moves=float(get(f"BEI[{p},beta={b}]", S30, field="moves").mean()))
res["sens"] = {}
for b in (0.002, 0.003, 0.007, 0.010):
    res["sens"][f"beta={b}"] = cmp(get(f"sens_beta={b}", S30), fb30)
res["sens"]["beta=0.0045 (default)"] = res["BE_vs_FB_30"]
for rp, rs in ((0.60, 0.45), (0.675, 0.525), (0.825, 0.675), (0.90, 0.75)):
    res["sens"][f"rho=({rp},{rs})"] = cmp(get(f"sens_rho=({rp},{rs})", S30), fb30)
SW = range(100, 124); res["sweep"] = {}; res["sweep_fixedH"] = {}
for life in (100, 300, 1000, 3000):
    fb = get("sweep_FB", SW, life=life, kappa=0.0)
    for kap in (0.5, 4.0, 32.0):
        be = get("sweep_BE", SW, life=life, kappa=kap); bf = get("sweep_BE_fixedH", SW, life=life, kappa=kap)
        c = cmp(be, fb); c["moves"] = float(get("sweep_BE", SW, life=life, kappa=kap, field="moves").mean())
        res["sweep"][f"tau={life},kappa={kap}"] = c
        c2 = cmp(bf, fb); c2["moves"] = float(get("sweep_BE_fixedH", SW, life=life, kappa=kap, field="moves").mean())
        res["sweep_fixedH"][f"tau={life},kappa={kap}"] = c2
res["occam"] = {}
rng = np.random.default_rng(0)
for om in (128, 1012, 10 ** 12):
    rr = [r for r in runs if r["tag"] == f"occam_{om}"]
    d = np.concatenate([r["delays"] for r in rr]).astype(float)
    boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    hit = d[d < 1000]
    res["occam"][str(om)] = dict(n_runs=len(rr), n_onsets=int(len(d)), mean_delay=float(d.mean()),
                                 ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                 missed_frac=float(np.mean(d >= 1000)), mean_delay_detected=float(hit.mean()),
                                 fa_rate=float(np.mean([r["fa_rate"] for r in rr])),
                                 fa_sd=float(np.std([r["fa_rate"] for r in rr], ddof=1)),
                                 net=float(np.mean([r["net"] for r in rr])))
res["local_search"] = {k: ls[k] for k in ("layout", "pilot_cost", "start_pilot_cost", "n_evaluated", "converged", "symmetric_pilot_costs")}
res["local_search"]["pilot_change_pct"] = 100 * (ls["pilot_cost"] / ls["start_pilot_cost"] - 1)
res["verify_run_main_vs_th_run"] = ls.get("verify_run_main_vs_th_run")
res["abs_means"] = {k: float(v.mean()) for k, v in net.items()}
json.dump(res, open(os.path.join(OUT, "sim5_summary.json"), "w"), indent=1)

# ------------------------------------------------------------ results table
def f(c, sign=1): return f"{sign*c['mean']:+.1f} ± {c['ci']:.1f}% ({c['lower'] if sign>0 else c['n']-c['lower']}/{c['n']}, p={c['p']:.1g})"
rows = []
A = rows.append
A(("First 16 runs, BE vs FB", f"{res['first16_BE_vs_FB']['mean']:+.2f}%"))
A(("First 16 runs, BE vs PA", f"{res['first16_BE_vs_PA']['mean']:+.2f}%"))
A(("First 16 runs: max abs. net difference vs stored results/thermal_results.json (sim5_run.py)",
   "—" if res["stored16_max_abs_net_diff"] is None else f"{res['stored16_max_abs_net_diff']:.3g}"))
A(("BE vs FB, net cost (50)", f(res["BE_vs_FB"])))
A(("BE vs PA, net cost (50)", f(res["BE_vs_PA"])))
A(("PA vs FB, net cost (50)", f(res["PA_vs_FB"])))
A(("Comfort band, BE / FB", f"{res['viab']['BE']:.1f}% / {res['viab']['FB']:.1f}%"))
A(("BE moves per run", f"{res['moves']['BE']['mean']:.1f}"))
A(("Heater energy Σu², BE vs FB", f(res["energy_BE_vs_FB"])))
A(("Heater energy, PA vs FB", f(res["energy_PA_vs_FB"])))
A(("Open-loop gap, BE vs FB", f(res["gap_BE_vs_FB"])))
A(("Closed-loop gap, BE vs FB", f(res["cl_gap_BE_vs_FB"])))
A(("BEO vs BE", f(res["BEO_vs_BE"])))
bi = res["BEI"]["oracle_inflow,beta=0.001"]; bd = res["BEI"]["oracle_inflow,beta=0.0045"]
A(("BEI (β=0.001) vs FB (30)", f(bi["vs_FB"])))
A(("BEI (β=0.001) vs BE (30)", f(bi["vs_BE"])))
A(("BEI (default β) vs BE (30)", f(bd["vs_BE"])))
bic = res["BEI"]["oracle_inflow_cl,beta=0.001"]
A(("[variant] BEI-closed-loop copy (β=0.001) vs FB", f(bic["vs_FB"])))
A(("Shields-only vs FB", f(res["BEshields_vs_FB"])))
A(("Shields-only vs full BE", f(res["BEshields_vs_BE"])))
A(("Ports-only vs FB", f(res["BEports_vs_FB"])))
L = res["local_search"]
A(("Local search: layouts evaluated / pilot change", f"{L['n_evaluated']} / {L['pilot_change_pct']:+.1f}%"))
A(("FB opt vs FB (test, 50)", f(res["FBopt_vs_FB"])))
A(("BE vs FB opt (50)", f(res["BE_vs_FBopt"])))
bs = [res["sens"][f"beta={b}"]["mean"] for b in (0.002, 0.003, 0.007, 0.010)]
A(("β ∈ {0.002,…,0.010}: BE vs FB range (30)", f"{min(bs):+.1f}% to {max(bs):+.1f}% (max p={max(res['sens'][f'beta={b}']['p'] for b in (0.002,0.003,0.007,0.010)):.1g})"))
rs_ = [res["sens"][k]["mean"] for k in res["sens"] if k.startswith("rho")]
A(("ρ from (0.60,0.45) to (0.90,0.75): range (30)", f"{min(rs_):+.1f}% to {max(rs_):+.1f}% (max p={max(res['sens'][k]['p'] for k in res['sens'] if k.startswith('rho')):.1g})"))
A(("Default β, same 30 worlds", f(res["BE_vs_FB_30"])))
sw = res["sweep"]
for kap in (0.5, 4.0, 32.0):
    A((f"Sweep τ=3000, κ={kap}", f(sw[f"tau=3000,kappa={kap}"])))
A(("Sweep τ=300, κ=0.5", f(sw["tau=300,kappa=0.5"])))
A(("Sweep τ=100, κ=4", f(sw["tau=100,kappa=4.0"])))
A(("Sweep κ=32 (all τ): change and moves per run", ", ".join(f"τ={l}: {sw[f'tau={l},kappa=32.0']['mean']:+.1f}% ({sw[f'tau={l},kappa=32.0']['moves']:.1f} mv)" for l in (100, 300, 1000, 3000))))
fh = res["sweep_fixedH"]; worst = max(fh, key=lambda k: fh[k]["mean"])
A(("Fixed tenure H=400: worst cell", f"{fh[worst]['mean']:+.1f} ± {fh[worst]['ci']:.1f}% at {worst}; τ=100,κ=4: {fh['tau=100,kappa=4.0']['mean']:+.1f}%"))
o1, o2, o3 = res["occam"]["128"], res["occam"]["1012"], res["occam"][str(10**12)]
for nm, o in (("128", o1), ("1012", o2), ("10^12", o3)):
    A((f"Occam \\|Ω\\|={nm}: mean delay; FA rate (8 runs)",
       f"{o['mean_delay']:.0f} ({o['ci'][0]:.0f}–{o['ci'][1]:.0f}), {o['mean_delay_detected']:.0f} excl. {100*o['missed_frac']:.1f}% missed; FA {o['fa_rate']:.2f}; net {o['net']:.3f}"))
md = ["| Quantity | Result (paired, 95% CI; runs lower / n; Wilcoxon p) |", "|---|---|"]
md += [f"| {a} | {b} |" for a, b in rows]
open(os.path.join(OUT, "sim5_table.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
