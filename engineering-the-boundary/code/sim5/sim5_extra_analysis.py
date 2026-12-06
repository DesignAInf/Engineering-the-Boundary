"""Summary of the optimised-fixed-layout robustness analysis. Usage: python sim5_extra_analysis.py OUTDIR"""
import sys, os, json, numpy as np
from scipy import stats
OUT = sys.argv[1]
runs = [json.loads(l) for l in open(os.path.join(OUT, "sim5_runs.jsonl"))] + \
       [json.loads(l) for l in open(os.path.join(OUT, "sim5_runs_extra.jsonl"))]
LS = json.load(open(os.path.join(OUT, "sim5_localsearch_extra.json")))
def get(tag):
    m = {r["seed"]: r for r in runs if r["tag"] == tag and r["life"] == 1000 and r["kappa"] == 2.0}
    return np.array([m[s]["net"] for s in range(50)])
def cmp(a, b):
    r = 100 * (a - b) / b
    return dict(mean=float(r.mean()), ci=float(1.96 * r.std(ddof=1) / np.sqrt(50)), lower=int((a < b).sum()), n=50, p=float(stats.wilcoxon(r).pvalue))
fb, be, bes = get("FB"), get("BE"), get("BE_shields")
res = {}
for name, ls in LS.items():
    opt = get("FB_opt" if name == "LS1" else f"FB_opt_{name}")
    bo, bso = get(f"BE_from_{name}"), get(f"BE_shields_from_{name}")
    res[name] = dict(layout=ls["layout"], pilots=ls.get("pilots", [20000, 20001, 20002, 20003]), n_evaluated=ls["n_evaluated"],
                     pilot_change_pct=100 * (ls["pilot_cost"] / ls["start_pilot_cost"] - 1),
                     FBopt_vs_FB=cmp(opt, fb), BE_vs_FBopt=cmp(be, opt), BEshields_vs_FBopt=cmp(bes, opt),
                     BEfromopt_vs_FBopt=cmp(bo, opt), BEshieldsfromopt_vs_FBopt=cmp(bso, opt), BEfromopt_vs_FB=cmp(bo, fb))
json.dump(res, open(os.path.join(OUT, "sim5_optlayout_summary.json"), "w"), indent=1)
f = lambda c: f"{c['mean']:+.1f} ± {c['ci']:.1f}% ({c['lower']}/50, p={c['p']:.1g})"
md = ["| Local search | layouts evaluated | pilot change | FB-opt vs FB (test) | BE vs FB-opt | shields-only BE vs FB-opt | BE started at FB-opt vs FB-opt | shields-only BE started at FB-opt vs FB-opt |", "|---|---|---|---|---|---|---|---|"]
for n, r in res.items():
    md.append(f"| {n} (pilot worlds {r['pilots'][0]}–{r['pilots'][-1]}) | {r['n_evaluated']} | {r['pilot_change_pct']:+.1f}% | {f(r['FBopt_vs_FB'])} | {f(r['BE_vs_FBopt'])} | {f(r['BEshields_vs_FBopt'])} | {f(r['BEfromopt_vs_FBopt'])} | {f(r['BEshieldsfromopt_vs_FBopt'])} |")
open(os.path.join(OUT, "sim5_optlayout_table.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))
for n, r in res.items(): print(n, r["layout"])
