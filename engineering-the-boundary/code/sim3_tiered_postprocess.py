"""Post-processing for sim3_tiered_certification.py: power curve of the equivalence tier on the repository
generator family (single leak on element 2), tiered inversion (select-then-certify and certify-then-select),
and Figure fig_sim3_tiered.{pdf,png} (16 cm wide). Reads out/sim3_tiered.json and the selection-split
summary of the verified-realisation run (out/sim3_vr_summary.json). Writes out/sim3_tiered_post.json."""
import os, sys, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sim3_tiered_certification import *          # noqa  (system, samplers, certify, options, true_cmi, ...)
from scipy.optimize import brentq
R = json.load(open(os.path.join(HERE, "out", "sim3_tiered.json")))
SEL = os.environ.get("SIM3_VR_SUMMARY", os.path.join(HERE, "out", "sim3_vr_summary.json"))
S = json.load(open(SEL)); post = {}
opts = options(); okey = lambda p: (tuple(p["shield"]), tuple(p["relabel"]))
per = R["per_option"]
# ---------------- power curve (k=100, m=4000, R=1000 per point)
FIG_ONLY = '--figure-only' in sys.argv
if FIG_ONLY:
    post = json.load(open(os.path.join(HERE, 'out', 'sim3_tiered_post.json')))
def eps_for(G): return brentq(lambda e: true_cmi((0, 1, 3), eps=np.array([0, 0, e, 0.0])) - G, 0.0, 0.8)
curve = post.get('power_curve', [])
for j, G in ([] if FIG_ONLY else enumerate([0.0403, 0.045, 0.05, 0.055, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12])):
    e = 0.0 if G <= 0.0403 else eps_for(G); eps = np.array([0, 0, e, 0.0]); rng = np.random.default_rng(50000 + j); rows = []
    for ch in range(4):
        Zs = sample_thinned(rng, (0, 1, 3), eps, M_CERT, K_THIN, 250); rows += [certify(Zs[r], LAB0, 0.05) for r in range(250)]; del Zs
    curve.append(dict(G=float(true_cmi((0, 1, 3), eps=eps)), P05=float(np.mean([x["ucb"] < 0.05 for x in rows])), P10=float(np.mean([x["ucb"] < 0.10 for x in rows]))))
    print("curve", curve[-1], flush=True)
post["power_curve"] = curve
# ---------------- tiered inversion
H = 1000.0; KAP = [1, 5, 10, 20, 50, 100, 200, 500]
Gsel = {o: S["table"][str(o)]["G_pred"] for o in opts}            # selection-split held-out gap (mean of 10 pairs)
Gt = {o: true_cmi(o[0], relabel=o[1]) for o in opts}
cost = lambda o: len(o[0]) + len(o[1])
def tier_of(p, d, bonf=False):
    u = p["ucb_bonf"] if bonf else p["ucb"]
    return "E" if u < p["delta_m"] else ("A" if u < d else ("N" if not p["reject"] else "V"))
inv = post.get('tiered_inversion', [])
for kap in ([] if FIG_ONLY else KAP):
    u_star = min(opts, key=lambda o: H * Gsel[o] + kap * cost(o))            # select (selection split)
    rr = [p for p in per if okey(p) == u_star]                                # certify u_star (10 replicates)
    row = dict(kappa=kap, selected=str(u_star), G_true=Gt[u_star])
    for d in (0.05, 0.10):
        row[f"verdicts_d{d}"] = dict(collections.Counter(tier_of(p, d) for p in rr))
        # certify-then-select: per replicate, certified set at level alpha/20, then minimise the selection objective
        ch = []
        for r in range(10):
            cert = [o for o in opts if tier_of([p for p in per if okey(p) == o and p["rep"] == r][0], d, bonf=True) in ("E", "A")]
            ch.append(str(min(cert, key=lambda o: H * Gsel[o] + kap * cost(o))) if cert else "none certified")
        row[f"certify_then_select_d{d}"] = dict(collections.Counter(ch))
    inv.append(row); print(row, flush=True)
post["tiered_inversion"] = inv
post["per_option_summary"] = {str(o): dict(G_true=Gt[o], ucb_mean=float(np.mean([p["ucb"] for p in per if okey(p) == o])),
                                           ucb_sd=float(np.std([p["ucb"] for p in per if okey(p) == o])),
                                           Gu_mean=float(np.mean([p["G_u"] for p in per if okey(p) == o])),
                                           se_mean=float(np.mean([p["sigma"] for p in per if okey(p) == o]) / np.sqrt(M_CERT)),
                                           tiers_d005=dict(collections.Counter(tier_of(p, 0.05) for p in per if okey(p) == o)),
                                           tiers_d010=dict(collections.Counter(tier_of(p, 0.10) for p in per if okey(p) == o)),
                                           reject_frac=float(np.mean([p["reject"] for p in per if okey(p) == o]))) for o in opts}
if not FIG_ONLY: json.dump(post, open(os.path.join(HERE, "out", "sim3_tiered_post.json"), "w"), indent=1)
# ---------------- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
cm = 1 / 2.54; fig, ax = plt.subplots(1, 3, figsize=(16 * cm, 5.6 * cm))
cS, cR = "#2166ac", "#d6604d"
a = ax[0]
for o in opts:
    s = post["per_option_summary"][str(o)]; rec = bool(o[1])
    a.errorbar(s["G_true"], s["ucb_mean"], yerr=s["ucb_sd"], fmt="^" if rec else "o", ms=3.2, color=cR if rec else cS, elinewidth=0.7)
a.plot([0, 0.42], [0, 0.42], ls=":", color="k", lw=0.7)
for d, ls in ((0.05, "--"), (0.10, "-.")): a.axhline(d, color="#4d4d4d", ls=ls, lw=0.7)
a.axhline(R["per_option"][0]["delta_m"], color="#4d4d4d", ls=":", lw=0.9)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"true gap $G$ [nats]"); a.set_ylabel(r"$\mathrm{UCB}_{0.95}$ [nats]")
a.set_title("No option reaches exactness", loc="left")
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
a.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.4])); a.xaxis.set_major_formatter(FixedFormatter(["0.05", "0.1", "0.2", "0.4"])); a.xaxis.set_minor_locator(NullLocator())
a.yaxis.set_major_locator(FixedLocator([0.01, 0.05, 0.1, 0.2, 0.4])); a.yaxis.set_major_formatter(FixedFormatter(["0.01", "0.05", "0.1", "0.2", "0.4"])); a.yaxis.set_minor_locator(NullLocator())
a.text(0.36, 0.0535, r"$\delta=0.05$", fontsize=6, ha="right"); a.text(0.36, 0.107, r"$\delta=0.10$", fontsize=6, ha="right")
a.text(0.36, R["per_option"][0]["delta_m"] * 1.08, r"$\delta_m$", fontsize=6, ha="right")
a.scatter([], [], marker="o", color=cS, s=10, label="shielding"); a.scatter([], [], marker="^", color=cR, s=10, label="recruiting")
a.legend(frameon=False, loc="upper left")
b = ax[1]
Gc = [c["G"] for c in curve]
b.plot(Gc, [c["P05"] for c in curve], "o-", ms=3, lw=1, color="#1b7837", label=r"$\delta=0.05$")
b.plot(Gc, [c["P10"] for c in curve], "s-", ms=3, lw=1, color="#762a83", label=r"$\delta=0.10$")
for d, c in ((0.05, "#1b7837"), (0.10, "#762a83")): b.axvline(d, color=c, ls="--", lw=0.7)
b.axhline(0.05, color="k", ls=":", lw=0.7); b.text(0.062, 0.08, r"$\alpha=0.05$", fontsize=6, ha="left")
b.set_xlabel(r"true gap $G$ [nats]"); b.set_ylabel(r"$P(\mathrm{UCB}_{0.95}<\delta)$")
b.set_title(r"Size $\leq\alpha$ at $G=\delta$", loc="left"); b.legend(frameon=False, loc="center right")
c_ = ax[2]; ex = R["exactness_consistency"]
for Gv, col in ((0.0, "#4d4d4d"), (0.002, "#d6604d"), (0.01, "#2166ac")):
    rr = [e for e in ex if e["G"] == Gv]
    c_.plot([e["m"] for e in rr], [e["P_exact"] for e in rr], "o-", ms=3, lw=1, color=col, label=f"$G={Gv:g}$")
c_.set_xscale("log"); c_.set_xlabel("certification sample size $m$"); c_.set_ylabel(r"$P(\mathrm{UCB}_{0.95}<\delta_m)$")
c_.set_title("Exactness tier: consistency", loc="left"); c_.legend(frameon=False, loc="center left")
for a_, l in zip(ax, "abc"): a_.text(-0.2, 1.06, l, transform=a_.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.tight_layout(w_pad=1.2); fig.savefig(os.path.join(HERE, "fig_sim3_tiered.pdf")); fig.savefig(os.path.join(HERE, "fig_sim3_tiered.png"), dpi=300)
print("done")
