"""Post-processing for sim3_verified_realisation.py: realisation-term statistics, BIC prediction of
-ln q0, cost-sensitive inversion variants, and Figure fig_sim3_verified.{pdf,png} (16 cm wide).
Run after sim3_verified_realisation.py (reads out/sim3_vr_results.json, out/sim3_vr_summary.json)."""
import os, sys, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CODE = os.environ.get("ETB_CODE", HERE); sys.path.insert(0, CODE)   # code/ of this repository
os.environ.setdefault("ETB_RESDIR", "/tmp/etb_res"); os.environ.setdefault("ETB_FIGDIR", "/tmp/etb_fig")
from sim3_inversion import true_cmi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
S = json.load(open(os.path.join(HERE, "out", "sim3_vr_summary.json"))); Rr = json.load(open(os.path.join(HERE, "out", "sim3_vr_results.json")))
res, d, conv = Rr["results"], Rr["dmbd"], Rr["convergence"]
opts = [(tuple(s), ()) for k in range(5) for s in itertools.combinations(range(4), k)] + [((), R) for R in [(3,), (2, 3), (1, 2, 3), (0, 1, 2, 3)]]
okey = lambda x: (tuple(x["shield"]), tuple(x["relabel"])); n = 2000; H = 1000.0; KAP = [1, 5, 10, 20, 50, 100, 200, 500]
Gt, nlq0, nlqf, pred = {}, {}, {}, {}
for o in opts:
    Gt[o] = true_cmi(o[0], relabel=o[1])
    nlq0[o] = float(np.mean([-r["logq0_target"] for r in res if okey(r) == o]))
    nlqf[o] = float(np.mean([-x["logq"] for x in d if okey(x) == o]))
    lo = np.array([n * (Gt[o] - true_cmi(o[0], relabel=R)) - 0.5 * 8 * (len(R) - len(o[1])) * np.log(n)
                   for k in range(5) for R in itertools.combinations(range(4), k)])
    pred[o] = float(np.log(np.exp(lo - lo.max()).sum()) + lo.max())
Gp = {o: S["table"][str(o)]["G_pred"] for o in opts}; br = {o: S["table"][str(o)]["breach"] for o in opts}
sdv = {o: S["table"][str(o)]["G_pred_sd"] for o in opts}
cost = lambda o: len(o[0]) + len(o[1])
variants = {"oracle_true_gap": lambda o: H * Gt[o], "heldout_gap": lambda o: H * Gp[o],
            "neutral_realisation_plus_heldout_gap": lambda o: (H / n) * nlq0[o] + H * Gp[o],
            "breach": lambda o: H * br[o], "focused_realisation_plus_breach": lambda o: (H / n) * nlqf[o] + H * br[o]}
out = {}
for nm, J in variants.items():
    ch = [(k, min(opts, key=lambda o: J(o) + k * cost(o))) for k in KAP]
    out[nm] = [dict(kappa=k, option=str(o), G_true=Gt[o], regret=H * Gt[o] + k * cost(o) - min(H * Gt[p] + k * cost(p) for p in opts)) for k, o in ch]
from scipy.stats import pearsonr, spearmanr
a = np.array([nlq0[o] for o in opts]); b = np.array([pred[o] for o in opts])
out["r_neglogq0_vs_BICprediction"] = float(pearsonr(a, b)[0])
out["neglogq0"] = {str(o): nlq0[o] for o in opts}; out["neglogq_focused"] = {str(o): nlqf[o] for o in opts}
out["neglogq0_BICprediction"] = {str(o): pred[o] for o in opts}
out["mislabeled_focused"] = {str(o): [x["mislabeled"] for x in d if okey(x) == o] for o in opts}
json.dump(out, open(os.path.join(HERE, "out", "sim3_vr_post.json"), "w"), indent=1)
for nm in variants: print(nm, [(c["kappa"], c["option"], round(c["regret"], 1)) for c in out[nm]])
# ---------------- figure
cm = 1 / 2.54; fig, ax = plt.subplots(2, 2, figsize=(16 * cm, 11 * cm)); sh, rc = opts[:16], opts[16:]
cS, cR, cF = "#2166ac", "#d6604d", "#7f7f7f"
a0 = ax[0, 0]
a0.scatter([Gt[o] for o in sh], [nlqf[o] for o in sh], marker="o", s=14, facecolors="none", edgecolors=cF, label="focused prior, shielding")
a0.scatter([Gt[o] for o in rc], [nlqf[o] for o in rc], marker="^", s=16, facecolors="none", edgecolors=cF, label="focused prior, recruiting")
a0.scatter([Gt[o] for o in sh], [max(nlq0[o], 1e-10) for o in sh], s=14, color=cS, label="neutral prior, shielding")
a0.scatter([Gt[o] for o in rc], [max(nlq0[o], 1e-10) for o in rc], marker="^", s=16, color=cR, label="neutral prior, recruiting")
a0.set_yscale("log"); a0.set_xlabel(r"true gap $G$ [nats]"); a0.set_ylabel(r"$-\ln q(\omega^\star\mid z)$ [nats]")
a0.set_title("Focused-prior term is blind to the gap", loc="left"); a0.legend(frameon=False, fontsize=6, loc="center right", handletextpad=0.3)
a1 = ax[0, 1]
a1.scatter([Gt[o] for o in sh], [br[o] for o in sh], s=14, color=cS, label="shielding")
a1.scatter([Gt[o] for o in rc], [br[o] for o in rc], marker="^", s=16, color=cR, label="recruiting")
a1.set_xlabel(r"true gap $G$ [nats]"); a1.set_ylabel("detector breach [nats/step]"); a1.set_title("Breach statistic misranks recruiting", loc="left")
a1.legend(frameon=False, loc="upper right")
a2 = ax[1, 0]; a2.plot([0, 0.42], [0, 0.42], ls=":", color="k", lw=0.8)
a2.errorbar([Gt[o] for o in sh], [Gp[o] for o in sh], yerr=[sdv[o] for o in sh], fmt="o", ms=3.5, color=cS, elinewidth=0.7, label="shielding")
a2.errorbar([Gt[o] for o in rc], [Gp[o] for o in rc], yerr=[sdv[o] for o in rc], fmt="^", ms=4, color=cR, elinewidth=0.7, label="recruiting")
a2.set_xlabel(r"true gap $G$ [nats]"); a2.set_ylabel(r"held-out gap $\hat G$ [nats]"); a2.set_title("Held-out gap tracks the true gap", loc="left")
a2.legend(frameon=False, loc="upper left"); a2.text(0.98, 0.04, "dotted: identity", transform=a2.transAxes, ha="right", fontsize=6)
a3 = ax[1, 1]
labs = {((), ()): ("no intervention", "#4d4d4d"), ((0, 1, 2, 3), ()): ("shield all four", cS), ((), (0, 1, 2, 3)): ("recruit all four", cR)}
for o, (lab, c) in labs.items():
    rr = [x for x in conv if okey(x) == o]
    a3.errorbar([x["T"] for x in rr], [x["mean"] for x in rr], yerr=[x["sd"] for x in rr], fmt="o-", ms=3, lw=1, color=c, elinewidth=0.7, label=lab)
    a3.axhline(rr[0]["G_true"], color=c, ls="--", lw=0.7)
a3.set_xscale("log"); a3.set_xticks([500, 2000, 8000, 32000, 128000]); a3.set_xticklabels(["500", "2k", "8k", "32k", "128k"])
a3.set_xlabel(r"length of training and held-out series $T$"); a3.set_ylabel(r"held-out gap $\hat G$ [nats]")
a3.set_title("Held-out gap converges to $G$ (dashed)", loc="left")
a3.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.40, 0.89), fontsize=6.5, borderaxespad=0, labelspacing=0.3)
for a, l in zip(ax.flat, "abcd"): a.text(-0.16, 1.06, l, transform=a.transAxes, fontsize=10, fontweight="bold", va="bottom")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_sim3_verified.pdf")); fig.savefig(os.path.join(HERE, "fig_sim3_verified.png"), dpi=300)

# ---------------- i.i.d. check of the held-out bias E[G_hat] = -d_Y d_X/(2n) + o(1/n) under an exact blanket
def iid_bias_check(reps=400, seed=1):
    from sim3_verified_realisation import mean_ll
    rng = np.random.default_rng(seed); Y, B, X = [0, 1, 2, 3], [4, 5], [6, 7, 8]; outb = []
    def ccov(S):
        St = S.copy(); M = S[np.ix_(Y, B)] @ np.linalg.solve(S[np.ix_(B, B)], S[np.ix_(B, X)]); St[np.ix_(Y, X)] = M; St[np.ix_(X, Y)] = M.T; return St
    for nn in (200, 1000, 5000):
        v = []
        for r in range(reps):
            b = rng.normal(size=(2 * nn, 2)); y = 0.7 * b @ np.ones((2, 4)) + rng.normal(size=(2 * nn, 4)); x = 0.5 * b @ np.ones((2, 3)) + rng.normal(size=(2 * nn, 3))
            Z = np.hstack([y, b, x]); Ztr, Zho = Z[:nn], Z[nn:]; mu = Ztr.mean(0); Sg = np.cov(Ztr.T, bias=True)
            v.append(mean_ll(Zho, mu, Sg) - mean_ll(Zho, mu, ccov(Sg)))
        outb.append(dict(n=nn, mean=float(np.mean(v)), se=float(np.std(v) / np.sqrt(reps)), predicted=-12 / (2 * nn)))
        print("iid bias", outb[-1])
    return outb
out["iid_bias_check"] = iid_bias_check()
json.dump(out, open(os.path.join(HERE, "out", "sim3_vr_post.json"), "w"), indent=1)
