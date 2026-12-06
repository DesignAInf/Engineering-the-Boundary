"""fig_sim3_verified.pdf and fig_sim3_tiered.pdf from stored results only (no simulation, no external code).

Inputs (code/out/): sim3_vr_results.json, sim3_vr_summary.json  (written by sim3_verified_realisation.py)
                    sim3_tiered.json, sim3_tiered_post.json      (written by sim3_tiered_certification.py and
                                                                   sim3_tiered_postprocess.py)
The plotted quantities are those of the figure sections of sim3_vr_postprocess.py and sim3_tiered_postprocess.py;
the true gap G of each option is read from the summary table (G_true, = true_cmi of the repository generator).
Shielding (tightening) and recruiting (redrawing) use the paper-wide colours of TO and RO.
Usage: python sim3_figures.py [outdir]
"""
import os, sys, json, itertools, ast
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "figures"))
import paper_style as S
cS, cR, cF = S.PAL["TO"], S.PAL["RO"], "#7f7f7f"


def verified(out):
    Sm = json.load(open(os.path.join(OUTD, "sim3_vr_summary.json"))); Rr = json.load(open(os.path.join(OUTD, "sim3_vr_results.json")))
    res, d, conv = Rr["results"], Rr["dmbd"], Rr["convergence"]
    opts = [(tuple(s), ()) for k in range(5) for s in itertools.combinations(range(4), k)] + [((), R) for R in [(3,), (2, 3), (1, 2, 3), (0, 1, 2, 3)]]
    okey = lambda x: (tuple(x["shield"]), tuple(x["relabel"]))
    T = Sm["table"]
    Gt = {o: T[str(o)]["G_true"] for o in opts}
    nlq0 = {o: float(np.mean([-r["logq0_target"] for r in res if okey(r) == o])) for o in opts}
    nlqf = {o: float(np.mean([-x["logq"] for x in d if okey(x) == o])) for o in opts}
    Gp = {o: T[str(o)]["G_pred"] for o in opts}; br = {o: T[str(o)]["breach"] for o in opts}; sdv = {o: T[str(o)]["G_pred_sd"] for o in opts}
    sh, rc = opts[:16], opts[16:]
    fig, ax = plt.subplots(2, 2, figsize=(0.88 * S.TEXTWIDTH_IN, 4.15))
    a0 = ax[0, 0]
    a0.scatter([Gt[o] for o in sh], [nlqf[o] for o in sh], marker="o", s=14, facecolors="none", edgecolors=cF, lw=0.8)
    a0.scatter([Gt[o] for o in rc], [nlqf[o] for o in rc], marker="^", s=16, facecolors="none", edgecolors=cF, lw=0.8)
    a0.scatter([Gt[o] for o in sh], [max(nlq0[o], 1e-10) for o in sh], s=14, color=cS)
    a0.scatter([Gt[o] for o in rc], [max(nlq0[o], 1e-10) for o in rc], marker="^", s=16, color=cR)
    a0.set_yscale("log"); a0.set_yticks([1e-10, 1e-6, 1e-2, 1e2]); a0.yaxis.set_minor_locator(NullLocator())
    a0.set_xlabel(r"true gap $G$ (nats)"); a0.set_ylabel(r"$-\ln q(\omega^\star\mid z)$ (nats)")
    a0.set_title("Focused prior is blind to the gap")
    a0.text(0.26, 3e-9, "focused prior (open)", color=cF, fontsize=7, ha="left", va="bottom")
    a0.text(0.26, 1e-4, "neutral prior (filled)", color="k", fontsize=7, ha="left", va="center")
    a1 = ax[0, 1]
    a1.scatter([Gt[o] for o in sh], [br[o] for o in sh], s=14, color=cS)
    a1.scatter([Gt[o] for o in rc], [br[o] for o in rc], marker="^", s=16, color=cR)
    a1.set_xlabel(r"true gap $G$ (nats)"); a1.set_ylabel("detector breach (nats/step)"); a1.set_title("Breach misranks recruiting")
    a1.legend(handles=[Line2D([], [], marker="o", ls="", color=cS, ms=4, label="shielding"),
                       Line2D([], [], marker="^", ls="", color=cR, ms=4.5, label="recruiting")], loc="upper right")
    a2 = ax[1, 0]; a2.plot([0, 0.42], [0, 0.42], ls=":", color="k", lw=0.8)
    a2.errorbar([Gt[o] for o in sh], [Gp[o] for o in sh], yerr=[sdv[o] for o in sh], fmt="o", ms=3.5, color=cS, elinewidth=0.7)
    a2.errorbar([Gt[o] for o in rc], [Gp[o] for o in rc], yerr=[sdv[o] for o in rc], fmt="^", ms=4, color=cR, elinewidth=0.7)
    a2.text(0.36, 0.40, "identity", fontsize=7, ha="right", va="bottom", rotation=0)
    a2.set_xlabel(r"true gap $G$ (nats)"); a2.set_ylabel(r"held-out gap $\hat G$ (nats)"); a2.set_title("Held-out gap tracks the true gap")
    a3 = ax[1, 1]
    labs = {((), ()): ("no intervention", "#4d4d4d"), ((0, 1, 2, 3), ()): ("shield all four", cS), ((), (0, 1, 2, 3)): ("recruit all four", cR)}
    for o, (lab, c) in labs.items():
        rr = [x for x in conv if okey(x) == o]
        a3.errorbar([x["T"] for x in rr], [x["mean"] for x in rr], yerr=[x["sd"] for x in rr], fmt="o-", ms=3, lw=1, color=c, elinewidth=0.7)
        a3.axhline(rr[0]["G_true"], color=c, ls="--", lw=0.7)
        a3.text(1.6e5, rr[-1]["mean"] + 0.012, lab, color=c, fontsize=7, ha="right", va="bottom")
    a3.set_xscale("log"); a3.set_xticks([500, 2000, 8000, 32000, 128000]); a3.set_xticklabels(["500", "2k", "8k", "32k", "128k"])
    a3.xaxis.set_minor_locator(NullLocator())
    a3.set_xlabel(r"series length $T$ (training = held-out)"); a3.set_ylabel(r"held-out gap $\hat G$ (nats)")
    a3.set_title("Held-out gap converges to $G$ (dashed)")
    for a, l in zip(ax.flat, "abcd"): S.letter(a, l, dx=-0.2, dy=1.03)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    fig.savefig(os.path.join(out, "fig_sim3_verified.pdf")); fig.savefig(os.path.join(out, "fig_sim3_verified.png"), dpi=200)
    return fig


def tiered(out):
    R = json.load(open(os.path.join(OUTD, "sim3_tiered.json"))); post = json.load(open(os.path.join(OUTD, "sim3_tiered_post.json")))
    curve = post["power_curve"]
    fig, ax = plt.subplots(1, 3, figsize=(S.TEXTWIDTH_IN, 2.3))
    a = ax[0]
    for k, s in post["per_option_summary"].items():
        rec = bool(ast.literal_eval(k)[1])
        a.errorbar(s["G_true"], s["ucb_mean"], yerr=s["ucb_sd"], fmt="^" if rec else "o", ms=3.4, color=cR if rec else cS, elinewidth=0.7)
    a.plot([0, 0.42], [0, 0.42], ls=":", color="k", lw=0.7)
    for dlt, ls in ((0.05, "--"), (0.10, "-.")): a.axhline(dlt, color="#4d4d4d", ls=ls, lw=0.7)
    dm = R["per_option"][0]["delta_m"]; a.axhline(dm, color="#4d4d4d", ls=":", lw=0.9)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"true gap $G$ (nats)"); a.set_ylabel(r"$\mathrm{UCB}_{0.95}$ (nats)")
    a.set_title("No option is certified exact")
    a.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.4])); a.xaxis.set_major_formatter(FixedFormatter(["0.05", "0.1", "0.2", "0.4"])); a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_locator(FixedLocator([0.01, 0.05, 0.1, 0.2, 0.4])); a.yaxis.set_major_formatter(FixedFormatter(["0.01", "0.05", "0.1", "0.2", "0.4"])); a.yaxis.set_minor_locator(NullLocator())
    a.set_ylim(0.0075, 0.55)
    a.text(0.42, 0.0535, r"$\delta=0.05$", fontsize=7, ha="right"); a.text(0.42, 0.107, r"$\delta=0.10$", fontsize=7, ha="right")
    a.text(0.42, dm * 1.1, r"$\delta_m$", fontsize=7, ha="right")
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=cS, ms=4, label="shielding"),
                      Line2D([], [], marker="^", ls="", color=cR, ms=4.5, label="recruiting")], loc="upper left")
    b = ax[1]
    Gc = [c["G"] for c in curve]
    b.plot(Gc, [c["P05"] for c in curve], "o-", ms=3, lw=1, color="#1b7837")
    b.plot(Gc, [c["P10"] for c in curve], "s-", ms=3, lw=1, color="#762a83")
    for dlt, c in ((0.05, "#1b7837"), (0.10, "#762a83")): b.axvline(dlt, color=c, ls="--", lw=0.7)
    b.text(0.051, 0.45, r"$\delta=0.05$", color="#1b7837", fontsize=7, ha="left")
    b.text(0.101, 0.75, r"$\delta=0.10$", color="#762a83", fontsize=7, ha="left")
    b.axhline(0.05, color="k", ls=":", lw=0.7); b.text(0.104, 0.08, r"$\alpha=0.05$", fontsize=7, ha="left")
    b.set_xticks([0.04, 0.06, 0.08, 0.10, 0.12]); b.set_xticklabels(["0.04", "0.06", "0.08", "0.10", "0.12"])
    b.set_xlabel(r"true gap $G$ (nats)"); b.set_ylabel(r"$P(\mathrm{UCB}_{0.95}<\delta)$")
    b.set_title(r"Size $\leq\alpha$ at $G=\delta$")
    c_ = ax[2]; ex = R["exactness_consistency"]
    for Gv, col in ((0.0, "#4d4d4d"), (0.002, "#d6604d"), (0.01, "#2166ac")):
        rr = [e for e in ex if e["G"] == Gv]
        c_.plot([e["m"] for e in rr], [e["P_exact"] for e in rr], "o-", ms=3, lw=1, color=col, label=f"$G={Gv:g}$")
    c_.set_xscale("log"); c_.set_xlabel("certification sample size $m$"); c_.set_ylabel(r"$P(\mathrm{UCB}_{0.95}<\delta_m)$")
    c_.set_title("Exactness tier is consistent"); c_.legend(loc="center left")
    for a_, l in zip(ax, "abc"): S.letter(a_, l, dx=-0.3, dy=1.03)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(out, "fig_sim3_tiered.pdf")); fig.savefig(os.path.join(out, "fig_sim3_tiered.png"), dpi=200)
    return fig


def main(out="."):
    S.apply()
    return verified(out), tiered(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
