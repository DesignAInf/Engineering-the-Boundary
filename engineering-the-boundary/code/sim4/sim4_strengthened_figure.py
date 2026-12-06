"""
Post-processing for sim4_strengthened.py: theory checks for the volatility proposition and the
figure fig_sim4_strengthened.pdf.  Usage: python sim4_strengthened_figure.py <outdir>
Reads <outdir>/sim4_strengthened.json and phase_*.json; writes <outdir>/sim4_theory_checks.json
and <outdir>/fig_sim4_strengthened.pdf/.png.
"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import sim4_agents_reimpl as A
import sim4_strengthened as X


# ------------------------------------------------------------------ theory checks
def ceiling(h, w0=A.W0, alpha=A.ALPHA, K=A.K):
    """Upper bound on the membership log-odds of any channel under hazard h (Prop., part ii)."""
    return np.log((1 - h * (1 - w0)) / (h * (1 - w0))) + np.log(alpha * K)


def ceiling_run(h):
    eta, reg, obs, ep, arng = X.world("main", "tune", 0)
    r = A.run_agent("BE", eta, reg, obs, 1.0, arng, haz=h)
    w = np.clip(r["w"], 1e-15, 1 - 1e-15); lo = np.log(w / (1 - w))
    return float(h), float(lo.max())


def epoch_logloss(s):
    """Re-run BE-H on switching test world s; per-epoch-type log-loss of each fixed-hazard expert
    and of the mixture, and the posterior mean log10 hazard by epoch type (second half of each epoch)."""
    eta, reg, obs, ep, arng = X.world("sw", "test", s)
    r = X.run_beh(eta, reg, obs, 1.0, arng, log_pi=True)
    out = {}
    for e, nm in ((0, "slow"), (1, "fast")):
        m = ep == e
        late = m & ((np.arange(len(ep)) % X.E_EPOCH) >= X.E_EPOCH // 2)
        out[nm] = dict(Lk_per_step=(-r["lexp"][m]).mean(0).tolist(), Lmix_per_step=float((-r["lmix"][m]).mean()),
                       post_mean_log10h_late=float((r["pilog"][late] @ np.log10(X.HGRID)).mean()))
    return out


def forgetting_theory(lam, mu_pre=0.80, mu_post=0.25, thr=0.55, a0=X.SB.A0, b0=X.SB.B0):
    """Exponential-forgetting Beta counts (IG): stationary count n* = a0+b0+1/lam, mean path of the
    accuracy estimate after a change from mean soft count mu_pre to mu_post, steps for the mean path
    to fall below thr, and stationary s.d. factor sqrt(lam/(2-lam))/(lam*n*) per unit s.d. of c."""
    n = a0 + b0 + 1 / lam
    th = lambda mu: (lam * a0 + mu) / (lam * n)
    t_pre, t_post = th(mu_pre), th(mu_post)
    d = np.log((t_pre - t_post) / (thr - t_post)) / -np.log(1 - lam) if thr > t_post else np.inf
    sd = 1 / (n * np.sqrt(lam * (2 - lam)))
    return dict(lam=lam, n_star=n, theta_pre=t_pre, theta_post=t_post, mean_path_delay=float(d), sd_per_unit_c=float(sd))


def main(OUT):
    R = json.load(open(os.path.join(OUT, "sim4_strengthened.json")))
    TH = {}
    hs = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.1]
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as p: cr = p.map(ceiling_run, hs)
    K_eff, m2K = 0.90, 2.16   # idealised-filter values (instance of Lemma 9)
    TH["ceiling"] = [dict(h=h, bound=float(ceiling(h)), observed_max=o, holds=bool(o <= ceiling(h) + 1e-9),
                          D_E_bound=float((ceiling(h) + m2K) / K_eff)) for h, o in cr]
    TH["forgetting"] = [forgetting_theory(l) for l in (0.01, 0.03, 0.05, 0.1, 0.15, 0.2)]
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as p: el = p.map(epoch_logloss, range(8))
    TH["epoch_logloss"] = dict(n_worlds=8, HGRID=X.HGRID.tolist(), per_world=el)
    for nm in ("slow", "fast"):
        Lk = np.array([w[nm]["Lk_per_step"] for w in el]); Lm = np.array([w[nm]["Lmix_per_step"] for w in el])
        TH["epoch_logloss"][nm] = dict(mean_Lk=Lk.mean(0).tolist(), argmin_counts=np.bincount(Lk.argmin(1), minlength=len(X.HGRID)).tolist(),
                                       mean_Lmix=float(Lm.mean()), mean_excess_of_mix_over_best_k=float((Lm - Lk.min(1)).mean()),
                                       post_mean_log10h_late=float(np.mean([w[nm]["post_mean_log10h_late"] for w in el])))
        print("epoch logloss", nm, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in TH["epoch_logloss"][nm].items()})
    # robustness widths (switching tuning worlds): parameter range whose net is within 0.01 of the best
    cur = R["switching"]["tuning"]["curves"]
    wid = {}
    for ag in ("BE", "BOC", "IG", "IGE"):
        items = sorted((json.loads(k)["h"], v) for k, v in cur[ag].items()); best = max(v for _, v in items)
        ok = [h for h, v in items if v >= best - 0.01]
        wid[ag] = dict(best=best, range_within_0p01=[min(ok), max(ok)], ratio=max(ok) / min(ok),
                       curve=items)
    TH["robustness_width_switching"] = wid
    cbe = R["switching"]["tuning"]["curves_by_epoch"]; ex = {}
    for ag in ("BE", "BOC", "IG", "IGE"):
        s = {json.loads(k)["h"]: v for k, v in cbe[ag]["slow"].items()}; f = {json.loads(k)["h"]: v for k, v in cbe[ag]["fast"].items()}
        hb = json.loads(json.dumps(R["switching"]["tuning"]["best"][ag]))["h"]
        ex[ag] = dict(best_fixed=hb, argmax_slow=max(s, key=s.get), argmax_fast=max(f, key=f.get),
                      excess_slow=max(s.values()) - s[hb], excess_fast=max(f.values()) - f[hb])
    TH["per_epoch_excess_of_best_fixed"] = ex
    json.dump(TH, open(os.path.join(OUT, "sim4_theory_checks.json"), "w"), indent=1, default=float)
    for k in ("ceiling", "forgetting"):
        for r in TH[k]: print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
    for a, v in wid.items(): print("width", a, v["range_within_0p01"], round(v["ratio"], 1))
    for a, v in ex.items(): print("excess", a, v)
    figure(R, OUT)


# ------------------------------------------------------------------ figure
def _phase_rows(OUT, name):
    """phase_*.json from <OUT> or, if absent, from sim4_strengthened_raw_runs.zip next to this script."""
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        return json.load(open(p))
    import zipfile
    z = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim4_strengthened_raw_runs.zip")
    with zipfile.ZipFile(z) as f:
        return json.loads(f.read(name))


def figure(R, OUT):
    """six panels; see caption of fig:sim4strong. Drawn at print width (0.88 textwidth)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
    import paper_style as S
    S.apply()
    P = S.PAL
    col = dict(BE=P["BE"], BOC=P["BOC"], IG=P["IG"], IGE=P["IGE"])
    lab = dict(BE="BE (hazard)", BOC="BOCPD (hazard)", IG="IG (forgetting)", IGE="IG-E (forgetting)")
    W = 0.88 * S.TEXTWIDTH_IN
    fig, axs = plt.subplots(2, 3, figsize=(W - 0.25, 4.6))
    # (a) main-condition tuning curves
    ax = axs[0, 0]; cm = R["main"]["tuning"]["curves"]
    for ag in ("BOC", "IG", "IGE", "BE"):
        it = sorted((json.loads(k)["h"], v) for k, v in cm[ag].items())
        ax.plot([a for a, _ in it], [b for _, b in it], "-o", ms=3, color=col[ag], lw=1.6 if ag == "BE" else 1.0,
                zorder=4 if ag == "BE" else 3)
    ax.set_xscale("log"); ax.set_xlabel("hazard or forgetting rate"); ax.set_ylabel("net payoff per step")
    ax.set_title("Tuning, main condition"); ax.set_ylim(0.70, 0.87)
    # (b) tuned vs tuned, main condition test
    ax = axs[0, 1]; cp = R["main"]["test"]["comparisons"]
    names = ["BE* - IG*", "BE* - IGE*", "BE* - BOC*", "BE-H - BE*", "BE-H - IG*", "BE(0.01) - IG(0.01)"]
    labels = ["BE* − IG*", "BE* − IG-E*", "BE* − BOCPD*", "BE-H − BE*", "BE-H − IG*", "BE − IG\n(h = 0.01)"]
    for i, n in enumerate(names):
        c = cp[n]["net"]; sig = (c["diff"] - c["ci95"] > 0) or (c["diff"] + c["ci95"] < 0)
        ax.errorbar(c["diff"], i, xerr=c["ci95"], fmt="o", ms=4, capsize=2, lw=1,
                    color="k" if sig else "#8c8c8c", mfc="k" if sig else "white", mew=1)
    ax.axvline(0, color="k", lw=0.6); ax.set_yticks(range(len(names))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_ylim(len(names) - 0.4, -1.4)
    ax.set_xlabel("difference (> 0: first better)"); ax.set_title("Tuned BE ties tuned IG")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=4, label="CI excl. 0"),
                       Line2D([], [], marker="o", ls="", color="#8c8c8c", mfc="white", ms=4, label="n.s.")],
              loc="upper right", ncol=1, handletextpad=0.1, borderaxespad=0.0)
    # (c) switching world: per-epoch excess loss
    ax = axs[0, 2]; cbe = R["switching"]["tuning"]["curves_by_epoch"]
    for ag in ("BOC", "IG", "IGE", "BE"):
        for e, ls in (("slow", "-"), ("fast", "--")):
            it = sorted((json.loads(k)["h"], v) for k, v in cbe[ag][e].items()); b = max(v for _, v in it)
            ax.plot([a for a, _ in it], [b - v for _, v in it], ls, marker="o", ms=2.5, color=col[ag],
                    lw=1.4 if ag == "BE" else 0.9, zorder=4 if ag == "BE" else 3)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.01, linscale=0.6); ax.set_ylim(-0.002, 0.45)
    ax.set_yticks([0, 0.01, 0.03, 0.1, 0.3]); ax.set_yticklabels(["0", "0.01", "0.03", "0.1", "0.3"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("hazard or forgetting rate"); ax.set_ylabel("loss vs per-epoch best")
    ax.set_title("Optima nearly coincide")
    ax.legend(handles=[Line2D([], [], color="k", ls="-", lw=1, label="slow"),
                       Line2D([], [], color="k", ls="--", lw=1, label="fast")], loc="upper left", handlelength=2.0)
    # (d) component trade-off frontier
    ax = axs[1, 0]
    rows = _phase_rows(OUT, "phase_sw_tune.json"); tab = {}
    for _, _, s, ag, par, o in rows: tab.setdefault((ag, par), []).append(o)
    for ag in ("BOC", "IG", "IGE", "BE"):
        pts = sorted((json.loads(p)["h"], np.mean([o["missteps_fast"] for o in L]), np.mean([o["falsedep_per1k_slow"] for o in L]))
                     for (a, p), L in tab.items() if a == ag)
        ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", ms=3, color=col[ag], lw=1.4 if ag == "BE" else 0.9,
                zorder=4 if ag == "BE" else 3)
    smt = R["switching"]["test"]["summary"]
    for a_, c_, mk in (("BE-H", P["BEH"], "*"), ("BOC-H", P["BOCH"], "P")):
        ax.plot(smt[a_]["missteps_fast"][0], smt[a_]["falsedep_per1k_slow"][0], mk, color=c_, mec="k", mew=0.5,
                ms=9 if mk == "*" else 7, zorder=6)
    ax.set_yscale("log"); ax.set_xlabel("delay: steps off pair (fast)")
    ax.set_ylabel("false departures\nper 1000 steps (slow)"); ax.set_title("Delay vs false alarms")
    ax.set_xlim(4, 44)
    # (e) switching test: net payoff per agent
    ax = axs[1, 1]; sm = R["switching"]["test"]["summary"]
    order = ["OR", "BE*", "BOC*", "IG*", "IGE*", "BE-EO", "IGE-EO", "BE-H", "BOC-H", "DUCB*", "SWUCB*", "PA", "FB"]
    cmap = {"OR": P["OR"], "BE*": P["BE"], "BOC*": P["BOC"], "IG*": P["IG"], "IGE*": P["IGE"], "BE-EO": P["BE"],
            "IGE-EO": P["IGE"], "BE-H": P["BEH"], "BOC-H": P["BOCH"], "DUCB*": P["DUCB"], "SWUCB*": P["SWUCB"],
            "PA": P["PA"], "FB": P["FB"]}
    for i, a in enumerate(order):
        m, ci, n = sm[a]["net"]; c = cmap[a]
        ax.plot(sm[a]["net_slow"][0], i, "^", color=c, mfc="white", mew=0.9, ms=4, zorder=3)
        ax.plot(sm[a]["net_fast"][0], i, "v", color=c, mfc="white", mew=0.9, ms=4, zorder=3)
        ax.errorbar(m, i, xerr=ci, fmt="o", color=c, ms=4.5, capsize=1.5, lw=1, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o.replace("BOC", "BOCPD").replace("IGE", "IG-E").replace("SWUCB", "SW-UCB").replace("DUCB", "D-UCB") for o in order])
    ax.set_ylim(len(order) - 0.4, -2.4)
    ax.set_xlabel("net payoff per step"); ax.set_title("Switching test worlds")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=4, label="all"),
                       Line2D([], [], marker="^", ls="", color="k", mfc="white", ms=4, label="slow"),
                       Line2D([], [], marker="v", ls="", color="k", mfc="white", ms=4, label="fast")],
              loc="upper left", ncol=3, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0)
    # (f) hazard posterior example: two stacked strips sharing the time axis
    ss = axs[1, 2].get_subplotspec(); axs[1, 2].remove()
    sg = ss.subgridspec(2, 1, hspace=0.12); fa = fig.add_subplot(sg[0]); fb = fig.add_subplot(sg[1], sharex=fa)
    exm = R["switching"]["test"]["example"]; epx = np.array(exm["epochs"]); hg = np.array(R["switching"]["design"]["HGRID"])
    for axx, key, c, nm in ((fa, "BEH", P["BEH"], "BE-H"), (fb, "BOCH", P["BOCH"], "BOCPD-H")):
        pi_ = np.array(exm["pilog"][key]); t = np.arange(len(pi_)) * 20
        for i in range(len(t)):
            if epx[i] == 1: axx.axvspan(t[i], t[i] + 20, color="#ececec", lw=0, zorder=0)
        axx.plot(t, pi_ @ np.log10(hg), color=c, lw=0.9, zorder=3)
        axx.axhline(np.log10(0.0005), color="k", ls=":", lw=0.6); axx.axhline(np.log10(0.01), color="k", ls=":", lw=0.6)
        axx.set_ylim(-3.6, -0.7); axx.set_yticks([-3, -2, -1])
        axx.text(1.03, 0.5, nm, transform=axx.transAxes, ha="left", va="center", rotation=90, fontsize=7, color="k")
    fa.tick_params(labelbottom=False)
    fb.set_xlabel("step (shaded: fast epochs)")
    fig.text(0, 0, "posterior mean log$_{10}$ hazard", rotation=90, va="center", ha="center", fontsize=8, gid="flab")
    fa.set_title("Hazard follows epochs")
    fb.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
    for a_, l in zip(list(axs.flat[:5]) + [fa], "abcdef"): S.letter(a_, l, dx=-0.30 if l in "be" else -0.22, dy=1.02 if l != "f" else 1.04)
    # one agent key for the whole figure
    hs = [Line2D([], [], color=col[a], marker="o", ms=3, lw=1.4 if a == "BE" else 1, label=lab[a]) for a in ("BE", "BOC", "IG", "IGE")]
    hs += [Line2D([], [], color=P["BEH"], marker="*", mec="k", mew=0.5, ms=8, ls=(0, (3, 1)), label="BE-H (inferred)"),
           Line2D([], [], color=P["BOCH"], marker="P", mec="k", mew=0.5, ms=6, label="BOCPD-H (inferred)")]
    fig.legend(handles=hs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=0.6, h_pad=1.0, rect=(0, 0, 1, 0.93))
    # shared y label of panel f, placed after layout
    bb = fa.get_position(); bb2 = fb.get_position(); flab = [t for t in fig.texts if t.get_gid() == "flab"][0]
    flab.set_position((bb.x0 - 0.075, (bb.y1 + bb2.y0) / 2))
    fig.savefig(os.path.join(OUT, "fig_sim4_strengthened.pdf")); fig.savefig(os.path.join(OUT, "fig_sim4_strengthened.png"), dpi=200)
    print("figure saved")
    return fig


if __name__ == "__main__" and "--fig" in sys.argv:
    figure(json.load(open(os.path.join(sys.argv[1], "sim4_strengthened.json"))), sys.argv[1]); sys.exit(0)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out_sim4s")
